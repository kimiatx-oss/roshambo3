"""Screen with a receptor wall: a penalty-field example on a LIT-PCBA target.

A shape screen scores how well a library molecule overlaps a query. It knows
nothing about the protein the query was bound to, so a molecule can score well
by overlapping the query's volume while its aligned pose pushes atoms into the
receptor. A *penalty field* adds a repulsive wall (here a squared hinge on the
distance to the receptor's van der Waals surface) to the shape score, and the
pose search then moves poses out of the wall. See doc/PENALTY_FIELD.md.

LIT-PCBA (Tran-Nguyen, Jacquemard and Rognan, J. Chem. Inf. Model. 2020, 60,
4263) supplies what this needs for each target: PDB templates, each a protein
and its crystal ligand in one frame (``<pdb>_protein.mol2``,
``<pdb>_ligand.mol2``), and the active and inactive compounds as SMILES
(``actives.smi``, ``inactives.smi``, one ``SMILES id`` per line). Extract one
target folder from the ``full_data`` archive and point ``--target-dir`` at it.

The script does the whole path, so it is also a tutorial in the pieces:

1. the template ligand is the query, and its protein is the wall; they share
   a frame, which is what ``PenaltySpec.for_receptor`` needs;
2. the library is the target's actives and a sample of its inactives, embedded
   as 3D conformers (screening needs conformers; it does not make them) and
   prepared into a corpus;
3. the corpus is screened with no penalty and then at each weight ``mu``;
4. it reports the crystal ligand's own wall volume (a clash-free pose should
   pay almost nothing), the wall volume carried by the top hits, and the ROC AUC
   and early enrichment of the actives.

Example::

    python examples/penalty_litpcba.py --target-dir LIT-PCBA/ESR1_ant \\
        --template 1xp1 --workdir work --backend cpu

The weights ``mu`` multiply the wall's volume penalty, so they are in units of
the overlap volume the wall removes: see "Choosing mu" in doc/PENALTY_FIELD.md.
Treat the enrichment numbers as an illustration of the mechanism, not a
benchmark: one template and a small library say little about a wall's value.
"""
from __future__ import annotations

import argparse
import multiprocessing
import random
from pathlib import Path

import numpy as np

import roshambo3 as r3
from roshambo3.engine import ScreenConfig
from roshambo3.engine.query import from_rdkit
from roshambo3.penalty import (BONDI_RADII, DEFAULT_RADIUS, HingeWall,
                               PenaltySpec, Receptor)


# ----------------------------------------------------------------- the receptor

def read_mol2_receptor(path: Path) -> Receptor:
    """Heavy-atom coordinates and Bondi radii from a Tripos mol2 file.

    ``roshambo3.penalty.load_receptor`` reads PDB files; LIT-PCBA ships mol2,
    so this reads the atom block directly. Hydrogens are left out: the wall is
    built on heavy atoms and van der Waals radii that already include them.
    """
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    xyz, radii, in_atoms = [], [], False
    for line in Path(path).read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            in_atoms = line.strip() == "@<TRIPOS>ATOM"
            continue
        fields = line.split()
        if not in_atoms or len(fields) < 6:
            continue
        symbol = fields[5].split(".")[0]          # Tripos type "C.ar" -> "C"
        if symbol in ("H", "D", "Du", "LP", "Any"):
            continue
        try:
            number = table.GetAtomicNumber(symbol)
        except RuntimeError:                       # an unrecognized atom type
            continue
        xyz.append([float(fields[2]), float(fields[3]), float(fields[4])])
        radii.append(BONDI_RADII.get(number, DEFAULT_RADIUS))
    if not xyz:
        raise SystemExit(f"no heavy atoms read from {path}")
    return Receptor(np.array(xyz), np.array(radii))


def read_template_ligand(path: Path, name: str):
    """The crystal ligand as an RDKit molecule, coordinates exactly as given."""
    from rdkit import Chem

    mol = Chem.MolFromMol2File(str(path), removeHs=False)
    if mol is None:                                # tolerate a strict-parse failure
        mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=False)
        if mol is None:
            raise SystemExit(f"could not read {path}")
        Chem.SanitizeMol(
            mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES, catchErrors=True)
    mol.SetProp("_Name", name)
    return mol


# ------------------------------------------------------------------ the library

def _embed(job):
    """Embed ``(name, smiles, n_conformers, seed)``: ``(name, SDF text)`` or None."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    name, smiles, n_conformers, seed = job
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ids = list(AllChem.EmbedMultipleConfs(mol, n_conformers, params))
    if not ids:
        return None
    blocks = []
    for conf_id in ids:                            # one SDF record per conformer
        mol.SetProp("_Name", name)                 # same name = same molecule
        blocks.append(Chem.MolToMolBlock(mol, confId=conf_id) + "$$$$\n")
    return name, "".join(blocks)


def read_smiles(path: Path):
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            yield parts[1], parts[0]               # (id, smiles)


def build_library(target_dir: Path, workdir: Path, n_actives: int, n_inactives: int,
                  n_conformers: int, seed: int):
    """Embed a sample of the target's compounds and prepare a corpus.

    Returns ``(corpus_path, labels)`` with ``labels[name]`` 1 for an active.
    """
    rng = random.Random(seed)
    actives = sorted(read_smiles(target_dir / "actives.smi"))
    inactives = sorted(read_smiles(target_dir / "inactives.smi"))
    rng.shuffle(actives)
    rng.shuffle(inactives)
    chosen = ([(n, s, 1) for n, s in actives[:n_actives]] +
              [(n, s, 0) for n, s in inactives[:n_inactives]])
    labels = {name: label for name, _, label in chosen}
    jobs = [(n, s, n_conformers, seed) for n, s, _ in chosen]
    print(f"embedding {len(jobs)} compounds x {n_conformers} conformers "
          f"({sum(labels.values())} actives)")
    with multiprocessing.Pool() as pool:
        embedded = [r for r in pool.imap_unordered(_embed, jobs, 16) if r]
    # A fresh directory every time: a corpus is built once from one sample, and
    # reusing an old one would pair it with labels from a different sample.
    workdir.mkdir(parents=True, exist_ok=False)
    sdf = workdir / "library.sdf"
    sdf.write_text("".join(block for _, block in sorted(embedded)))
    labels = {name: labels[name] for name, _ in embedded}
    corpus = workdir / "corpus"
    r3.prep.prepare(str(sdf), str(corpus))
    return corpus, labels


# ---------------------------------------------------------------------- metrics

def roc_auc_and_ef(score, y, fraction=0.01):
    """ROC AUC (rank-sum form) and the enrichment factor at ``fraction``."""
    order = np.argsort(-np.asarray(score), kind="stable")
    y = np.asarray(y)[order]
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    ranks = np.arange(1, y.size + 1)
    auc = 1.0 - (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    top = max(1, int(round(fraction * y.size)))
    return float(auc), float((y[:top].sum() / top) / (n_pos / y.size))


def crystal_wall_volume(queries, receptor, probe_shift_a=1.5):
    """The template ligand's wall volume at its crystal pose, and pushed into the
    protein. A real, clash-free pose should pay little; pushed in, a lot."""
    from roshambo3.reference import penalty as ref

    rotation, translation = queries.frame(0)
    wall = HingeWall.from_receptor(receptor, (rotation, translation))
    atoms = queries.coords[0, :int(queries.n_real[0]), :3].astype(np.float64)
    lattice = wall.render(atoms.min(axis=0), atoms.max(axis=0), 0.5)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    placed = receptor.xyz @ np.asarray(rotation).T + np.asarray(translation)
    centroid = atoms.mean(axis=0)
    toward = placed[np.argmin(((placed - centroid) ** 2).sum(axis=1))] - centroid
    toward /= np.linalg.norm(toward)
    return (ref.penalty_sum(lattice, atoms, identity, np.zeros(3)),
            ref.penalty_sum(lattice, atoms + probe_shift_a * toward, identity,
                            np.zeros(3)))


# ------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--target-dir", type=Path, required=True,
                        help="an extracted LIT-PCBA target folder (e.g. .../ESR1_ant)")
    parser.add_argument("--template", required=True,
                        help="PDB id of the template: uses <id>_ligand.mol2 and "
                             "<id>_protein.mol2")
    parser.add_argument("--workdir", type=Path, default=Path("penalty_example_work"),
                        help="where the library SDF and corpus are written (must not exist)")
    parser.add_argument("--actives", type=int, default=100,
                        help="most actives to include")
    parser.add_argument("--inactives", type=int, default=1000,
                        help="inactives to sample")
    parser.add_argument("--conformers", type=int, default=5,
                        help="conformers per compound")
    parser.add_argument("--mus", default="0,0.01,4,16,64",
                        help="penalty weights; 0 is the unpenalized screen, and a "
                             "tiny weight leaves poses alone while still reporting "
                             "the wall volume they carry")
    parser.add_argument("--pad", type=float, default=16.0,
                        help="how far past the query's box the wall reaches, in "
                             "Angstrom; it should cover the largest library "
                             "molecule (doc/PENALTY_FIELD.md, section 8)")
    parser.add_argument("--backend", default=None, choices=("cuda", "cpu", "metal"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    receptor = read_mol2_receptor(args.target_dir / f"{args.template}_protein.mol2")
    ligand = read_template_ligand(args.target_dir / f"{args.template}_ligand.mol2",
                                  f"{args.template}_ligand")
    queries = from_rdkit([ligand])          # records the frame the ligand was in
    print(f"template {args.template}: ligand of {int(queries.n_real[0])} heavy atoms, "
          f"receptor of {len(receptor)} heavy atoms")

    at_crystal, pushed = crystal_wall_volume(queries, receptor)
    print(f"\ncrystal ligand against its own wall: {at_crystal:.3f} A^3 at the "
          f"crystal pose, {pushed:.3f} A^3 pushed 1.5 A into the protein")

    corpus_path, labels = build_library(args.target_dir, args.workdir, args.actives,
                                        args.inactives, args.conformers, args.seed)
    corpus = r3.open_corpus(str(corpus_path))

    print(f"\n{'mu':>7} {'AUC':>7} {'EF1%':>7} {'top-50 <T>':>11} "
          f"{'top-50 wall volume E, A^3 (mean / median)':>45}")
    for mu in [float(m) for m in args.mus.split(",")]:
        if mu == 0:
            config = ScreenConfig()
        else:
            spec = PenaltySpec.for_receptor(HingeWall, receptor, queries, mu=mu,
                                            pad_a=args.pad)
            config = ScreenConfig(penalty=spec)
        # level="molecule": one row per molecule, scored by its best conformer
        result = r3.screen(queries, corpus, k=len(labels), config=config,
                           level="molecule", backend=args.backend)
        hits = result[0]
        names = list(result.hit_molecules(0, columns=["ext_id"])["ext_id"])
        keep = [i for i, name in enumerate(names) if name in labels]
        score = hits.scores[keep, 1]                 # penalized shape Tanimoto
        y = [labels[names[i]] for i in keep]
        auc, ef = roc_auc_and_ef(score, y)
        top = np.argsort(-score, kind="stable")[:50]
        # column 20 is mu * E, the volume the pose puts into the wall
        wall = (hits.scores[np.array(keep)[top], 20] / mu) if mu > 0 else None
        shown = ("n/a" if wall is None else
                 f"{wall.mean():.2f} / {np.median(wall):.2f}")
        print(f"{mu:7g} {auc:7.3f} {ef:7.2f} {score[top].mean():11.3f} {shown:>45}")


if __name__ == "__main__":
    main()
