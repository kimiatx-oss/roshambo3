"""Queries remember the frame they were prepared in, and a receptor follows it.

The engine centres and principal-axis-aligns every query (``prep_conformer``),
so each query lives in its OWN frame. A penalty built from a receptor has to be
carried into each one; these tests pin that the transform is the one the
preparation applied and that ``PenaltySpec.for_receptor`` uses it.
"""
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from roshambo3.engine.query import from_arrays, from_rdkit
from roshambo3.penalty import (GaussianWall, HingeWall, PenaltySpec, Receptor)


def _mol(smiles, seed):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    return mol


@pytest.fixture(scope="module")
def mols():
    return [_mol("CC(=O)Nc1ccc(O)cc1", 7), _mol("c1ccccc1CCN", 11)]


def _heavy(mol):
    from roshambo3.prep.conformer import strip_hydrogens
    return np.asarray(strip_hydrogens(mol).GetConformer().GetPositions(),
                      np.float64)


def test_the_recorded_frame_is_the_one_preparation_applied(mols):
    queries = from_rdkit(mols)
    assert queries.frames.shape == (2, 4, 4)
    for q, mol in enumerate(mols):
        rot, t = queries.frame(q)
        raw = _heavy(mol)
        prepared = queries.coords[q, :int(queries.n_real[q]), :3]
        # the query was also snapped to the 2^-8 A wire grid
        assert (raw @ rot.T + t) == pytest.approx(prepared, abs=2.5e-3)
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(rot) > 0


def test_a_query_set_without_frames_says_so_and_accepts_them():
    coords = [np.random.default_rng(1).normal(size=(6, 3))]
    bare = from_arrays(coords, ["a"])
    assert bare.frames is None
    with pytest.raises(ValueError, match="no input-frame transform"):
        bare.frame(0)
    rot = np.eye(3)
    framed = from_arrays(coords, ["a"], frames=[(rot, np.array([1.0, 2.0, 3.0]))])
    assert framed.frame(0)[1].tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="frames for"):
        from_arrays(coords, ["a"], frames=[(rot, np.zeros(3))] * 2)


@pytest.mark.parametrize("producer,kw", [
    (HingeWall, dict(taper_a=0.0)), (GaussianWall, dict(beta=0.5, taper_a=0.0))])
def test_for_receptor_gives_each_query_its_own_field_in_its_own_frame(mols, producer, kw):
    queries = from_rdkit(mols)
    # a receptor that coincides with the FIRST query's heavy atoms, in the
    # input frame both are posed in
    receptor = Receptor(_heavy(mols[0]), 1.7)
    spec = PenaltySpec.for_receptor(producer, receptor, queries, mu=2.0, **kw)
    assert len(spec.fields) == 2
    assert spec.fields[0].identity != spec.fields[1].identity
    atoms0 = queries.coords[0, :int(queries.n_real[0]), :3].astype(np.float64)
    on_top = spec.fields[0].value(atoms0).sum()
    # far enough that the molecule no longer overlaps its own receptor copy
    shifted = spec.fields[0].value(atoms0 + [14.0, 0.0, 0.0]).sum()
    assert on_top > 20.0 * max(shifted, 1e-9)
    # the second query's field is the same receptor seen from a different frame
    rot0, t0 = queries.frame(0)
    rot1, t1 = queries.frame(1)
    assert not np.allclose(rot0, rot1)
    again = producer.from_receptor(receptor, (rot1, t1), **kw)
    assert again.identity == spec.fields[1].identity


def test_per_query_specs_check_their_counts_and_index(mols):
    queries = from_rdkit(mols)
    receptor = Receptor(_heavy(mols[0]), 1.7)
    spec = PenaltySpec.for_receptor(GaussianWall, receptor, queries, mu=1.0)
    coords = queries.coords
    rows = spec.native_rows(coords, queries.n_real, 0.5)
    assert len(rows) == 2 and rows[0][5] != rows[1][5]
    with pytest.raises(ValueError, match="per-query fields"):
        spec.native_rows(coords[:1], queries.n_real[:1], 0.5)
    with pytest.raises(ValueError, match="no field"):
        spec.lattice(coords[0], int(queries.n_real[0]), 0.5, query_index=5)
    with pytest.raises(TypeError):
        PenaltySpec([], 1.0)
    with pytest.raises(TypeError):
        PenaltySpec([object()], 1.0)
    assert "per-query" in repr(spec)
    # a shared field is still allowed and serves every query
    shared = PenaltySpec(GaussianWall(receptor.xyz, 1.7), 1.0)
    assert len(shared.native_rows(coords, queries.n_real, 0.5)) == 2


def test_a_per_query_spec_refuses_a_reordered_query_set(mols):
    """The same number of queries in another order would put every wall in the
    wrong frame with no other symptom, so the spec remembers the frames it was
    built from and the engine's check refuses a different set."""
    receptor = Receptor(np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 1.0]]))
    queries = from_rdkit(mols)
    spec = PenaltySpec.for_receptor(GaussianWall, receptor, queries, mu=2.0)
    spec.check_queries(queries)  # the set it was built for
    swapped = from_rdkit(list(reversed(mols)))
    with pytest.raises(ValueError, match="different QuerySet"):
        spec.check_queries(swapped)
    with pytest.raises(ValueError, match="per-query fields"):
        spec.check_queries(from_rdkit(mols[:1]))
    # a single shared field is not tied to any query set
    PenaltySpec(GaussianWall(receptor.xyz), 1.0).check_queries(swapped)


@pytest.mark.parametrize("producer", [GaussianWall, HingeWall])
def test_a_producer_cannot_change_under_its_identity(producer):
    wall = producer(np.array([[0.0, 0.0, 0.0]]))
    before = wall.identity
    with pytest.raises(AttributeError, match="immutable"):
        wall.pad_a = 99.0
    with pytest.raises(ValueError):
        wall.xyz[0, 0] = 5.0          # read-only array
    assert wall.identity == before


def test_the_lattice_cache_is_least_recently_used_and_covers_every_query():
    coords = np.zeros((1, 3))
    spec = PenaltySpec([GaussianWall(np.array([[0.0, 0.0, float(i)]]))
                        for i in range(40)], 1.0)
    assert spec.cache_limit >= 80          # two spacings per per-query field
    lattice = spec.lattice(coords, 1, 0.8, 0)
    for i in range(1, 40):
        spec.lattice(coords, 1, 0.8, i)
    assert spec.lattice(coords, 1, 0.8, 0) is lattice   # still cached
