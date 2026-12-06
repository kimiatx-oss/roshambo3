"""Does the penalty do the right thing? A known alignment, a penalty in a known place.

Self-self alignment has a known answer: the library molecule is the query, so
with no penalty the best pose is the identity and the Tanimoto is 1. A receptor
atom is then put exactly on one terminal atom of the ligand, specified in the
ligand's INPUT frame (so the frame plumbing is exercised too), and the checks
are the ones that follow from what a penalty is for:

* the clash is real: at the identity pose the penalty volume is large, and the
  penalized score there is far below 1 (if the receptor were placed in the wrong
  frame, the identity pose would not touch it and this would fail);
* the search avoids it: the penalized pose has much less penalty, and the
  clashing atom ends up farther from the receptor atom than at the identity;
* the effect is monotone in ``mu``: more weight, less penalty, more displacement,
  less raw overlap;
* the search finds what the objective's own maximizer finds: an independent
  float64 optimizer on the reference objective agrees with the engine;
* a control wall far from the ligand changes nothing.

Run on the CPU worker route's scorer and on CUDA, with the same assertions.
"""
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize

from roshambo3.backend import cpu, cuda
from roshambo3.backend.spec import PoseSearch, UpdateRule
from roshambo3.engine.query import from_rdkit
from roshambo3.layout import tile32
from roshambo3.optimizer import lr_t_for_steps
from roshambo3.penalty import HingeWall, PenaltySpec, Receptor
from roshambo3.reference import penalty as ref
from roshambo3.reference.color import apply_pose_elementwise
from roshambo3.reference.overlap import _axis_angle_quat, quaternion_matrix
from roshambo3.scores import N_SCORE_COLUMNS, PENALTY_OVERLAP
from tests.cpu_retained_field import FAST_SHAPE
from tests.gpu_device import device_present

SPACING = 0.5
MUS = [0.0, 0.5, 2.0, 8.0, 32.0]
WALL = dict(probe_radius=1.7, contact_tolerance=0.5, smoothing=0.3,
            pad_a=12.0, taper_a=4.0)


@pytest.fixture(scope="module")
def setup():
    mol = Chem.AddHs(Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O"))   # ibuprofen
    assert AllChem.EmbedMolecule(mol, randomSeed=13) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    queries = from_rdkit([mol])
    n = int(queries.n_real[0])
    prepared = queries.coords[0, :n, :3].astype(np.float64)
    from roshambo3.prep.conformer import strip_hydrogens
    raw = np.asarray(strip_hydrogens(mol).GetConformer().GetPositions(), np.float64)
    # the terminal heavy atom farthest from the centroid, in the input frame
    terminal = int(np.argmax(np.linalg.norm(raw - raw.mean(axis=0), axis=1)))
    opposite = int(np.argmin(raw @ (raw[terminal] - raw.mean(axis=0))))
    return dict(queries=queries, n=n, prepared=prepared, raw=raw,
                terminal=terminal, opposite=opposite,
                library=np.ascontiguousarray(queries.coords.copy()),
                counts=np.array([[n]], np.uint8))


def _spec(setup, mu, *, at, offset=(0.0, 0.0, 0.0), n_atoms=1):
    """A receptor atom (or a small cluster) on input-frame atom ``at``."""
    center = setup["raw"][at] + np.asarray(offset)
    if n_atoms == 1:
        atoms = center[None, :]
    else:
        rng = np.random.default_rng(2)
        atoms = center + rng.normal(scale=0.6, size=(n_atoms, 3))
    return PenaltySpec.for_receptor(HingeWall, Receptor(atoms, 1.7),
                                    setup["queries"], mu, **WALL)


def _cpu_row(setup, spec):
    q = setup["queries"]
    handle = cpu.prepare_combo_shape_evaluators(
        q.coords, q.n_real, shape_backend="pipelined_field",
        shape_grain="library_atom", shape_width=8,
        field_spacing_angstrom=SPACING, field_padding_angstrom=8., penalty=spec)
    row = cpu.score_pairs(
        query_coords=q.coords, query_n_atoms=q.n_real,
        library_coords=setup["library"], library_counts=setup["counts"],
        pair_query_row=np.zeros(1, np.int32), pair_library_row=np.zeros(1, np.int32),
        color=False, mixing=0., steps=25, start_mode=1, lr_q=.1,
        lr_t=lr_t_for_steps(25), threads=1, prepared_query_fields=handle,
        **FAST_SHAPE)
    return row[0]


def _cuda_row(setup, spec):
    q = setup["queries"]
    out = np.full((1, N_SCORE_COLUMNS), np.nan, np.float32)
    cuda.score_pairs(
        query_coords=q.coords, query_types=np.zeros(q.coords.shape[:2], np.int32),
        query_n_atoms=q.n_real, library_coords=tile32(setup["library"]),
        library_counts=setup["counts"], pair_query_row=None, pair_library_row=None,
        interaction_r=np.ones((1, 1), np.float32),
        interaction_p=np.zeros((1, 1), np.float32),
        pose_search=PoseSearch.FIELD, update_rule=UpdateRule.ADAGRAD_EXP,
        field_spacing_a=SPACING, steps=25, lr_t=0.4, lr_q=0.1, start_mode=1,
        out=out, penalty=spec)
    return out[0]


def _posed(setup, row):
    return apply_pose_elementwise(setup["prepared"], row[9:13].astype(np.float64),
                                  row[13:16].astype(np.float64))


def _raw_tanimoto(row):
    v = float(row[3]) + float(row[PENALTY_OVERLAP])
    return v / (float(row[5]) + float(row[6]) - v)




def _check_self_alignment_without_a_penalty_is_the_identity(setup, run):
    row = run(setup, None)
    assert row[1] > 0.999
    assert np.abs(row[13:16]).max() < 0.03
    assert abs(abs(row[9]) - 1.0) < 1e-3
    assert not row[PENALTY_OVERLAP]
    assert np.abs(_posed(setup, row) - setup["prepared"]).max() < 0.05


def _check_a_receptor_atom_on_a_terminal_atom_is_a_real_clash(setup, run):
    """If the receptor were in the wrong frame the identity pose would not touch
    it. Measured at the identity pose directly, on the reference."""
    spec = _spec(setup, 32.0, at=setup["terminal"])
    lattice = spec.lattice(setup["queries"].coords[0], setup["n"], SPACING, 0)
    cols = ref.penalized_columns(setup["prepared"], setup["prepared"], lattice,
                                 32.0, np.array([1.0, 0, 0, 0]), np.zeros(3))
    # a 15-atom molecule's self-overlap is near 650 A^3, so it takes this much
    # weight for one clashing terminal atom to cost the score half
    assert cols["penalty_overlap"] > 200.0
    assert cols["tanimoto_shape"] < 0.5
    # and the field really is where the atom is: W at the atom is the full hinge
    atom = setup["prepared"][setup["terminal"]][None, :]
    assert spec.fields[0].value(atom)[0] == pytest.approx(
        (WALL["probe_radius"] - WALL["contact_tolerance"] + 1.7) ** 2, rel=0.2)
    far = _spec(setup, 32.0, at=setup["terminal"], offset=(0.0, 0.0, 25.0))
    far_lat = far.lattice(setup["queries"].coords[0], setup["n"], SPACING, 0)
    cols_far = ref.penalized_columns(setup["prepared"], setup["prepared"], far_lat,
                                     32.0, np.array([1.0, 0, 0, 0]), np.zeros(3))
    assert cols_far["penalty_overlap"] == 0.0
    # and the backend sees it too: its own penalty column is the lattice's
    # penalty at the pose it reports (this is the only check here that runs the
    # backend's scorer, frame and lattice plumbing included)
    row = run(setup, spec)
    assert row[PENALTY_OVERLAP] > 0.0
    at_its_pose = 32.0 * ref.penalty_sum(lattice, _posed(setup, row),
                                         np.array([1.0, 0, 0, 0]), np.zeros(3))
    assert row[PENALTY_OVERLAP] == pytest.approx(at_its_pose, rel=2e-3, abs=1e-3)


def _check_the_search_avoids_the_penalty_monotonically_in_mu(setup, run):
    terminal = setup["terminal"]
    wall_atom = setup["queries"].frame(0)[0] @ setup["raw"][terminal] \
        + setup["queries"].frame(0)[1]                    # in the prepared frame
    rows = {mu: run(setup, None if mu == 0.0 else _spec(setup, mu, at=terminal))
            for mu in MUS}
    penalty = [float(rows[mu][PENALTY_OVERLAP]) for mu in MUS]
    raw_t = [_raw_tanimoto(rows[mu]) for mu in MUS]
    moved = [float(np.sqrt(((_posed(setup, rows[mu]) - setup["prepared"]) ** 2)
                           .sum(axis=1).mean())) for mu in MUS]
    gap = [float(np.linalg.norm(_posed(setup, rows[mu])[terminal] - wall_atom))
           for mu in MUS]
    # a heavier weight buys less penalty (as the volume mu * E, and as E itself),
    # at the price of more displacement and less raw overlap
    unit = [p / mu if mu else None for p, mu in zip(penalty, MUS)]
    assert all(unit[i] >= unit[i + 1] - 0.15 for i in range(1, len(MUS) - 1))
    assert unit[1] > 1.3 * unit[-1]
    assert all(moved[i] <= moved[i + 1] + 0.02 for i in range(len(MUS) - 1))
    assert all(raw_t[i] >= raw_t[i + 1] - 0.005 for i in range(len(MUS) - 1))
    assert moved[0] < 0.05 < moved[-1]
    # the clashing atom ends up farther from the receptor atom than where it began
    assert gap[0] < 0.1 and gap[-1] > 1.0
    assert all(gap[i] <= gap[i + 1] + 0.05 for i in range(len(MUS) - 1))
    # penalized score at the chosen pose beats the identity pose under the same
    # penalized objective
    spec = _spec(setup, MUS[-1], at=terminal)
    lat = spec.lattice(setup["queries"].coords[0], setup["n"], SPACING, 0)
    at_identity = ref.penalized_columns(setup["prepared"], setup["prepared"], lat,
                                        MUS[-1], np.array([1.0, 0, 0, 0]),
                                        np.zeros(3))["tanimoto_shape"]
    assert rows[MUS[-1]][1] > at_identity + 0.05


def _check_the_engine_finds_what_the_objectives_own_optimizer_finds(setup, run, mu):
    """An independent float64 optimizer on the reference objective, from several
    starts, against the engine's reported pose: same objective, so the engine's
    T' must be (nearly) its maximum and cannot exceed it."""
    spec = _spec(setup, mu, at=setup["terminal"])
    lattice = spec.lattice(setup["queries"].coords[0], setup["n"], SPACING, 0)
    prepared = setup["prepared"]

    def objective(x):
        q = _axis_angle_quat(float(np.linalg.norm(x[:3])), *(
            x[:3] if np.linalg.norm(x[:3]) > 0 else (1.0, 0.0, 0.0)))
        return -ref.penalized_columns(prepared, prepared, lattice, mu, q,
                                      x[3:])["tanimoto_shape"]

    rng = np.random.default_rng(5)
    best = np.inf
    for start in range(8):
        x0 = np.zeros(6) if start == 0 else np.concatenate(
            [rng.normal(scale=0.25, size=3), rng.normal(scale=0.5, size=3)])
        result = minimize(objective, x0, method="Nelder-Mead",
                          options=dict(xatol=1e-4, fatol=1e-8, maxiter=4000,
                                       maxfev=6000, adaptive=True))
        best = min(best, result.fun)
    reference_optimum = -best
    row = run(setup, spec)
    at_identity = -objective(np.zeros(6))
    assert reference_optimum > at_identity + 0.03      # the penalty does matter
    assert row[1] <= reference_optimum + 5e-3          # cannot beat the maximum
    assert row[1] >= reference_optimum - 0.01          # and gets close to it (measured: 6e-4 at mu=8)


def _check_a_wall_far_from_the_ligand_changes_nothing(setup, run):
    free = run(setup, None)
    far = run(setup, _spec(setup, 32.0, at=setup["terminal"],
                           offset=(0.0, 0.0, 25.0)))
    assert far[PENALTY_OVERLAP] == 0.0
    assert far[1] == pytest.approx(free[1], abs=2e-3)
    assert np.abs(far[13:16] - free[13:16]).max() < 0.05
    assert abs(abs(far[9]) - 1.0) < 2e-3


def _check_walls_on_opposite_ends_push_the_ligand_opposite_ways(setup, run):
    heavy = 24.0
    a = run(setup, _spec(setup, heavy, at=setup["terminal"]))
    b = run(setup, _spec(setup, heavy, at=setup["opposite"]))
    shift_a = _posed(setup, a).mean(axis=0) - setup["prepared"].mean(axis=0)
    shift_b = _posed(setup, b).mean(axis=0) - setup["prepared"].mean(axis=0)
    # each is pushed away from its own wall, so along the line between the two
    # ends they move in opposite directions: the penalty is where the atom is,
    # not a generic nudge
    axis = setup["prepared"][setup["opposite"]] - setup["prepared"][setup["terminal"]]
    axis = axis / np.linalg.norm(axis)
    assert float(shift_a @ axis) > 0.05, "the wall on the terminal end pushes away from it"
    assert float(shift_b @ axis) < -0.05, "the wall on the opposite end pushes the other way"
    pa = _posed(setup, a)[setup["terminal"]]
    pb = _posed(setup, b)[setup["opposite"]]
    wall_a = setup["queries"].frame(0)[0] @ setup["raw"][setup["terminal"]] \
        + setup["queries"].frame(0)[1]
    wall_b = setup["queries"].frame(0)[0] @ setup["raw"][setup["opposite"]] \
        + setup["queries"].frame(0)[1]
    assert np.linalg.norm(pa - wall_a) > 1.0
    assert np.linalg.norm(pb - wall_b) > 1.0


# One set of checks, run on each backend. Written out as plain functions (the
# repository inventory reads test names from the source, and
# ``suite_resources.json`` declares the CUDA ones as GPU tests, selected by name
# rather than by parameter id), so the CPU cases run in the ordinary lane.
_CUDA = [pytest.mark.skipif(not cuda.available(), reason="no CUDA extension"),
         pytest.mark.skipif(not device_present(), reason="no CUDA device")]


def _cuda(test):
    for mark in _CUDA:
        test = mark(test)
    return test


def test_cpu_self_alignment_without_a_penalty_is_the_identity(setup):
    _check_self_alignment_without_a_penalty_is_the_identity(setup, _cpu_row)


@_cuda
def test_cuda_self_alignment_without_a_penalty_is_the_identity(setup):
    _check_self_alignment_without_a_penalty_is_the_identity(setup, _cuda_row)


def test_cpu_a_receptor_atom_on_a_terminal_atom_is_a_real_clash(setup):
    _check_a_receptor_atom_on_a_terminal_atom_is_a_real_clash(setup, _cpu_row)


@_cuda
def test_cuda_a_receptor_atom_on_a_terminal_atom_is_a_real_clash(setup):
    _check_a_receptor_atom_on_a_terminal_atom_is_a_real_clash(setup, _cuda_row)


def test_cpu_the_search_avoids_the_penalty_monotonically_in_mu(setup):
    _check_the_search_avoids_the_penalty_monotonically_in_mu(setup, _cpu_row)


@_cuda
def test_cuda_the_search_avoids_the_penalty_monotonically_in_mu(setup):
    _check_the_search_avoids_the_penalty_monotonically_in_mu(setup, _cuda_row)


@pytest.mark.parametrize("mu", [8.0, 32.0])
def test_cpu_the_engine_finds_what_the_objectives_own_optimizer_finds(setup, mu):
    _check_the_engine_finds_what_the_objectives_own_optimizer_finds(
        setup, _cpu_row, mu)


@_cuda
@pytest.mark.parametrize("mu", [8.0, 32.0])
def test_cuda_the_engine_finds_what_the_objectives_own_optimizer_finds(setup, mu):
    _check_the_engine_finds_what_the_objectives_own_optimizer_finds(
        setup, _cuda_row, mu)


def test_cpu_a_wall_far_from_the_ligand_changes_nothing(setup):
    _check_a_wall_far_from_the_ligand_changes_nothing(setup, _cpu_row)


@_cuda
def test_cuda_a_wall_far_from_the_ligand_changes_nothing(setup):
    _check_a_wall_far_from_the_ligand_changes_nothing(setup, _cuda_row)


def test_cpu_walls_on_opposite_ends_push_the_ligand_opposite_ways(setup):
    _check_walls_on_opposite_ends_push_the_ligand_opposite_ways(setup, _cpu_row)


@_cuda
def test_cuda_walls_on_opposite_ends_push_the_ligand_opposite_ways(setup):
    _check_walls_on_opposite_ends_push_the_ligand_opposite_ways(setup, _cuda_row)
