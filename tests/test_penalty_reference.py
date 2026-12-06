"""The penalty field's contract, checked against the float64 reference.

No backend is involved: these tests pin what a penalty MEANS
(``doc/PENALTY_FIELD.md``) so the native implementations have something
independent to be held to. Geometry is synthetic throughout -- spheres and
slabs -- so nothing here depends on any particular receptor.
"""
import math

import numpy as np
import pytest

from roshambo3.penalty import (GaussianWall, PenaltyLattice, PenaltySpec,
                               apply_rigid)
from roshambo3.reference import penalty as ref
from roshambo3.reference.color import score_columns
from roshambo3.reference.overlap import ALPHA, PAIR_PREFACTOR, quaternion_matrix

IDENTITY_Q = np.array([1.0, 0.0, 0.0, 0.0])
ZERO_T = np.zeros(3)


def _slab(x_lo=-6.0, x_hi=0.0, pitch=1.5, half_width=9.0):
    """Receptor atoms filling a slab: protein for x < 0, solvent for x > 0."""
    xs = np.arange(x_lo, x_hi + 1e-9, pitch)
    ys = np.arange(-half_width, half_width + 1e-9, pitch)
    return np.array([(x, y, z) for x in xs for y in ys for z in ys])


def _wall(xyz=None, **kw):
    xyz = _slab() if xyz is None else xyz
    kw.setdefault("weights", 20.0)
    kw.setdefault("beta", 0.4)
    kw.setdefault("pad_a", 8.0)
    kw.setdefault("taper_a", 3.0)
    return GaussianWall(xyz, **kw)


def _box():
    return np.array([-3.0, -3.0, -3.0]), np.array([3.0, 3.0, 3.0])


def _molecule(seed=3, n=14):
    rng = np.random.default_rng(seed)
    step = rng.normal(size=(n, 3))
    step /= np.linalg.norm(step, axis=1, keepdims=True)
    xyz = np.cumsum(step * 1.5, axis=0)
    return xyz - xyz.mean(axis=0)


# ---------------------------------------------------------------- lattice type

def test_a_lattice_refuses_negative_nonfinite_and_misshapen_input():
    v = np.ones((3, 3, 3), np.float32)
    g = np.zeros((3, 3, 3, 3), np.float32)
    PenaltyLattice((0, 0, 0), 0.5, v, g)
    with pytest.raises(ValueError, match="non-negative"):
        PenaltyLattice((0, 0, 0), 0.5, -v, g)
    bad = v.copy()
    bad[1, 1, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        PenaltyLattice((0, 0, 0), 0.5, bad, g)
    with pytest.raises(ValueError, match="gradients"):
        PenaltyLattice((0, 0, 0), 0.5, v, g[..., :2])
    with pytest.raises(ValueError, match="spacing"):
        PenaltyLattice((0, 0, 0), 0.0, v, g)
    with pytest.raises(ValueError, match="at least two"):
        PenaltyLattice((0, 0, 0), 0.5, v[:1], g[:1])


def test_a_lattice_is_immutable_and_its_digest_names_its_content():
    lo, hi = _box()
    a = _wall().render(lo, hi, 0.5)
    b = _wall().render(lo, hi, 0.5)
    assert a.digest == b.digest
    with pytest.raises(ValueError):
        a.values[0, 0, 0] = 1.0
    with pytest.raises(AttributeError):
        a.spacing = 1.0
    c = _wall(weights=21.0).render(lo, hi, 0.5)
    assert c.digest != a.digest
    assert _wall().render(lo, hi, 0.4).digest != a.digest


def test_a_field_identity_names_its_content_and_placement():
    xyz = _slab()
    assert _wall(xyz).identity == _wall(xyz).identity
    assert _wall(xyz, beta=0.5).identity != _wall(xyz).identity
    rot = quaternion_matrix(np.array([0.9, 0.1, 0.2, 0.3]))
    assert (_wall(xyz, frame=(rot, np.ones(3))).identity
            != _wall(xyz).identity)


def test_a_wall_refuses_bad_parameters():
    xyz = _slab()
    with pytest.raises(ValueError, match="non-negative"):
        GaussianWall(xyz, weights=-1.0)
    with pytest.raises(ValueError, match="positive"):
        GaussianWall(xyz, beta=0.0)
    with pytest.raises(ValueError, match="taper_a"):
        GaussianWall(xyz, pad_a=4.0, taper_a=5.0)
    with pytest.raises(ValueError, match="xyz"):
        GaussianWall(np.zeros((4, 2)))


# --------------------------------------------------------------------- sampler

def test_the_sampler_returns_node_values_at_nodes_and_zero_outside():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.5)
    nx, ny, nz = lat.shape_xyz
    ix, iy, iz = nx // 2, ny // 2, nz // 2
    ax, ay, az = lat.axes()
    p = np.array([[ax[ix], ay[iy], az[iz]]])
    assert ref.sample_value(lat, p)[0] == pytest.approx(
        float(lat.values[iz, iy, ix]), rel=1e-12)
    assert ref.sample_gradient(lat, p)[0] == pytest.approx(
        lat.gradients[iz, iy, ix].astype(np.float64), rel=1e-12, abs=1e-12)
    outside = lat.origin - 1.0
    assert ref.sample_value(lat, outside[None, :])[0] == 0.0
    assert not ref.sample_gradient(lat, outside[None, :]).any()
    # the box is half open: its first node plane is inside, its last is outside
    assert ref.sample_value(lat, lat.origin[None, :])[0] == pytest.approx(
        float(lat.values[0, 0, 0]))
    assert ref.sample_value(lat, lat.upper[None, :])[0] == 0.0


def test_the_sampler_is_exact_for_a_trilinear_function():
    n = 5
    axes = np.arange(n, dtype=np.float64)
    z, y, x = np.meshgrid(axes, axes, axes, indexing="ij")
    f = 1.0 + 0.5 * x + 0.25 * y + 0.125 * z + 0.0625 * x * y * z
    grad = np.stack([0.5 + 0.0625 * y * z, 0.25 + 0.0625 * x * z,
                     0.125 + 0.0625 * x * y], axis=-1)
    lat = PenaltyLattice((0, 0, 0), 1.0, f, grad)
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.0, n - 1.0, size=(50, 3))
    want = (1.0 + 0.5 * pts[:, 0] + 0.25 * pts[:, 1] + 0.125 * pts[:, 2]
            + 0.0625 * pts.prod(axis=1))
    assert ref.sample_value(lat, pts) == pytest.approx(want, rel=1e-6)


# ------------------------------------------------------------ the Gaussian wall

def test_the_wall_is_non_negative_and_its_sign_is_a_subtraction():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.5)
    assert (lat.values >= 0).all() and lat.values.max() > 0
    mol = _molecule()
    cols = ref.penalized_columns(mol, mol, lat, 1.0, IDENTITY_Q, ZERO_T)
    base = ref.penalized_columns(mol, mol, lat, 0.0, IDENTITY_Q, ZERO_T)
    assert cols["penalty_overlap"] > 0
    assert cols["overlap_volume"] == pytest.approx(
        base["overlap_volume"] - cols["penalty_overlap"], rel=1e-12)
    assert cols["tanimoto_shape"] < base["tanimoto_shape"]


def test_a_wall_with_alpha_widths_is_the_receptor_overlap_volume():
    """beta = ALPHA/2 and weight = PAIR_PREFACTOR makes W the shape overlap of
    a library atom with the receptor atoms, so mu = 1 subtracts that volume."""
    xyz = np.array([[0.0, 0.0, 0.0], [2.0, 0.5, -1.0], [-1.5, 1.0, 1.0]])
    wall = GaussianWall(xyz, weights=PAIR_PREFACTOR, beta=0.5 * ALPHA)
    atom = np.array([[0.7, -0.4, 0.3]])
    from roshambo3.reference.overlap import pair_overlap
    assert wall.value(atom)[0] == pytest.approx(pair_overlap(xyz, atom),
                                                rel=1e-12)


def test_contact_clash_and_deep_burial_are_ordered_and_contact_is_nearly_free():
    wall = GaussianWall(np.zeros((1, 3)), weights=20.0, beta=0.4,
                        pad_a=8.0, taper_a=0.0)
    contact, clash, buried = (wall.value(np.array([[d, 0, 0.0]]))[0]
                              for d in (3.8, 2.0, 0.0))
    assert contact < clash < buried
    assert contact < 0.05 * clash
    # the stored gradient pushes a clashing atom away from the receptor atom
    g = wall.gradient(np.array([[2.0, 0, 0.0]]))[0]
    assert g[0] < 0 and abs(g[1]) < 1e-12 and abs(g[2]) < 1e-12


def test_a_substituent_into_protein_costs_more_than_one_into_solvent():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.4)
    anchor = np.array([[0.5, 0.0, 0.0], [1.5, 1.0, 0.0], [1.5, -1.0, 0.0]])
    into_solvent = np.vstack([anchor, [[4.0, 0.0, 0.0]]])
    into_protein = np.vstack([anchor, [[-3.0, 0.0, 0.0]]])
    e_solvent = ref.penalty_sum(lat, into_solvent, IDENTITY_Q, ZERO_T)
    e_protein = ref.penalty_sum(lat, into_protein, IDENTITY_Q, ZERO_T)
    e_anchor = ref.penalty_sum(lat, anchor, IDENTITY_Q, ZERO_T)
    assert e_protein - e_anchor > 20 * max(e_solvent - e_anchor, 1e-3)
    # at equal anchor fit: the same anchor atoms give the same anchor term
    assert ref.penalty_sum(lat, into_solvent[:3], IDENTITY_Q, ZERO_T) == e_anchor


def test_a_ligand_in_open_solvent_pays_nothing():
    """Zero because of the wall, not because the ligand left the lattice: the
    atoms are inside the lattice box, clear of the wall's taper band, and the
    same atoms moved into the slab pay a lot."""
    lo, hi = _box()
    wall = _wall()
    lat = wall.render(lo, hi, 0.4)
    cluster = np.array([[0, 0, 0], [1.4, 0, 0], [0, 1.4, 0], [0, 0, 1.4],
                        [-1.4, 0, 0], [0, -1.4, 0.0]])
    solvent = cluster + np.array([6.0, 0.0, 0.0])
    assert (solvent > lat.origin).all() and (solvent < lat.upper - 3.0).all()
    in_slab = cluster + np.array([-3.0, 0.0, 0.0])
    free = ref.penalty_sum(lat, solvent, IDENTITY_Q, ZERO_T)
    buried = ref.penalty_sum(lat, in_slab, IDENTITY_Q, ZERO_T)
    assert free < 0.1
    assert buried > 1000.0 * free


def test_the_lattice_matches_the_analytic_wall_and_the_error_shrinks_with_spacing():
    wall = _wall(taper_a=0.0)
    lo, hi = _box()
    rng = np.random.default_rng(5)
    pts = rng.uniform(-4.0, 4.0, size=(400, 3))
    errs = []
    for h in (0.8, 0.4):
        lat = wall.render(lo, hi, h)
        exact = wall.value(pts)
        got = ref.sample_value(lat, pts)
        errs.append(float(np.abs(got - exact).max() / exact.max()))
    assert errs[1] < errs[0]
    assert errs[1] < 2e-2


def test_stored_gradients_are_the_analytic_gradient_at_the_nodes():
    wall = _wall(taper_a=0.0)
    lo, hi = _box()
    lat = wall.render(lo, hi, 0.5)
    nx, ny, nz = lat.shape_xyz
    ax, ay, az = lat.axes()
    ix, iy, iz = nx // 3, ny // 2, nz // 2
    p = np.array([[ax[ix], ay[iy], az[iz]]])
    assert lat.gradients[iz, iy, ix].astype(np.float64) == pytest.approx(
        wall.gradient(p)[0], rel=1e-5, abs=1e-5)


def test_the_taper_zeroes_the_edge_and_leaves_the_core_alone():
    lo, hi = _box()
    tapered = _wall(taper_a=3.0).render(lo, hi, 0.5)
    plain = _wall(taper_a=0.0).render(lo, hi, 0.5)
    assert tapered.boundary_max() == 0.0
    assert plain.boundary_max() > 0.0
    nx, ny, nz = tapered.shape_xyz
    core = (slice(8, nz - 8), slice(8, ny - 8), slice(8, nx - 8))
    assert np.array_equal(tapered.values[core], plain.values[core])
    # the window slopes to zero smoothly: gradients stay finite and the
    # product rule term shows up only inside the taper
    assert np.isfinite(tapered.gradients).all()


def test_the_tapered_gradient_is_the_gradient_of_the_tapered_value():
    """Product rule check: finite differences of the rendered values, inside the
    taper, agree with the stored gradient channel to grid error."""
    wall = _wall(taper_a=4.0)
    lo, hi = _box()
    lat = wall.render(lo, hi, 0.25)
    nx, ny, nz = lat.shape_xyz
    iz, iy = nz // 2, ny // 2
    ix = 6                                  # inside the 4 A taper (6*0.25 = 1.5 A)
    node = lat.gradients[iz, iy, ix, 0]
    fd = (lat.values[iz, iy, ix + 1] - lat.values[iz, iy, ix - 1]) / (2 * 0.25)
    if abs(node) > 1e-3:
        assert node == pytest.approx(float(fd), rel=0.15)


# ----------------------------------------------------------------- the gradient

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_stored_gradient_pose_derivative_matches_finite_differences(seed):
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.25)
    rng = np.random.default_rng(seed)
    mol = _molecule(seed) + np.array([-1.0, 0.0, 0.0])
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    t = rng.normal(scale=0.5, size=3)
    analytic = ref.penalty_pose_gradient(lat, mol, q, t)
    numeric = ref.penalty_pose_gradient_numerical(lat, mol, q, t)
    scale = np.linalg.norm(numeric)
    assert scale > 1e-3
    assert np.linalg.norm(analytic - numeric) / scale < 0.06


def test_the_value_gradient_mismatch_is_reported_and_shrinks_with_spacing():
    lo, hi = _box()
    mol = _molecule() + np.array([-1.0, 0.0, 0.0])
    q, t = IDENTITY_Q, np.array([0.2, 0.1, -0.1])
    gaps = [ref.value_gradient_mismatch(_wall().render(lo, hi, h), mol, q, t)
            for h in (0.8, 0.4, 0.2)]
    assert gaps[2] < gaps[0]
    assert gaps[2] < 0.05


def test_a_descent_step_on_the_penalty_lowers_it():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.25)
    mol = _molecule() + np.array([-1.0, 0.0, 0.0])
    t = np.zeros(3)
    g = ref.penalty_pose_gradient(lat, mol, IDENTITY_Q, t)
    step = 0.05 * g[3:] / np.linalg.norm(g[3:])
    before = ref.penalty_sum(lat, mol, IDENTITY_Q, t)
    after = ref.penalty_sum(lat, mol, IDENTITY_Q, t - step)
    assert after < before


# -------------------------------------------------------------- the score columns

def test_zero_mu_or_no_lattice_is_the_baseline_exactly():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.5)
    mol = _molecule()
    other = _molecule(7)
    q = np.array([0.9, 0.1, 0.2, 0.3])
    t = np.array([0.3, -0.2, 0.1])
    base = score_columns(mol, other, np.zeros((0, 3)), np.zeros(0, np.int64),
                         np.zeros((0, 3)), np.zeros(0, np.int64),
                         np.zeros((1, 1)), np.zeros((1, 1)), 0.0, q, t)
    for lattice, mu in ((lat, 0.0), (None, 5.0)):
        got = ref.penalized_columns(mol, other, lattice, mu, q, t)
        assert got.pop("penalty_overlap") == 0.0
        assert got == base


def test_shape_only_keeps_column_zero_equal_to_column_one():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.5)
    got = ref.penalized_columns(_molecule(), _molecule(7), lat, 2.0,
                                IDENTITY_Q, np.array([-1.0, 0.0, 0.0]))
    assert got["tanimoto_combination"] == got["tanimoto_shape"]


def test_the_penalized_denominator_never_shrinks_and_the_tanimoto_only_drops():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.5)
    mol = _molecule()
    for mu in (0.0, 0.1, 1.0, 10.0, 1000.0):
        c = ref.penalized_columns(mol, mol, lat, mu, IDENTITY_Q,
                                  np.array([-1.0, 0.0, 0.0]))
        den = (c["self_overlap_query"] + c["self_overlap_library"]
               - c["overlap_volume"])
        den0 = c["self_overlap_query"] + c["self_overlap_library"] - (
            c["overlap_volume"] + c["penalty_overlap"])
        assert den >= den0 > 0
        assert -1.0 < c["tanimoto_shape"] <= 1.0


def test_mixing_one_ignores_the_penalty_and_mixing_blends_the_penalized_shape():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.5)
    mol = _molecule()
    feat = mol[:3] * 0.9
    types = np.array([1, 2, 1])
    r = np.ones((3, 3))
    p = np.diag([0.0, 1.0, 1.0])
    pose = (np.array([0.95, 0.05, 0.1, 0.0]), np.array([-1.0, 0.0, 0.0]))
    args = dict(query_color=feat, query_types=types, library_color=feat,
                library_types=types, interaction_r=r, interaction_p=p)
    off = ref.penalized_columns(mol, mol, None, 0.0, *pose, **args, mixing=1.0)
    on = ref.penalized_columns(mol, mol, lat, 4.0, *pose, **args, mixing=1.0)
    assert on["tanimoto_combination"] == off["tanimoto_combination"]
    half = ref.penalized_columns(mol, mol, lat, 4.0, *pose, **args, mixing=0.5)
    assert half["tanimoto_combination"] == pytest.approx(
        0.5 * half["tanimoto_shape"] + 0.5 * half["tanimoto_color"],
        rel=1e-12)
    assert half["tanimoto_shape"] < off["tanimoto_shape"]


def test_a_negative_mu_is_refused():
    lo, hi = _box()
    lat = _wall().render(lo, hi, 0.5)
    with pytest.raises(ValueError, match="mu"):
        ref.penalized_columns(_molecule(), _molecule(), lat, -1.0,
                              IDENTITY_Q, ZERO_T)


# ------------------------------------------------------------------------ frames

def test_placing_a_receptor_in_a_frame_is_undone_by_the_inverse_transform():
    xyz = _slab()
    rot = quaternion_matrix(np.array([0.8, 0.3, -0.2, 0.4]))
    t = np.array([1.0, -2.0, 0.5])
    placed = apply_rigid(xyz, rot, t)
    back = (placed - t) @ rot
    assert back == pytest.approx(xyz, abs=1e-12)
    with pytest.raises(ValueError, match="orthogonal"):
        apply_rigid(xyz, 2.0 * np.eye(3), t)
    with pytest.raises(ValueError, match="reflection"):
        apply_rigid(xyz, np.diag([1.0, 1.0, -1.0]), t)


def test_the_penalty_is_invariant_under_moving_receptor_and_ligand_together():
    xyz = _slab()
    mol = _molecule() + np.array([-1.0, 0.0, 0.0])
    rot = quaternion_matrix(np.array([0.8, 0.3, -0.2, 0.4]))
    t = np.array([1.0, -2.0, 0.5])
    wall_a = GaussianWall(xyz, weights=20.0, beta=0.4, taper_a=0.0)
    wall_b = GaussianWall(apply_rigid(xyz, rot, t), weights=20.0, beta=0.4,
                          taper_a=0.0, frame=(rot, t))
    a = wall_a.value(mol).sum()
    b = wall_b.value(apply_rigid(mol, rot, t)).sum()
    assert a == pytest.approx(b, rel=1e-10)


# ------------------------------------------------------------------ hardening

def test_an_oversized_lattice_is_refused_with_a_clear_message():
    wall = _wall(max_nodes=1000)
    lo, hi = _box()
    with pytest.raises(MemoryError, match="max_nodes"):
        wall.render(lo, hi, 0.25)
    with pytest.raises(ValueError, match="max_nodes"):
        _wall(max_nodes=4)


def test_concurrent_requests_for_one_lattice_share_one_render():
    from concurrent.futures import ThreadPoolExecutor

    renders = []

    class Counting:
        identity = "counting"

        def __init__(self):
            self.inner = _wall()

        def render(self, box_lo, box_hi, spacing_a):
            renders.append(1)
            return self.inner.render(box_lo, box_hi, spacing_a)

    spec = PenaltySpec(Counting(), 1.0)
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    with ThreadPoolExecutor(max_workers=8) as pool:
        lattices = list(pool.map(lambda _: spec.lattice(coords, 2, 0.5),
                                 range(16)))
    assert len(renders) == 1
    assert all(lat is lattices[0] for lat in lattices)


from roshambo3.penalty import Receptor, load_receptor  # noqa: E402


# ------------------------------------------------------------------ receptors

_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.500   0.000   0.000  1.00  0.00           C
ATOM      3  O   ALA A   1       2.100   1.100   0.000  1.00  0.00           O
ATOM      4  H   ALA A   1       0.000   1.000   0.000  1.00  0.00           H
HETATM    5  O   HOH A   2       5.000   5.000   5.000  1.00  0.00           O
HETATM    6  S   SO4 A   3      -3.000   0.000   0.000  1.00  0.00           S
END
"""


def test_a_receptor_loads_heavy_atoms_with_radii_and_drops_waters(tmp_path):
    path = tmp_path / "pocket.pdb"
    path.write_text(_PDB)
    rec = load_receptor(path)
    assert len(rec) == 4                      # N, C, O, S: no hydrogen, no water
    assert rec.radii.tolist() == [1.55, 1.70, 1.52, 1.80]
    assert rec.xyz[0].tolist() == [0.0, 0.0, 0.0]
    kept = load_receptor(path, exclude_residues=())
    assert len(kept) == 5
    custom = load_receptor(path, radii={7: 1.6})
    assert custom.radii[0] == 1.6
    with pytest.raises(ValueError, match="unrecognized"):
        load_receptor(tmp_path / "pocket.xyz")
    with pytest.raises(ValueError, match="radii"):
        Receptor(np.zeros((2, 3)), radii=[1.0, -1.0])


def test_from_receptor_places_the_receptor_in_the_frame():
    rec = Receptor(_slab(), 1.7)
    rot = quaternion_matrix(np.array([0.8, 0.3, -0.2, 0.4]))
    t = np.array([1.0, -2.0, 0.5])
    placed = GaussianWall.from_receptor(rec, (rot, t), beta=0.5)
    assert placed.xyz == pytest.approx(apply_rigid(rec.xyz, rot, t), abs=1e-12)
    assert (placed.identity
            != GaussianWall.from_receptor(rec, (np.eye(3), t), beta=0.5).identity)


def test_a_weight_too_large_for_a_half_precision_field_is_refused():
    """CUDA's merged search field is half precision: a merge past the half range
    would become infinity and the search would run on NaN, so native_rows
    refuses it when asked for a half-precision backend."""
    wall = GaussianWall(np.array([[0.0, 0.0, 0.0]]), weights=8.4)
    coords = np.zeros((1, 2, 3))
    modest = PenaltySpec(wall, 4.0)
    assert len(modest.native_rows(coords, [1], 0.8, half_field=True)) == 1
    huge = PenaltySpec(wall, 1.0e7)
    huge.native_rows(coords, [1], 0.8)                       # float field: fine
    with pytest.raises(ValueError, match="half-precision"):
        huge.native_rows(coords, [1], 0.8, half_field=True)


def test_the_box_is_half_open_on_a_lattice_that_is_nonzero_at_its_edge():
    """The tapered test lattices are zero at both faces and cannot tell an open
    face from a closed one; a flat lattice can."""
    lat = PenaltyLattice((0.0, 0.0, 0.0), 0.5, np.ones((3, 3, 3), np.float32),
                         np.zeros((3, 3, 3, 3), np.float32))
    inside = np.array([[0.0, 0.5, 0.5], [0.99, 0.5, 0.5], [0.5, 0.99, 0.99]])
    assert ref.sample_value(lat, inside) == pytest.approx([1.0, 1.0, 1.0])
    last_plane = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    assert not ref.sample_value(lat, last_plane).any()


def test_the_half_range_guard_counts_the_gradient_term_as_well_as_the_value():
    """A narrow Gaussian has a gradient larger than its value in reduced units,
    so the gradient sets the peak a half-precision merge must hold. The weight
    that fits by value alone must still be refused when the gradient overflows."""
    from roshambo3.penalty import HALF_FIELD_LIMIT, _COORD_SCALE, _SHAPE_PREFACTOR

    wall = GaussianWall(np.array([[0.0, 0.0, 0.0]]), weights=8.0, beta=3.0)
    coords = np.zeros((1, 2, 3))
    probe = PenaltySpec(wall, 1.0)
    lat = probe.lattice(coords[0], 1, 0.5, 0)
    by_value = float(lat.values.max()) / _SHAPE_PREFACTOR
    by_gradient = float(np.abs(lat.gradients).max()) / (_SHAPE_PREFACTOR * _COORD_SCALE)
    assert by_gradient > by_value, "this wall must be gradient-dominated"
    assert lat.peak == pytest.approx(by_gradient, rel=1e-6)
    # fits by value (mu * by_value < limit) but not by gradient
    mu = 0.5 * HALF_FIELD_LIMIT * (1.0 / by_value + 1.0 / by_gradient)
    assert mu * by_value < HALF_FIELD_LIMIT < mu * by_gradient
    with pytest.raises(ValueError, match="half-precision"):
        PenaltySpec(wall, mu).native_rows(coords, [1], 0.5, half_field=True)
    assert PenaltySpec(wall, 0.9 * HALF_FIELD_LIMIT / by_gradient).native_rows(
        coords, [1], 0.5, half_field=True)


def test_a_lattice_far_from_its_query_is_refused_by_name():
    class Far:
        identity = "far"

        def render(self, box_lo, box_hi, spacing_a):
            n = 4
            return PenaltyLattice((1.0e9, 0.0, 0.0), spacing_a,
                                  np.ones((n, n, n), np.float32),
                                  np.zeros((n, n, n, 3), np.float32))

    spec = PenaltySpec(Far(), 1.0)
    with pytest.raises(ValueError, match="too far from the query"):
        spec.native_rows(np.zeros((1, 2, 3)), [1], 0.5)


def test_a_spec_survives_copy_and_pickle_and_a_config_that_carries_it():
    import copy
    import dataclasses
    import pickle

    from roshambo3.engine import ScreenConfig

    spec = PenaltySpec(_wall(), 2.0)
    config = ScreenConfig(penalty=spec)
    assert dataclasses.asdict(config)["penalty"] is not None  # recorded in manifests
    for clone in (copy.deepcopy(spec), pickle.loads(pickle.dumps(spec))):
        assert clone.identity == spec.identity
        lo, hi = _box()
        assert clone.field.render(lo, hi, 0.5).digest == spec.field.render(
            lo, hi, 0.5).digest
        with pytest.raises(ValueError):          # the copy is sealed again
            clone.field.xyz[0, 0] = 99.0
        with pytest.raises(AttributeError, match="immutable"):
            clone.field.pad_a = 99.0


def test_the_lattice_cache_is_sized_for_the_screen_and_evicts_least_recently_used():
    renders = []

    class Counting:
        identity = "counting"

        def render(self, box_lo, box_hi, spacing_a):
            renders.append(1)
            return _wall().render(box_lo, box_hi, spacing_a)

    spec = PenaltySpec(Counting(), 1.0)
    queries = np.stack([np.zeros((2, 3)) + [float(i), 0.0, 0.0]
                        for i in range(70)])
    counts = np.full(70, 1)
    spec.native_rows(queries, counts, 0.5)
    first_pass = len(renders)
    spec.native_rows(queries, counts, 0.5)          # every query again, as the
    assert len(renders) == first_pass == 70         # engine does per block
    # eviction order: with room for three, the one just used survives
    small = PenaltySpec(Counting(), 1.0)
    small.cache_limit = 3
    boxes = [np.zeros((2, 3)) + [10.0 * i, 0.0, 0.0] for i in range(4)]
    kept = small.lattice(boxes[0], 1, 0.5)
    small.lattice(boxes[1], 1, 0.5)
    small.lattice(boxes[2], 1, 0.5)
    assert small.lattice(boxes[0], 1, 0.5) is kept   # touch: now most recent
    small.lattice(boxes[3], 1, 0.5)                  # evicts boxes[1], not [0]
    assert small.lattice(boxes[0], 1, 0.5) is kept
    before = len(renders)
    small.lattice(boxes[1], 1, 0.5)
    assert len(renders) == before + 1                # boxes[1] had been evicted
