"""The penalty field on the CPU: native gate, end to end, and refusals.

``tests/penalty_field.cpp`` checks the native merge against independent
oracles. This file checks the Python-visible behavior through
``cpu.prepare_combo_shape_evaluators`` and ``cpu.score_pairs`` (the route the
CPU worker uses for shape-only screening): that the reported columns satisfy the
contract in ``doc/PENALTY_FIELD.md``, that the pose search actually follows the
penalty, that ``mu = 0`` is the baseline bit for bit, and that what cannot be
honored is refused by name. Geometry is synthetic (a slab of receptor atoms),
and the query and library molecules are the committed anchor fixture's.
"""
import platform
import subprocess
from pathlib import Path

import numpy as np
import pytest

from roshambo3.backend import cpu
from roshambo3.optimizer import lr_t_for_steps
from roshambo3.penalty import GaussianWall, PenaltyLattice, PenaltySpec
from roshambo3.reference import penalty as ref
from roshambo3.reference.color import apply_pose_elementwise
from roshambo3.reference.overlap import pair_overlap
from roshambo3.scores import N_SCORE_COLUMNS, PENALTY_OVERLAP
from tests.cpu_retained_field import FAST_SHAPE

ROOT = Path(__file__).resolve().parents[1]
CPU_SRC = ROOT / "src/roshambo3/backend/_cpu_src"
ANCHOR = ROOT / "tests/data/anchor_fixture.npz"

cpu.extension()  # Required native code is a test prerequisite, never a skip.

SPACING = FAST_SHAPE["field_h"]
N_LIBRARY = 24


def test_native_penalty_field_gate(tmp_path):
    """Compile and run tests/penalty_field.cpp against the CPU sources."""
    executable = tmp_path / "penalty-field"
    if platform.machine() in ("aarch64", "arm64"):
        base = ["g++", "-O2", "-std=c++17", "-march=armv8-a+simd",
                "-I", str(CPU_SRC), "-c"]
        objects = []
        for name in ("shape_evaluator.cpp", "shape_field_evaluator.cpp",
                     "field_neon.cpp", "cpu_platform.cpp"):
            obj = tmp_path / f"{name}.o"
            result = subprocess.run(base + [str(CPU_SRC / name), "-o", str(obj)],
                                    cwd=ROOT, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            objects.append(str(obj))
        fp16_obj = tmp_path / "field_neon_fp16.cpp.o"
        result = subprocess.run(
            ["g++", "-O2", "-std=c++17", "-march=armv8.2-a+fp16",
             "-I", str(CPU_SRC), "-c", str(CPU_SRC / "field_neon_fp16.cpp"),
             "-o", str(fp16_obj)], cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        objects.append(str(fp16_obj))
        test_obj = tmp_path / "penalty_field_test.o"
        result = subprocess.run(
            base + [str(ROOT / "tests/penalty_field.cpp"), "-o", str(test_obj)],
            cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        objects.append(str(test_obj))
        link = subprocess.run(["g++", *objects, "-o", str(executable)],
                              cwd=ROOT, capture_output=True, text=True)
    else:
        link = subprocess.run(
            ["g++", "-O2", "-march=x86-64-v3", "-std=c++17", "-I", str(CPU_SRC),
             str(CPU_SRC / "shape_evaluator.cpp"),
             str(CPU_SRC / "shape_field_evaluator.cpp"),
             str(ROOT / "tests/penalty_field.cpp"), "-o", str(executable)],
            cwd=ROOT, capture_output=True, text=True)
    assert link.returncode == 0, link.stderr
    run = subprocess.run([str(executable)], cwd=ROOT, capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "PASS penalty field" in run.stdout


# ---------------------------------------------------------------- end to end

@pytest.fixture(scope="module")
def anchor():
    z = np.load(ANCHOR, allow_pickle=False)
    return dict(qc=np.ascontiguousarray(z["query_coords"][:2]),
                qn=np.ascontiguousarray(z["query_n_atoms"][:2]),
                lib=np.ascontiguousarray(z["library_coords"][:N_LIBRARY]),
                lcnt=np.ascontiguousarray(z["library_counts"][:N_LIBRARY]))


def _slab():
    """Receptor atoms filling x in [2, 5] A beside the query, protein-like
    spacing; the query molecules are a few Angstrom across, so free poses reach
    into it."""
    xs = np.arange(2.0, 5.0 + 1e-9, 2.0)
    ys = np.arange(-6.0, 6.0 + 1e-9, 2.0)
    return np.array([(x, y, z) for x in xs for y in ys for z in ys])


def _wall():
    # Weights chosen so the free poses' penalty is the size of the overlap it
    # competes with (tens of cubic Angstrom against volumes near 80), not so
    # large that any wall-avoiding pose trivially wins.
    return GaussianWall(_slab(), weights=1.0, beta=0.4, pad_a=10.0,
                        taper_a=4.0)


def _fields(anchor, spec, **kw):
    return cpu.prepare_combo_shape_evaluators(
        anchor["qc"], anchor["qn"], shape_backend="pipelined_field",
        shape_grain="library_atom", shape_width=8,
        field_spacing_angstrom=SPACING, field_padding_angstrom=8.,
        penalty=spec, **kw)


def _score(anchor, fields, policy=None):
    """Every library row against both queries, on the prepared field route."""
    n = N_LIBRARY
    pq = np.repeat(np.arange(2, dtype=np.int32), n)
    pl = np.tile(np.arange(n, dtype=np.int32), 2)
    return cpu.score_pairs(
        query_coords=anchor["qc"], query_n_atoms=anchor["qn"],
        library_coords=anchor["lib"], library_counts=anchor["lcnt"],
        pair_query_row=pq, pair_library_row=pl, color=False, mixing=0.,
        steps=25, start_mode=1, lr_q=.1, lr_t=lr_t_for_steps(25), threads=1,
        prepared_query_fields=fields, final_start_policy=policy, **FAST_SHAPE)


def _xyz(anchor):
    lib = [anchor["lib"][i, :int(anchor["lcnt"][i, 0]), :3].astype(np.float64)
           for i in range(N_LIBRARY)]
    qry = [anchor["qc"][q, :int(anchor["qn"][q]), :3].astype(np.float64)
           for q in range(2)]
    return qry, lib


@pytest.mark.parametrize("policy", [None, "all_start"])
def test_penalized_rows_satisfy_the_contract(anchor, policy):
    mu = 1.5
    spec = PenaltySpec(_wall(), mu)
    rows = _score(anchor, _fields(anchor, spec), policy)
    assert rows.shape == (2 * N_LIBRARY, N_SCORE_COLUMNS)
    assert np.isfinite(rows).all()
    qry, lib = _xyz(anchor)
    lattices = [spec.lattice(anchor["qc"][q], int(anchor["qn"][q]), SPACING)
                for q in range(2)]
    pen = rows[:, PENALTY_OVERLAP].astype(np.float64)
    assert (pen >= 0).all() and (pen > 0).any()
    for r, row in enumerate(rows):
        q, i = divmod(r, N_LIBRARY)
        pose_q, pose_t = row[9:13].astype(np.float64), row[13:16].astype(np.float64)
        posed = apply_pose_elementwise(lib[i], pose_q, pose_t)
        # E: the lattice interpolant at the reported pose, in volume units.
        want_e = mu * ref.penalty_sum(lattices[q], lib[i], pose_q, pose_t)
        assert row[PENALTY_OVERLAP] == pytest.approx(want_e, rel=2e-3, abs=2e-3)
        # V_AB reported is the exact overlap minus the penalty volume.
        exact = pair_overlap(qry[q], posed)
        assert row[3] + row[PENALTY_OVERLAP] == pytest.approx(exact, rel=2e-4)
        # T' is the Tanimoto of the penalized overlap, column 0 equals column 1.
        denom = row[5] + row[6] - row[3]
        assert denom > 0
        assert row[1] == pytest.approx(row[3] / denom, rel=1e-5)
        assert row[0] == row[1]
        assert row[1] <= 1.0


def test_mu_zero_is_the_baseline_bit_for_bit(anchor):
    base = _score(anchor, _fields(anchor, None))
    zero = _score(anchor, _fields(anchor, PenaltySpec(_wall(), 0.0)))
    assert np.array_equal(base, zero)
    assert not base[:, PENALTY_OVERLAP].any()
    assert _fields(anchor, PenaltySpec(_wall(), 0.0)) is not None


def test_the_search_follows_the_penalty_not_just_the_report(anchor):
    """Joint optimization, not rescoring: with a heavy enough weight the search
    moves poses to where the penalized objective is better. Measured against the
    unpenalized run's poses scored under the SAME penalized objective, so a
    search that only reported the penalty (and kept the stock poses) would tie
    at best. The poses move modestly (25 steps from the canonical starts), which
    is why the weight is large; at mu = 16 on this wall the mean penalty drops
    by about 27% and every pair's penalized Tanimoto improves."""
    mu = 16.0
    spec = PenaltySpec(_wall(), mu)
    free = _score(anchor, _fields(anchor, None))
    walled = _score(anchor, _fields(anchor, spec))
    qry, lib = _xyz(anchor)
    lattices = [spec.lattice(anchor["qc"][q], int(anchor["qn"][q]), SPACING)
                for q in range(2)]
    pen_at_free, score_at_free = [], []
    for r, row in enumerate(free):
        q, i = divmod(r, N_LIBRARY)
        cols = ref.penalized_columns(qry[q], lib[i], lattices[q], mu,
                                     row[9:13].astype(np.float64),
                                     row[13:16].astype(np.float64))
        pen_at_free.append(cols["penalty_overlap"])
        score_at_free.append(cols["tanimoto_shape"])
    score_at_free = np.asarray(score_at_free)
    assert np.mean(pen_at_free) > 50.0, "the wall must matter to the free poses"
    assert walled[:, PENALTY_OVERLAP].mean() < 0.85 * np.mean(pen_at_free)
    assert walled[:, 1].mean() > score_at_free.mean() + 0.01
    assert (walled[:, 1] > score_at_free).mean() >= 0.9
    # The price is raw overlap: the walled poses fit the query worse than the
    # free ones, on the unpenalized Tanimoto.
    v_raw = walled[:, 3] + walled[:, PENALTY_OVERLAP]
    raw_t = v_raw / (walled[:, 5] + walled[:, 6] - v_raw)
    assert raw_t.mean() < free[:, 1].mean()


def test_each_query_row_gets_its_own_lattice(anchor):
    spec = PenaltySpec(_wall(), 1.0)
    handle = _fields(anchor, spec)
    rows = _score(anchor, handle)
    lat0 = spec.lattice(anchor["qc"][0], int(anchor["qn"][0]), SPACING)
    lat1 = spec.lattice(anchor["qc"][1], int(anchor["qn"][1]), SPACING)
    # different query boxes render different lattices (same wall, different box)
    assert lat0.digest != lat1.digest
    assert np.isfinite(rows).all()


def _far_wall():
    # The same slab 60 A away: it exists, and no pose reaches it.
    return GaussianWall(_slab() + np.array([60.0, 0.0, 0.0]), weights=1.0,
                        beta=0.4, pad_a=10.0, taper_a=4.0)


@pytest.mark.parametrize("order", ["wall_first", "wall_second"])
def test_per_query_fields_reach_their_own_rows_in_the_native_scorer(anchor, order):
    """Two genuinely different fields, one per query: the wall that touches the
    query must show up in that query's rows and no other. A scorer that applied
    row 0's lattice to every query (or the reverse) fails one of the two
    assertions whichever order the fields come in."""
    fields = [_wall(), _far_wall()]
    if order == "wall_second":
        fields.reverse()
    rows = _score(anchor, _fields(anchor, PenaltySpec(fields, 4.0)))
    n = N_LIBRARY
    per_query = [rows[:n, PENALTY_OVERLAP], rows[n:, PENALTY_OVERLAP]]
    walled, free = (0, 1) if order == "wall_first" else (1, 0)
    assert per_query[walled].max() > 1.0, "the wall beside the query was not seen"
    assert np.array_equal(per_query[free], np.zeros(n, np.float32)), (
        "the far wall must cost nothing, and the other query's wall must not "
        "leak into this query's rows")


# ------------------------------------------------------------------- refusals

def test_an_analytic_shape_backend_refuses_a_penalty(anchor):
    spec = PenaltySpec(_wall(), 1.0)
    with pytest.raises(ValueError, match="field shape backend"):
        cpu.prepare_combo_shape_evaluators(
            anchor["qc"], anchor["qn"], shape_backend="scalar_analytic",
            shape_grain="scalar", penalty=spec)


def test_a_lattice_at_the_wrong_spacing_is_refused_at_the_boundary(anchor):
    class WrongSpacing:
        identity = "wrong-spacing"

        def render(self, box_lo, box_hi, spacing_a):
            return _wall().render(box_lo, box_hi, spacing_a * 2.0)

    with pytest.raises(ValueError, match="spacing"):
        _fields(anchor, PenaltySpec(WrongSpacing(), 1.0))


def test_the_native_boundary_checks_row_counts_and_accepts_null_rows(anchor):
    spec = PenaltySpec(_wall(), 1.0)
    rows = spec.native_rows(anchor["qc"], anchor["qn"], SPACING)
    ext = cpu.extension()
    args = (np.ascontiguousarray(anchor["qc"], dtype=np.float32),
            np.ascontiguousarray(anchor["qn"], dtype=np.int32), 4, 2, 8,
            SPACING, 8.0, 0, 0)
    with pytest.raises(ValueError, match="one entry per query row"):
        ext.prepare_combo_shape_evaluators(*args, rows[:1])
    with pytest.raises(ValueError, match="penalty is None or"):
        ext.prepare_combo_shape_evaluators(*args, [rows[0][:5], rows[1]])
    mixed = ext.prepare_combo_shape_evaluators(*args, [rows[0], None])
    assert mixed.n_queries == 2
    assert "penalty lattice merged" in mixed.stamps[0]["reduction"]
    assert "penalty" not in mixed.stamps[1]["reduction"]


def test_a_penalty_spec_validates_and_names_its_content():
    wall = _wall()
    with pytest.raises(ValueError, match="mu"):
        PenaltySpec(wall, -1.0)
    with pytest.raises(ValueError, match="mu"):
        PenaltySpec(wall, float("nan"))
    with pytest.raises(TypeError):
        PenaltySpec(object(), 1.0)
    assert PenaltySpec(wall, 1.0).identity != PenaltySpec(wall, 2.0).identity
    assert PenaltySpec(wall, 1.0).identity == PenaltySpec(_wall(), 1.0).identity
    assert not PenaltySpec(wall, 0.0).active
    assert PenaltySpec(wall, 0.0).native_rows(np.zeros((1, 4, 4)),
                                              np.array([4]), 0.5) is None


def test_the_prepared_handle_reports_the_penalty_in_its_stamp(anchor):
    spec = PenaltySpec(_wall(), 1.0)
    stamps = _fields(anchor, spec).stamps
    digest = spec.lattice(anchor["qc"][0], int(anchor["qn"][0]),
                          SPACING).digest
    assert digest in stamps[0]["reduction"]
    assert "mu=1.0" in stamps[0]["reduction"]
    assert "penalty" not in _fields(anchor, None).stamps[0]["reduction"]


def test_the_engine_refuses_a_penalty_on_a_route_that_does_not_carry_it():
    from roshambo3.engine import Engine, ScreenConfig

    config = ScreenConfig(penalty=PenaltySpec(_wall(), 1.0))
    with pytest.raises(NotImplementedError, match="CPU worker route"):
        Engine(backend="cpu").run(object(), None, config)


def test_a_penalty_is_compatible_with_implicit_cpu_worker_dispatch():
    from roshambo3.engine import ScreenConfig
    from roshambo3.engine.engine import _cpu_worker_config_compatible

    assert _cpu_worker_config_compatible(ScreenConfig())
    assert _cpu_worker_config_compatible(
        ScreenConfig(penalty=PenaltySpec(_wall(), 1.0)))


# ------------------------------------------------------------- combo (color)

def _combo_data(anchor):
    """The anchor molecules with three color features each: two of type 1 and
    one of type 2, placed on the molecule's first atoms. Real atoms first, then
    the features grouped by ascending type, as the color layout requires."""
    nq, nl = 2, N_LIBRARY
    n_feat = 3
    qlen = anchor["qc"].shape[1] + n_feat
    qc = np.zeros((nq, qlen, 4), np.float32)
    qt = np.zeros((nq, qlen), np.int32)
    for q in range(nq):
        n = int(anchor["qn"][q])
        qc[q, :n] = anchor["qc"][q, :n]
        for slot, (atom, typ) in enumerate(((0, 1), (1, 1), (2, 2))):
            qc[q, n + slot, :3] = anchor["qc"][q, atom, :3]
            qc[q, n + slot, 3] = 1.0
            qt[q, n + slot] = typ
    llen = anchor["lib"].shape[1] + n_feat
    lib = np.zeros((nl, llen, 4), np.float32)
    counts = np.zeros((nl, 3), np.uint8)
    for i in range(nl):
        n = int(anchor["lcnt"][i, 0])
        lib[i, :n] = anchor["lib"][i, :n]
        for slot, atom in enumerate((0, 1, 2)):
            lib[i, n + slot, :3] = anchor["lib"][i, atom, :3]
            lib[i, n + slot, 3] = 1.0
        counts[i] = (n, 2, 1)
    widths = np.zeros((3, 3), np.float32)
    heights = np.zeros((3, 3), np.float32)
    widths[1:, 1:] = 1.0
    heights[1, 1] = heights[2, 2] = 1.0
    return dict(
        query_coords=qc, query_types=qt,
        query_n_atoms=np.ascontiguousarray(anchor["qn"]),
        library_coords=lib, library_counts=counts,
        pair_query_row=np.repeat(np.arange(nq, dtype=np.int32), nl),
        pair_library_row=np.tile(np.arange(nl, dtype=np.int32), nq),
        interaction_r=widths, interaction_p=heights)


def _combo_score(data, spec, mixing, grain):
    from roshambo3.reference.color import MODE_COMBO_OPTIMAL

    shape = dict(shape_backend="pipelined_field", shape_grain="library_atom",
                 shape_width=8, field_spacing_angstrom=SPACING,
                 field_padding_angstrom=8.)
    evaluators = cpu.prepare_combo_shape_evaluators(
        data["query_coords"], data["query_n_atoms"], penalty=spec, **shape)
    shared = cpu.prepare_combo_shared_pose_queries(
        data["query_coords"], data["query_types"], data["query_n_atoms"],
        data["interaction_r"], data["interaction_p"],
        shape_evaluators=evaluators, **shape)
    return cpu.score_pairs(
        **data, color=True, color_mode=MODE_COMBO_OPTIMAL, color_grain=grain,
        steps=25, lr_q=.1, lr_t=lr_t_for_steps(25), start_mode=1,
        mixing=mixing, threads=1, pose_contract="shared_fp32_reduced_v1",
        shape_backend="pipelined_field", shape_grain="library_atom",
        shape_width=8, shape_field_spacing_angstrom=SPACING,
        shape_field_padding_angstrom=8.,
        prepared_shared_pose_queries=shared,
        prepared_shape_evaluators=evaluators)


@pytest.mark.parametrize("grain", [0, 11, 16])
def test_combo_rows_carry_the_penalized_shape_channel(anchor, grain):
    mu, mixing = 16.0, 0.5
    data = _combo_data(anchor)
    spec = PenaltySpec(_wall(), mu)
    rows = _combo_score(data, spec, mixing, grain)
    assert rows.shape == (2 * N_LIBRARY, N_SCORE_COLUMNS)
    assert np.isfinite(rows).all()
    qry, lib = _xyz(anchor)
    lattices = [spec.lattice(data["query_coords"][q], int(data["query_n_atoms"][q]),
                             SPACING) for q in range(2)]
    assert (rows[:, PENALTY_OVERLAP] > 0).any()
    for r, row in enumerate(rows):
        q, i = divmod(r, N_LIBRARY)
        pose_q, pose_t = row[9:13].astype(np.float64), row[13:16].astype(np.float64)
        want_e = mu * ref.penalty_sum(lattices[q], lib[i], pose_q, pose_t)
        assert row[PENALTY_OVERLAP] == pytest.approx(want_e, rel=2e-3, abs=2e-3)
        exact = pair_overlap(qry[q], apply_pose_elementwise(lib[i], pose_q, pose_t))
        assert row[3] + row[PENALTY_OVERLAP] == pytest.approx(exact, rel=2e-4)
        denom = row[5] + row[6] - row[3]
        assert row[1] == pytest.approx(row[3] / denom, rel=1e-5)
        # column 0 is the mix of the PENALIZED shape and the color Tanimoto
        assert row[0] == pytest.approx((1 - mixing) * row[1] + mixing * row[2],
                                       rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("grain", [0, 11, 16])
def test_at_mixing_one_the_penalty_cannot_change_the_color_search(anchor, grain):
    """No steric term when the caller asked for color only: the pose, the color
    columns and column 0 are identical with and without the penalty; only the
    shape columns (1, 3) and the penalty column differ."""
    data = _combo_data(anchor)
    free = _combo_score(data, None, 1.0, grain)
    walled = _combo_score(data, PenaltySpec(_wall(), 16.0), 1.0, grain)
    same = [0, 2, 4, 7, 8] + list(range(9, 20))
    assert np.array_equal(free[:, same], walled[:, same])
    assert (walled[:, PENALTY_OVERLAP] > 0).any()
    assert not np.array_equal(free[:, 3], walled[:, 3])


@pytest.mark.parametrize("grain", [0, 11, 16])
def test_the_combo_no_penalty_path_is_the_baseline_bit_for_bit(anchor, grain):
    data = _combo_data(anchor)
    base = _combo_score(data, None, 0.5, grain)
    zero = _combo_score(data, PenaltySpec(_wall(), 0.0), 0.5, grain)
    assert np.array_equal(base, zero)
    assert not base[:, PENALTY_OVERLAP].any()


@pytest.mark.parametrize("grain", [0, 11, 16])
def test_the_combo_search_follows_the_penalty(anchor, grain):
    """The mode-3 objective includes the shape channel, so the merged field
    steers it: at mixing 0.5 a heavy penalty lowers the penalty at the reported
    poses relative to the unpenalized search's poses."""
    mu = 16.0
    data = _combo_data(anchor)
    spec = PenaltySpec(_wall(), mu)
    free = _combo_score(data, None, 0.5, grain)
    walled = _combo_score(data, spec, 0.5, grain)
    qry, lib = _xyz(anchor)
    lattices = [spec.lattice(data["query_coords"][q], int(data["query_n_atoms"][q]),
                             SPACING) for q in range(2)]
    at_free = [mu * ref.penalty_sum(lattices[divmod(r, N_LIBRARY)[0]],
                                    lib[divmod(r, N_LIBRARY)[1]],
                                    row[9:13].astype(np.float64),
                                    row[13:16].astype(np.float64))
               for r, row in enumerate(free)]
    assert np.mean(at_free) > 50.0
    assert walled[:, PENALTY_OVERLAP].mean() < 0.9 * np.mean(at_free)


# ------------------------------------------------- the public worker route

def _engine_screen(tmp_path, *, color, penalty, mixing=0.5, k=6):
    from roshambo3.backend.spec import ColorPlacement
    from roshambo3.engine import (CPUWorkerOptions, Engine, HostTopK,
                                  ScreenConfig)
    from tests.codec_fixtures import make_codec_fixture
    from tests.test_cpu_worker_owned_scan import _query_set, _source

    fx = make_codec_fixture(tmp_path / "corpus",
                            color_layout="merged" if color else "none")
    if color:
        source, queries = _source(fx.corpus), _query_set(fx, (0,))
    else:
        from roshambo3.engine import R3gSource, from_arrays
        from roshambo3.numerics import WIRE_QUANT_STEP
        queries = from_arrays(
            [fx.shape_xyz_i16[0, :, :int(fx.n_real[0])].T.astype(np.float32)
             * np.float32(WIRE_QUANT_STEP)], ["shape-query"])
        source = R3gSource(fx.corpus, color=False, tile=False, workers=1,
                           prefetch_depth=0)
    config = ScreenConfig(
        color=color, mixing=mixing if color else 0.0,
        color_placement=ColorPlacement.IN_GRADIENT,
        cpu_worker=CPUWorkerOptions("recompute", workers=1), penalty=penalty)
    _, result = Engine(backend=cpu, pinned=False).run(
        source, queries, config, HostTopK(k, rank_col=0))
    return queries, result[0][0]


def _query_wall(queries):
    """A slab beside the query: its centroid + 2..5 A on x."""
    xyz = queries.coords[0, :int(queries.n_real[0]), :3].astype(np.float64)
    centre = xyz.mean(axis=0)
    return GaussianWall(_slab() + centre, weights=1.0, beta=0.4, pad_a=10.0,
                        taper_a=4.0)


@pytest.mark.parametrize("color", [False, True])
def test_the_public_worker_route_reports_the_penalty(tmp_path, color):
    queries, free = _engine_screen(tmp_path / "free", color=color, penalty=None)
    spec = PenaltySpec(_query_wall(queries), 16.0)
    _, walled = _engine_screen(tmp_path / "walled", color=color, penalty=spec)
    assert free.shape[1] == walled.shape[1] == N_SCORE_COLUMNS
    assert not free[:, PENALTY_OVERLAP].any()
    assert (walled[:, PENALTY_OVERLAP] > 0).any()
    assert np.isfinite(walled).all()
    # cols 1 and 3 are the penalized quantities: V' = V - mu*E >= V - penalty
    denom = walled[:, 5] + walled[:, 6] - walled[:, 3]
    assert (denom > 0).all()
    assert walled[:, 1] == pytest.approx(walled[:, 3] / denom, rel=1e-5)
    if not color:
        assert np.array_equal(walled[:, 0], walled[:, 1])


@pytest.mark.parametrize("color", [False, True])
def test_the_public_worker_route_is_the_baseline_at_mu_zero(tmp_path, color):
    queries, free = _engine_screen(tmp_path / "free", color=color, penalty=None)
    spec = PenaltySpec(_query_wall(queries), 0.0)
    _, zero = _engine_screen(tmp_path / "zero", color=color, penalty=spec)
    assert np.array_equal(free, zero)


def test_a_color_rescore_keeps_the_penalty_column(anchor):
    """Mode 2: the shape search carries the penalty, then color is rescored at
    the winning pose. The rescore rewrites only the color columns and column 0;
    the penalty column and the penalized shape columns must come through."""
    mu = 16.0
    spec = PenaltySpec(_wall(), mu)
    data = _combo_data(anchor)
    n = N_LIBRARY
    handle = _fields(anchor, spec)
    shaped = _score(anchor, handle)
    rows, _ = cpu.extension().rescore_scalar_color(
        data["query_coords"], data["query_types"], data["query_n_atoms"],
        data["library_coords"], data["library_counts"],
        data["pair_query_row"], data["pair_library_row"],
        data["interaction_r"], data["interaction_p"], shaped.copy(), .5,
        False, False, False, 0)
    assert (shaped[:, PENALTY_OVERLAP] > 0).any()
    assert np.array_equal(rows[:, PENALTY_OVERLAP], shaped[:, PENALTY_OVERLAP])
    assert np.array_equal(rows[:, 1], shaped[:, 1])
    assert np.array_equal(rows[:, 3], shaped[:, 3])
    assert np.array_equal(rows[:, 9:], shaped[:, 9:])
    assert rows[:, 0] == pytest.approx(0.5 * shaped[:, 1] + 0.5 * rows[:, 2],
                                       rel=1e-5, abs=1e-6)
