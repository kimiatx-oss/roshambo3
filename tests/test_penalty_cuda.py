"""The penalty field on CUDA: contract, search effect, caching, agreement, refusals.

The merge is built on the device (``field_fill_kernel`` with the penalty lattice
subtracted in fp32 before the half rounding), the search samples the merged
texture, and the exact overlap reported at the winning pose subtracts
``mu * E`` with ``E`` from the penalty lattice alone, sampled in software. Every
check here is against the float64 reference (``reference.penalty``) or against
the CPU implementation of the same contract (``doc/PENALTY_FIELD.md``).
"""
import numpy as np
import pytest

from roshambo3.backend import cpu, cuda
from roshambo3.backend.spec import PoseSearch, UpdateRule
from roshambo3.layout import tile32
from roshambo3.optimizer import lr_t_for_steps
from roshambo3.penalty import GaussianWall, PenaltySpec
from roshambo3.reference import penalty as ref
from roshambo3.reference.color import apply_pose_elementwise
from roshambo3.reference.overlap import pair_overlap
from roshambo3.scores import N_SCORE_COLUMNS, PENALTY_OVERLAP
from tests.gpu_device import device_present
from tests.cpu_retained_field import FAST_SHAPE

pytestmark = [
    pytest.mark.skipif(not cuda.available(), reason="no CUDA extension"),
    pytest.mark.skipif(not device_present(), reason="no CUDA device"),
]

SPACING = 0.5
N_QUERY, N_LIBRARY = 2, 64
OPT = dict(steps=25, lr_t=0.4, lr_q=0.1, start_mode=1)


@pytest.fixture(scope="module")
def anchor():
    from pathlib import Path
    z = np.load(Path(__file__).resolve().parent / "data/anchor_fixture.npz",
                allow_pickle=False)
    return dict(
        qc=np.ascontiguousarray(z["query_coords"][:N_QUERY]),
        qn=np.ascontiguousarray(z["query_n_atoms"][:N_QUERY]),
        lib=np.ascontiguousarray(z["library_coords"][:N_LIBRARY]),
        lcnt=np.ascontiguousarray(z["library_counts"][:N_LIBRARY]))


def _wall():
    xs = np.arange(2.0, 5.0 + 1e-9, 2.0)
    ys = np.arange(-6.0, 6.0 + 1e-9, 2.0)
    xyz = np.array([(x, y, z) for x in xs for y in ys for z in ys])
    return GaussianWall(xyz, weights=1.0, beta=0.4, pad_a=10.0, taper_a=4.0)


def _score(anchor, spec, *, device_id=0, **kw):
    """Every library row against every query on the FIELD search."""
    n_pairs = N_QUERY * N_LIBRARY
    out = np.full((n_pairs, N_SCORE_COLUMNS), np.nan, np.float32)
    args = dict(
        query_coords=anchor["qc"],
        query_types=np.zeros(anchor["qc"].shape[:2], np.int32),
        query_n_atoms=anchor["qn"], library_coords=tile32(anchor["lib"]),
        library_counts=anchor["lcnt"],
        pair_query_row=np.repeat(np.arange(N_QUERY, dtype=np.int32), N_LIBRARY),
        pair_library_row=np.tile(np.arange(N_LIBRARY, dtype=np.int32), N_QUERY),
        interaction_r=np.ones((1, 1), np.float32),
        interaction_p=np.zeros((1, 1), np.float32),
        pose_search=PoseSearch.FIELD, update_rule=UpdateRule.ADAGRAD_EXP,
        field_spacing_a=SPACING, device_id=device_id, out=out, penalty=spec,
        **OPT)
    args.update(kw)
    cuda.score_pairs(**args)
    return out


def _xyz(anchor):
    lib = [anchor["lib"][i, :int(anchor["lcnt"][i, 0]), :3].astype(np.float64)
           for i in range(N_LIBRARY)]
    qry = [anchor["qc"][q, :int(anchor["qn"][q]), :3].astype(np.float64)
           for q in range(N_QUERY)]
    return qry, lib


def _devices():
    # Runs at import, in the parametrize decorator, before the module's skipif
    # marks apply: a build without the CUDA extension must collect, not raise.
    if not cuda.available():
        return []
    n = cuda.extension().device_count()
    return list(range(min(n, 2)))


@pytest.mark.parametrize("device_id", _devices())
def test_cuda_rows_satisfy_the_contract(anchor, device_id):
    mu = 16.0
    spec = PenaltySpec(_wall(), mu)
    rows = _score(anchor, spec, device_id=device_id)
    assert np.isfinite(rows).all()
    qry, lib = _xyz(anchor)
    lattices = [spec.lattice(anchor["qc"][q], int(anchor["qn"][q]), SPACING)
                for q in range(N_QUERY)]
    assert (rows[:, PENALTY_OVERLAP] > 0).any()
    for r, row in enumerate(rows):
        q, i = divmod(r, N_LIBRARY)
        pose_q, pose_t = row[9:13].astype(np.float64), row[13:16].astype(np.float64)
        want_e = mu * ref.penalty_sum(lattices[q], lib[i], pose_q, pose_t)
        assert row[PENALTY_OVERLAP] == pytest.approx(want_e, rel=5e-4, abs=5e-3)
        exact = pair_overlap(qry[q], apply_pose_elementwise(lib[i], pose_q, pose_t))
        assert row[3] + row[PENALTY_OVERLAP] == pytest.approx(exact, rel=5e-4)
        denom = row[5] + row[6] - row[3]
        assert denom > 0
        assert row[1] == pytest.approx(row[3] / denom, rel=1e-5)
        assert row[0] == row[1]


def test_mu_zero_launches_the_baseline_kernels_bit_for_bit(anchor):
    base = _score(anchor, None)
    zero = _score(anchor, PenaltySpec(_wall(), 0.0))
    assert np.array_equal(base, zero)
    assert not base[:, PENALTY_OVERLAP].any()


def test_the_search_follows_the_penalty(anchor):
    mu = 16.0
    spec = PenaltySpec(_wall(), mu)
    free = _score(anchor, None)
    walled = _score(anchor, spec)
    qry, lib = _xyz(anchor)
    lattices = [spec.lattice(anchor["qc"][q], int(anchor["qn"][q]), SPACING)
                for q in range(N_QUERY)]
    pen_at_free, score_at_free = [], []
    for r, row in enumerate(free):
        q, i = divmod(r, N_LIBRARY)
        cols = ref.penalized_columns(qry[q], lib[i], lattices[q], mu,
                                     row[9:13].astype(np.float64),
                                     row[13:16].astype(np.float64))
        pen_at_free.append(cols["penalty_overlap"])
        score_at_free.append(cols["tanimoto_shape"])
    score_at_free = np.asarray(score_at_free)
    assert np.mean(pen_at_free) > 50.0
    assert walled[:, PENALTY_OVERLAP].mean() < 0.85 * np.mean(pen_at_free)
    assert walled[:, 1].mean() > score_at_free.mean() + 0.01
    assert (walled[:, 1] > score_at_free).mean() >= 0.9


def test_the_field_cache_keys_on_the_penalty(anchor):
    a = _score(anchor, PenaltySpec(_wall(), 8.0))
    b = _score(anchor, PenaltySpec(_wall(), 16.0))
    a_again = _score(anchor, PenaltySpec(_wall(), 8.0))
    none = _score(anchor, None)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, a_again)
    assert not np.array_equal(a, none)
    assert not none[:, PENALTY_OVERLAP].any()


def test_cuda_agrees_with_cpu_on_the_same_penalized_problem(anchor):
    """Ranked agreement, not bits: the search samples a half-precision merged
    texture on CUDA and an fp32 lattice on the CPU, so poses differ slightly;
    what must agree is the reported shape channel's behavior."""
    mu = 16.0
    spec = PenaltySpec(_wall(), mu)
    gpu = _score(anchor, spec)
    handle = cpu.prepare_combo_shape_evaluators(
        anchor["qc"], anchor["qn"], shape_backend="pipelined_field",
        shape_grain="library_atom", shape_width=8,
        field_spacing_angstrom=SPACING, field_padding_angstrom=8.,
        penalty=spec)
    pairs_q = np.repeat(np.arange(N_QUERY, dtype=np.int32), N_LIBRARY)
    pairs_l = np.tile(np.arange(N_LIBRARY, dtype=np.int32), N_QUERY)
    host = cpu.score_pairs(
        query_coords=anchor["qc"], query_n_atoms=anchor["qn"],
        library_coords=anchor["lib"], library_counts=anchor["lcnt"],
        pair_query_row=pairs_q, pair_library_row=pairs_l, color=False,
        mixing=0., steps=25, start_mode=1, lr_q=.1, lr_t=lr_t_for_steps(25),
        threads=1, prepared_query_fields=handle, **FAST_SHAPE)
    assert abs(gpu[:, 1].mean() - host[:, 1].mean()) < 0.03
    assert np.corrcoef(gpu[:, 1], host[:, 1])[0, 1] > 0.97
    assert abs(gpu[:, PENALTY_OVERLAP].mean()
               - host[:, PENALTY_OVERLAP].mean()) < 0.2 * host[:, PENALTY_OVERLAP].mean()


def test_negative_penalized_scores_survive_the_device_topk(anchor):
    """A heavy penalty drives some Tanimotos below zero. The device top-K keys on
    the float's bits and starts its threshold at -inf; negative scores must be
    ranked in the right order, not dropped or sorted as large positives."""
    from roshambo3.numerics import rank_order

    spec = PenaltySpec(_wall(), 400.0)
    dense = _score(anchor, spec)
    assert (dense[:, 1] < 0).sum() > 4, "the wall must be heavy enough to go negative"
    k = 12
    tk = cuda.extension().DeviceTopK(N_QUERY, k, 1, N_SCORE_COLUMNS, True, 0)
    _score(anchor, spec, topk=tk, out=None, gid_base=0)
    for q, (scores, gids) in enumerate(tk.result(0)):
        mine = dense[q * N_LIBRARY:(q + 1) * N_LIBRARY]
        order = rank_order(mine[:, 1], np.arange(N_LIBRARY, dtype=np.int64))[:k]
        np.testing.assert_array_equal(gids, order)
        assert np.array_equal(scores[:, 1].view(np.uint32),
                              mine[order, 1].view(np.uint32))
        assert (np.diff(scores[:, 1]) <= 0).all()


def _far_wall():
    # The same slab 60 A away: it exists and no pose reaches it.
    wall = _wall()
    return GaussianWall(wall.xyz + np.array([60.0, 0.0, 0.0]), weights=1.0,
                        beta=0.4, pad_a=10.0, taper_a=4.0)


@pytest.mark.parametrize("order", ["wall_first", "wall_second"])
def test_per_query_fields_reach_their_own_rows_on_cuda(anchor, order):
    """One field per query: the wall that touches a query shows up in that
    query's rows and in no other's. A scorer that used one query's lattice for
    every query fails whichever order the fields come in."""
    fields = [_wall(), _far_wall()]
    if order == "wall_second":
        fields.reverse()
    out = _score(anchor, PenaltySpec(fields, 4.0))
    per_query = [out[:N_LIBRARY, PENALTY_OVERLAP], out[N_LIBRARY:, PENALTY_OVERLAP]]
    walled, free = (0, 1) if order == "wall_first" else (1, 0)
    assert per_query[walled].max() > 1.0
    assert np.array_equal(per_query[free], np.zeros(N_LIBRARY, np.float32))


def test_a_weight_past_the_half_precision_range_is_refused(anchor):
    with pytest.raises(ValueError, match="half-precision"):
        _score(anchor, PenaltySpec(_wall(), 1.0e9))


# ------------------------------------------------------------------- refusals

def test_the_analytic_search_refuses_a_penalty(anchor):
    with pytest.raises(ValueError, match="FIELD"):
        _score(anchor, PenaltySpec(_wall(), 1.0), pose_search=PoseSearch.ANALYTIC)


def test_a_non_default_update_rule_refuses_a_penalty_before_allocating(anchor):
    """The native dispatch only instantiates ADAGRAD_EXP with a penalty; the
    refusal is made on the host, before any device buffer exists."""
    with pytest.raises(ValueError, match="ADAGRAD_EXP"):
        _score(anchor, PenaltySpec(_wall(), 1.0),
               update_rule=UpdateRule.ADAGRAD_QADD)


def test_a_non_default_dispatch_cell_refuses_a_penalty_by_name(anchor):
    with pytest.raises(ValueError, match="default dispatch cell"):
        _score(anchor, PenaltySpec(_wall(), 1.0), lanes_per_group=8)


def test_penalty_and_start_metadata_cannot_be_combined(anchor):
    n_pairs = N_QUERY * N_LIBRARY
    with pytest.raises(ValueError, match="cannot be combined"):
        _score(anchor, PenaltySpec(_wall(), 1.0),
               winning_starts=np.zeros(n_pairs, np.int32))


def test_a_lattice_at_the_wrong_spacing_is_refused(anchor):
    class WrongSpacing:
        identity = "wrong-spacing"

        def render(self, box_lo, box_hi, spacing_a):
            return _wall().render(box_lo, box_hi, spacing_a * 2.0)

    with pytest.raises(ValueError, match="spacing"):
        _score(anchor, PenaltySpec(WrongSpacing(), 1.0))


# --------------------------------------------------------------- the engine

def _engine_run(tmp_path, config, k=6):
    from roshambo3.engine import Engine, R3gSource, TopK, from_arrays
    from roshambo3.numerics import WIRE_QUANT_STEP
    from tests.codec_fixtures import make_codec_fixture

    fx = make_codec_fixture(tmp_path / "corpus", color_layout="none")
    queries = from_arrays(
        [fx.shape_xyz_i16[0, :, :int(fx.n_real[0])].T.astype(np.float32)
         * np.float32(WIRE_QUANT_STEP)], ["shape-query"])
    source = R3gSource(fx.corpus, color=False)
    _, result = Engine(device_id=0).run(source, queries, config,
                                        TopK(k, rank_col=1))
    return queries, result[0][0]


def test_the_engine_carries_a_penalty_on_cuda(tmp_path):
    from roshambo3.engine import ScreenConfig

    queries, free = _engine_run(tmp_path / "free", ScreenConfig())
    xyz = queries.coords[0, :int(queries.n_real[0]), :3].astype(np.float64)
    wall = GaussianWall(_slab_points() + xyz.mean(axis=0), weights=1.0,
                        beta=0.4, pad_a=10.0, taper_a=4.0)
    spec = PenaltySpec(wall, 16.0)
    _, walled = _engine_run(tmp_path / "walled", ScreenConfig(penalty=spec))
    _, zero = _engine_run(tmp_path / "zero", ScreenConfig(
        penalty=PenaltySpec(wall, 0.0)))
    assert not free[:, PENALTY_OVERLAP].any()
    assert (walled[:, PENALTY_OVERLAP] > 0).any()
    assert np.array_equal(free, zero)
    denom = walled[:, 5] + walled[:, 6] - walled[:, 3]
    assert (denom > 0).all()
    assert walled[:, 1] == pytest.approx(walled[:, 3] / denom, rel=1e-5)
    assert np.array_equal(walled[:, 0], walled[:, 1])


def _slab_points():
    xs = np.arange(2.0, 5.0 + 1e-9, 2.0)
    ys = np.arange(-6.0, 6.0 + 1e-9, 2.0)
    return np.array([(x, y, z) for x in xs for y in ys for z in ys])


def test_the_engine_refuses_the_analytic_search_with_a_penalty(tmp_path):
    from roshambo3.engine import ScreenConfig

    config = ScreenConfig(pose_search=PoseSearch.ANALYTIC,
                          penalty=PenaltySpec(_wall(), 1.0))
    with pytest.raises((ValueError, NotImplementedError), match="FIELD|field"):
        _engine_run(tmp_path, config)
