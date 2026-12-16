"""The penalty field under a Tversky: what composes, and what does not mean the same.

A penalty subtracts from the CROSS overlap, ``V'_AB = V_AB - mu*E`` (E is the
receptor wall's overlap with the LIBRARY atoms), and leaves both self-overlaps
alone. The reported ratio is then whichever similarity was asked for, applied to
``V'``:

* Tanimoto  ``V' / (A + B - V')``      -- the penalty enters twice: it shrinks the
  numerator and, being subtracted from ``V``, grows the denominator.
* Tversky   ``V' / (X*A + (1-X)*B)``   -- once. The denominator does not depend
  on the cross overlap at all.

So ``mu`` is not portable between similarities, and under a Tversky it is
normalized by the query's size at ``X = 1`` and by the library molecule's at
``X = 0`` (see doc/PENALTY_FIELD.md). None of that is a bug; what WOULD be one,
and what these tests exist to catch, is a code path that subtracts the penalty
and then divides as a Tanimoto regardless of what was asked -- a screen scored
and labelled Tversky and ranked as a Tanimoto, with nothing failing. The two
features were written independently and each looks complete alone.

In shape-only (and mode 2, whose pose is the shape-only pose) the search is
unaffected by the similarity, as without a penalty: the penalty is merged into
the field the search samples and both similarities are increasing in ``V'`` at
fixed ``A, B``, so the pose, the start and every volume are bit-identical across
similarities and only the ratio columns differ. In mode 3 (color in the
gradient) that is NOT so: the similarity is part of the objective, poses move,
and with them every column; there the checks are that each ratio column is the
requested similarity of its own volume columns.
"""
import numpy as np
import pytest

from roshambo3 import similarity as S
from roshambo3.backend import cpu, cuda
from roshambo3.optimizer import lr_t_for_steps
from roshambo3.engine import ScreenConfig
from roshambo3.penalty import GaussianWall, PenaltySpec
from roshambo3.reference import penalty as ref
from roshambo3.scores import N_SCORE_COLUMNS, PENALTY_OVERLAP
from tests.cpu_retained_field import FAST_SHAPE
from tests.gpu_device import device_present
from tests.test_penalty_cuda import (N_LIBRARY, N_QUERY, SPACING, _score,  # noqa: F401
                                     _wall, _xyz, anchor)

MU = 16.0
WEIGHTS = (0.0, 0.5, 1.0)


def _cpu_rows(anchor, spec, **kw):
    handle = cpu.prepare_combo_shape_evaluators(
        anchor["qc"], anchor["qn"], shape_backend="pipelined_field",
        shape_grain="library_atom", shape_width=8,
        field_spacing_angstrom=SPACING, field_padding_angstrom=8.,
        penalty=spec)
    return cpu.score_pairs(
        query_coords=anchor["qc"], query_n_atoms=anchor["qn"],
        library_coords=anchor["lib"], library_counts=anchor["lcnt"],
        pair_query_row=np.repeat(np.arange(N_QUERY, dtype=np.int32), N_LIBRARY),
        pair_library_row=np.tile(np.arange(N_LIBRARY, dtype=np.int32), N_QUERY),
        color=False, mixing=0., steps=25, start_mode=1, lr_q=.1,
        lr_t=lr_t_for_steps(25), threads=1, prepared_query_fields=handle,
        **FAST_SHAPE, **kw)


def _tversky(x):
    return dict(similarity="tversky", tversky_weight=x)


def _check_composition(base, rows, x):
    """`rows` (a Tversky run) against `base` (a Tanimoto run), same penalty."""
    c = S.coefficients("tversky", x)
    # search, pose, start, volumes, penalty column: bit-identical
    keep = [k for k in range(N_SCORE_COLUMNS) if k not in (0, 1)]
    np.testing.assert_array_equal(base[:, keep].view(np.uint32),
                                  rows[:, keep].view(np.uint32))
    assert (rows[:, PENALTY_OVERLAP] > 0).any(), "the wall must matter here"
    want = np.array([S.evaluate(float(r[3]), float(r[5]), float(r[6]), c)
                     for r in rows])
    np.testing.assert_allclose(rows[:, 1].astype(np.float64), want, rtol=2e-5,
                               atol=1e-7)
    np.testing.assert_array_equal(rows[:, 0], rows[:, 1])       # shape only
    assert not np.array_equal(rows[:, 1], base[:, 1])


@pytest.mark.parametrize("x", WEIGHTS)
def test_cpu_penalized_tversky_is_the_tversky_of_the_penalized_overlap(anchor, x):
    spec = PenaltySpec(_wall(), MU)
    _check_composition(_cpu_rows(anchor, spec), _cpu_rows(anchor, spec, **_tversky(x)), x)


def test_cpu_penalized_rows_match_the_float64_oracle_under_a_tversky(anchor):
    spec = PenaltySpec(_wall(), MU)
    x = 0.2
    rows = _cpu_rows(anchor, spec, **_tversky(x))
    qry, lib = _xyz(anchor)
    for r in range(0, len(rows), 7):
        q, i = divmod(r, N_LIBRARY)
        lattice = spec.lattice(anchor["qc"][q], int(anchor["qn"][q]), SPACING)
        got = ref.penalized_columns(
            qry[q], lib[i], lattice, MU, rows[r, 9:13].astype(np.float64),
            rows[r, 13:16].astype(np.float64), similarity="tversky",
            tversky_weight=x)
        assert rows[r, 1] == pytest.approx(got["tanimoto_shape"], rel=2e-3, abs=2e-4)
        assert rows[r, PENALTY_OVERLAP] == pytest.approx(got["penalty_overlap"],
                                                         rel=5e-3, abs=5e-3)


def test_the_documented_sensitivity_to_the_penalty_holds_row_by_row(anchor):
    """What the penalty COSTS a row, from that row's own columns.

    With ``V'`` the reported overlap and ``E' = column 20`` the volume the wall
    removed, the same pose scores ``(V' + E')`` un-penalized. Under a Tversky
    the penalty's cost is exactly ``E' / (X*A + (1-X)*B)``; under the Tanimoto
    it is ``E' (A+B) / (den_free * den_pen)`` -- larger by the denominator that
    the subtraction also grew. Checked against both, so a Tversky that quietly
    divided like a Tanimoto (or the reverse) fails.
    """
    spec = PenaltySpec(_wall(), MU)
    for x in (0.0, 0.3, 1.0):
        rows = _cpu_rows(anchor, spec, **_tversky(x))
        c = S.coefficients("tversky", x)
        hit = rows[:, PENALTY_OVERLAP] > 0
        assert hit.any()
        a_, b_ = rows[hit, 5].astype(np.float64), rows[hit, 6].astype(np.float64)
        v_pen = rows[hit, 3].astype(np.float64)
        e = rows[hit, PENALTY_OVERLAP].astype(np.float64)
        free = np.array([S.evaluate(v + ee, aa, bb, c)
                         for v, ee, aa, bb in zip(v_pen, e, a_, b_)])
        cost = free - rows[hit, 1].astype(np.float64)
        np.testing.assert_allclose(cost, e / (x * a_ + (1 - x) * b_), rtol=2e-4)
    rows = _cpu_rows(anchor, spec)
    hit = rows[:, PENALTY_OVERLAP] > 0
    a_, b_ = rows[hit, 5].astype(np.float64), rows[hit, 6].astype(np.float64)
    v_pen = rows[hit, 3].astype(np.float64)
    e = rows[hit, PENALTY_OVERLAP].astype(np.float64)
    free = (v_pen + e) / (a_ + b_ - v_pen - e)
    np.testing.assert_allclose(
        free - rows[hit, 1].astype(np.float64),
        e * (a_ + b_) / ((a_ + b_ - v_pen - e) * (a_ + b_ - v_pen)), rtol=2e-4)


@pytest.mark.parametrize("grain", [0, 16])
@pytest.mark.parametrize("x", [0.0, 1.0])
def test_cpu_mode_3_ratio_columns_are_the_similarity_of_their_own_volumes(
        anchor, grain, x):
    """Mode 3 with a wall and a Tversky. Poses may differ from the Tanimoto
    run (the similarity is in the objective), so nothing is compared across
    runs: every ratio column must be the requested similarity of the volume
    columns of the SAME row, and column 0 the exact mix."""
    from tests.test_cpu_penalty_field import _combo_data
    from roshambo3.reference.color import MODE_COMBO_OPTIMAL
    data = _combo_data(anchor)
    spec = PenaltySpec(_wall(), MU)
    shape = dict(shape_backend="pipelined_field", shape_grain="library_atom",
                 shape_width=8, field_spacing_angstrom=SPACING,
                 field_padding_angstrom=8.)
    evaluators = cpu.prepare_combo_shape_evaluators(
        data["query_coords"], data["query_n_atoms"], penalty=spec, **shape)
    shared = cpu.prepare_combo_shared_pose_queries(
        data["query_coords"], data["query_types"], data["query_n_atoms"],
        data["interaction_r"], data["interaction_p"],
        shape_evaluators=evaluators, **shape)
    rows = cpu.score_pairs(
        **data, color=True, color_mode=MODE_COMBO_OPTIMAL, color_grain=grain,
        steps=25, lr_q=.1, lr_t=lr_t_for_steps(25), start_mode=1, mixing=0.5,
        threads=1, pose_contract="shared_fp32_reduced_v1",
        shape_backend="pipelined_field", shape_grain="library_atom",
        shape_width=8, shape_field_spacing_angstrom=SPACING,
        shape_field_padding_angstrom=8., prepared_shared_pose_queries=shared,
        prepared_shape_evaluators=evaluators, **_tversky(x))
    c = S.coefficients("tversky", x)
    assert np.isfinite(rows).all() and (rows[:, PENALTY_OVERLAP] > 0).any()
    for row in rows:
        shape_t = S.evaluate(float(row[3]), float(row[5]), float(row[6]), c)
        color_t = S.evaluate(float(row[4]), float(row[7]), float(row[8]), c)
        assert row[1] == pytest.approx(shape_t, rel=2e-5, abs=1e-6)
        assert row[2] == pytest.approx(color_t, rel=2e-5, abs=1e-6)
        assert row[0] == pytest.approx(0.5 * row[1] + 0.5 * row[2], rel=1e-5,
                                       abs=1e-6)


# ---------------------------------------------------------------------- CUDA

@pytest.mark.skipif(not cuda.available() or not device_present(),
                    reason="no CUDA extension or device")
class TestOnCuda:
    @pytest.mark.parametrize("x", WEIGHTS)
    def test_penalized_tversky_is_the_tversky_of_the_penalized_overlap(self, anchor, x):
        spec = PenaltySpec(_wall(), MU)
        _check_composition(_score(anchor, spec), _score(anchor, spec, **_tversky(x)), x)

    def test_negative_penalized_tversky_scores_survive_the_device_topk(self, anchor):
        """A Tversky has no pole and no floor at -1: a heavy wall drives it
        below zero, and well below -1 at X=0 or 1. The device top-K must still
        order it."""
        from roshambo3.numerics import rank_order
        spec = PenaltySpec(_wall(), 400.0)
        kw = _tversky(1.0)
        dense = _score(anchor, spec, **kw)
        assert (dense[:, 1] < 0).sum() > 4
        k = 12
        tk = cuda.extension().DeviceTopK(N_QUERY, k, 1, N_SCORE_COLUMNS, True, 0)
        _score(anchor, spec, topk=tk, out=None, gid_base=0, **kw)
        for q, (scores, gids) in enumerate(tk.result(0)):
            mine = dense[q * N_LIBRARY:(q + 1) * N_LIBRARY]
            order = rank_order(mine[:, 1], np.arange(N_LIBRARY, dtype=np.int64))[:k]
            np.testing.assert_array_equal(gids, order)
            assert (np.diff(scores[:, 1]) <= 0).all()

    @pytest.mark.parametrize("placement", ["AT_POSE", "IN_GRADIENT"])
    @pytest.mark.parametrize("x", [0.0, 1.0])
    def test_color_modes_with_a_wall_and_a_tversky(self, anchor, placement, x):
        """Mode 2 (color at the pose) and mode 3 (color in the gradient), with a
        wall and a Tversky, on the device. No test anywhere ran CUDA color with a
        penalty at all before this. Every ratio column must be the requested
        similarity of its own row's volume columns, with column 0 the exact mix;
        in mode 2 the search is the shape-only search, so everything but columns
        0-2 must also be bit-identical to the Tanimoto run under the same wall."""
        from bench.numerics_cuda_winners import gpu_inputs
        from roshambo3.backend.spec import ColorPlacement, PoseSearch, UpdateRule
        from tests.test_cpu_penalty_field import _combo_data
        data = gpu_inputs(_combo_data(anchor))
        spec = PenaltySpec(_wall(), MU)

        def run(**kw):
            return cuda.score_pairs(
                **data, pose_search=PoseSearch.FIELD,
                update_rule=UpdateRule.ADAGRAD_EXP, field_spacing_a=SPACING,
                color=True, mixing=0.5, start_mode=1, steps=25,
                color_placement=getattr(ColorPlacement, placement),
                library_color_offset=-1, penalty=spec, **kw)

        rows = run(**_tversky(x))
        c = S.coefficients("tversky", x)
        assert np.isfinite(rows).all() and (rows[:, PENALTY_OVERLAP] > 0).any()
        for row in rows:
            shape_t = S.evaluate(float(row[3]), float(row[5]), float(row[6]), c)
            color_t = S.evaluate(float(row[4]), float(row[7]), float(row[8]), c)
            assert row[1] == pytest.approx(shape_t, rel=5e-5, abs=1e-6)
            assert row[2] == pytest.approx(color_t, rel=5e-5, abs=1e-6)
            assert row[0] == pytest.approx(0.5 * row[1] + 0.5 * row[2],
                                           rel=5e-5, abs=1e-6)
        if placement == "AT_POSE":
            base = run()
            keep = [k for k in range(N_SCORE_COLUMNS) if k not in (0, 1, 2)]
            np.testing.assert_array_equal(base[:, keep].view(np.uint32),
                                          rows[:, keep].view(np.uint32))

    @pytest.mark.parametrize("x", [0.0, 1.0])
    def test_the_engine_with_a_wall_and_a_tversky_reduces_on_the_device(
            self, tmp_path, x):
        """The whole CUDA engine path with both features: dense scores, the
        device top-K and the molecule-level reducer. The device top-K must equal
        a re-rank of the dense scores on column 0, the molecule list must be
        ordered on it, and every returned row must carry the wall (column 20)
        and be the Tversky of its own volume columns."""
        from roshambo3.engine import (DenseScores, Engine, MoleculeTopK,
                                      R3gSource, TopK, from_arrays)
        from roshambo3.numerics import WIRE_QUANT_STEP, rank_order
        from tests.codec_fixtures import make_codec_fixture
        from tests.test_penalty_cuda import _slab_points

        fx = make_codec_fixture(tmp_path / "corpus", color_layout="none")
        queries = from_arrays(
            [fx.shape_xyz_i16[0, :, :int(fx.n_real[0])].T.astype(np.float32)
             * np.float32(WIRE_QUANT_STEP)], ["q"])
        xyz = queries.coords[0, :int(queries.n_real[0]), :3].astype(np.float64)
        wall = GaussianWall(_slab_points() + xyz.mean(axis=0), weights=1.0,
                            beta=0.4, pad_a=10.0, taper_a=4.0)
        cfg = ScreenConfig(penalty=PenaltySpec(wall, 16.0), **_tversky(x))
        engine = Engine(device_id=0)
        src = lambda: R3gSource(fx.corpus, color=False)  # noqa: E731
        _, dense = engine.run(src(), queries, cfg, DenseScores())
        k = 6
        _, hits = engine.run(src(), queries, cfg, TopK(k))
        _, mols = engine.run(src(), queries, cfg, MoleculeTopK(k))
        order = rank_order(dense.scores[0, :, 0], dense.gids)[:k]
        np.testing.assert_array_equal(hits[0][1], dense.gids[order])
        np.testing.assert_array_equal(hits[0][0], dense.scores[0, order])
        c = S.coefficients("tversky", x)
        rows, gids = mols[0]
        assert len(set(gids.tolist())) == len(gids)
        assert (np.diff(rows[:, 0]) <= 0).all()
        assert (rows[:, PENALTY_OVERLAP] > 0).any()
        for row in rows:
            assert row[1] == pytest.approx(
                S.evaluate(float(row[3]), float(row[5]), float(row[6]), c),
                rel=5e-5, abs=1e-6)
