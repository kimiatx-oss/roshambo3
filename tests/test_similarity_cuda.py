"""Tversky on CUDA, in the suite.

Until this file existed every CUDA check of the similarity lived in scratch
scripts outside the repository, so a later change to the kernels would have been
protected by nothing. The checks here are those, promoted, plus the one the plan
called the headline and nobody wrote: that the DEVICE top-K is ranked on the
Tversky rather than on a Tanimoto that was relabelled afterwards.

What this deliberately does not contain is a bit-identity check of the
Tanimoto default against the parent commit. That needs a build of the parent, so
it is a release procedure (see the commit that introduced the color paths), not
a test: a test cannot compare against a binary it does not have.
"""
from contextlib import closing

import numpy as np
import pytest

from roshambo3.scores import N_SCORE_COLUMNS
from roshambo3 import similarity as S
from roshambo3.backend.spec import ColorPlacement, PoseSearch
from roshambo3.engine import (DenseScores, Engine, R3gSource, ScreenConfig,
                              TopK)
from roshambo3.numerics import rank_order
from tests.test_format3_gpu_source import written  # noqa: F401  (fixture)
from tests.test_format3_gpu_source_cuda import query_and_identity

TAN_COMBO, TAN_SHAPE, TAN_COLOR = 0, 1, 2
OV_S, OV_C, SQ_S, SL_S, SQ_C, SL_C = 3, 4, 5, 6, 7, 8
WEIGHTS = (0.0, 0.5, 1.0)


@pytest.fixture(scope="module")
def live_cuda():
    from roshambo3.backend import cuda
    if not cuda.available():
        pytest.skip("CUDA extension unavailable")
    from bench.numerics_backends import verified_build
    verified_build("cuda")  # the loaded extension must be this checkout's source
    if cuda.extension().device_count() == 0:
        pytest.skip("CUDA device unavailable")
    return cuda


def _panel(rows, seed=4242, color=False):
    """Pairs of molecule-shaped point sets; with color on both sides if asked."""
    rng = np.random.default_rng(seed)
    nat, nf = 8, (3 if color else 0)
    q = np.zeros((rows, nat + nf, 4), np.float32)
    b = np.zeros_like(q)
    q[:, :nat, :3] = rng.normal(0, 1.3, (rows, nat, 3))
    b[:, :nat, :3] = rng.normal(0, 1.1, (rows, nat, 3))
    if color:
        q[:, nat:, :3] = rng.normal(0, 1.3, (rows, nf, 3))
        b[:, nat:, :3] = rng.normal(0, 1.1, (rows, nf, 3))
    q[:, :, 3] = b[:, :, 3] = 1
    out = dict(query_coords=q, library_coords=b,
               query_n_atoms=np.full(rows, nat, np.int32),
               library_counts=(np.tile([nat, 2, 1], (rows, 1)) if color
                               else np.full((rows, 1), nat)).astype(np.uint8),
               pair_query_row=np.arange(rows, dtype=np.int32),
               pair_library_row=np.arange(rows, dtype=np.int32))
    if color:
        out["query_types"] = np.tile(
            np.array([0] * nat + [1, 1, 2], np.int32), (rows, 1))
        r = np.zeros((3, 3), np.float32)
        p = np.zeros((3, 3), np.float32)
        r[1:, 1:] = [[0.8, 1.3], [1.3, 0.7]]
        p[1:, 1:] = [[1.0, 0.6], [0.6, 0.9]]
        out["interaction_r"], out["interaction_p"] = r, p
    return out


def _inputs(raw, canonical=False):
    from bench.numerics_cuda_winners import gpu_inputs
    data = gpu_inputs(raw)
    if canonical:
        # The FIELD path implements the same-type color structure only, and
        # "canonical" is exact float32 diag r = diag p = 1 with off-diagonal
        # p = 0 -- not merely a diagonal matrix.
        r = np.zeros((3, 3), np.float32)
        p = np.zeros((3, 3), np.float32)
        r[1, 1] = r[2, 2] = p[1, 1] = p[2, 2] = 1.0
        data = dict(data, interaction_r=r, interaction_p=p)
    return data


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint8)


def _ulp_tol(want, n_ulp):
    return n_ulp * np.spacing(np.maximum(np.abs(want), 1e-30).astype(np.float32))


@pytest.mark.parametrize("search", [PoseSearch.ANALYTIC, PoseSearch.FIELD],
                         ids=["analytic", "field"])
class TestShapeOnly:
    """Columns 2-19 are untouched by the similarity; 0 and 1 are the Tversky."""

    @pytest.mark.parametrize("x", WEIGHTS)
    def test_only_the_ratio_columns_change(self, live_cuda, search, x):
        data = _inputs(_panel(4096))
        base = live_cuda.score_pairs(**data, pose_search=search, start_mode=1)
        got = live_cuda.score_pairs(**data, pose_search=search, start_mode=1,
                                    similarity="tversky", tversky_weight=x)
        moved = [c for c in range(2, N_SCORE_COLUMNS)
                 if not np.array_equal(_bits(base[:, c]), _bits(got[:, c]))]
        assert moved == [], f"X={x} moved columns {moved}"

    @pytest.mark.parametrize("x", WEIGHTS)
    def test_the_ratio_is_the_tversky_of_the_volume_columns(self, live_cuda,
                                                            search, x):
        data = _inputs(_panel(4096))
        got = live_cuda.score_pairs(**data, pose_search=search, start_mode=1,
                                    similarity="tversky", tversky_weight=x)
        c = S.coefficients("tversky", x)
        want = np.array([S.evaluate(float(r[OV_S]), float(r[SQ_S]),
                                    float(r[SL_S]), c) for r in got])
        for col in (TAN_SHAPE, TAN_COMBO):
            err = np.abs(got[:, col].astype(np.float64) - want)
            assert np.all(err <= _ulp_tol(want, 16))


@pytest.mark.parametrize("search,canonical", [
    (PoseSearch.ANALYTIC, False), (PoseSearch.FIELD, True)],
    ids=["analytic", "field"])
@pytest.mark.parametrize("placement", [ColorPlacement.AT_POSE,
                                       ColorPlacement.IN_GRADIENT],
                         ids=["rescore", "combo"])
@pytest.mark.parametrize("x", WEIGHTS)
def test_color_and_combination_report_the_similarity_in_every_column(
        live_cuda, search, canonical, placement, x):
    """All three ratio columns, in both color modes and both pose searches.

    The failure this pins is silent: a column left on the Tanimoto while its
    neighbors are Tversky, which reads as plausible numbers and raises nothing.
    The analytic path runs with a general interaction matrix and the field path
    with a canonical one, so both color structures are exercised.
    """
    data = _inputs(_panel(2048, color=True), canonical=canonical)
    got = live_cuda.score_pairs(
        **data, pose_search=search, color=True, mixing=0.5,
        color_placement=placement, start_mode=1, steps=25,
        library_color_offset=-1, similarity="tversky", tversky_weight=x)
    c = S.coefficients("tversky", x)
    ts = np.array([S.evaluate(float(r[OV_S]), float(r[SQ_S]), float(r[SL_S]), c)
                   for r in got])
    tc = np.array([S.evaluate(float(r[OV_C]), float(r[SQ_C]), float(r[SL_C]), c)
                   for r in got])
    for col, want, name in ((TAN_SHAPE, ts, "shape"), (TAN_COLOR, tc, "color"),
                            (TAN_COMBO, 0.5 * ts + 0.5 * tc, "combo")):
        err = np.abs(got[:, col].astype(np.float64) - want)
        assert np.all(err <= _ulp_tol(want, 64)), (
            f"{name} column does not follow the similarity "
            f"(max {err.max():.3e})")


class TestAnEmptyColorPlaneOnOneSide:
    """The guard on the device, which has its own copy of it."""

    @pytest.mark.parametrize("empty", ["query", "library"])
    @pytest.mark.parametrize("x", WEIGHTS)
    @pytest.mark.parametrize("placement", [ColorPlacement.AT_POSE,
                                           ColorPlacement.IN_GRADIENT],
                             ids=["rescore", "combo"])
    def test_it_is_a_finite_zero_never_nan(self, live_cuda, empty, x, placement):
        from tests.test_similarity import _one_sided_panel
        raw = _one_sided_panel(empty)
        featureless = np.ones(len(raw["pair_query_row"]), bool)  # rows to check
        if empty == "library":
            # This backend refuses color=True against a library with NO
            # features anywhere (it would otherwise report an exact zero for
            # every pair and call it success), so the realistic case is a mixed
            # library: every other conformer keeps its features, and it is the
            # featureless ones whose guard is under test.
            nat, nf = 8, 3
            rng = np.random.default_rng(5)
            keep = np.arange(len(featureless)) % 2 == 1
            raw["library_counts"][keep] = [nat, 2, 1]
            raw["library_coords"][keep, nat:, :3] = rng.normal(
                0, 1.1, (int(keep.sum()), nf, 3))
            raw["library_coords"][keep, nat:, 3] = 1
            featureless = ~keep
        data = _inputs(raw)
        got = live_cuda.score_pairs(
            **data, pose_search=PoseSearch.ANALYTIC, color=True, mixing=0.5,
            color_placement=placement, start_mode=1, steps=25,
            library_color_offset=-1, similarity="tversky", tversky_weight=x)
        assert np.isfinite(got).all()
        assert np.all(got[featureless, TAN_COLOR] == 0.0)


class TestTheLegacyGradientCannotBeCombinedWithASimilarity:
    """`legacy_combo_gradient` pins both channel weights to 1, ROSHAMBO2's
    weighting, which has no meaning under a Tversky. It is not reachable through
    `score_pairs`, so the guard is exercised by injecting the flag at the
    extension boundary -- an untested guard is the same disease as the missing
    one it stands in for."""

    @staticmethod
    def _with_legacy(cuda, monkeypatch):
        real = cuda.extension()

        class _Proxy:
            def __getattr__(self, name):
                return getattr(real, name)

            @staticmethod
            def optimize_pairs(*args, **kwargs):
                return real.optimize_pairs(*args, legacy_combo_gradient=True,
                                           **kwargs)

        monkeypatch.setattr(cuda, "extension", lambda: _Proxy())

    def test_refused_with_a_tversky(self, live_cuda, monkeypatch):
        self._with_legacy(live_cuda, monkeypatch)
        data = _inputs(_panel(64, color=True))
        with pytest.raises(Exception, match="legacy_combo_gradient"):
            live_cuda.score_pairs(
                **data, pose_search=PoseSearch.ANALYTIC, color=True,
                mixing=0.5, color_placement=ColorPlacement.IN_GRADIENT,
                library_color_offset=-1, similarity="tversky",
                tversky_weight=0.5)

    def test_still_allowed_with_the_tanimoto(self, live_cuda, monkeypatch):
        self._with_legacy(live_cuda, monkeypatch)
        data = _inputs(_panel(64, color=True))
        got = live_cuda.score_pairs(
            **data, pose_search=PoseSearch.ANALYTIC, color=True, mixing=0.5,
            color_placement=ColorPlacement.IN_GRADIENT,
            library_color_offset=-1)
        assert np.isfinite(got).all()


class TestTheDeviceTopKIsRankedOnTheSimilarity:
    """Through `Engine.run`, with the device-resident reducer.

    The plan's headline test for this feature, never written until now. A CUDA
    screen reduces on the device before any score reaches the host, so a host-
    side relabelling would return a list cut on the Tanimoto and called Tversky.
    The only way to show otherwise is to compare the reducer's output with a
    re-rank of the unreduced scores by the same column.
    """

    @pytest.mark.parametrize("x", [0.0, 1.0])
    def test_topk_equals_a_rerank_of_the_dense_scores(self, live_cuda, written,
                                                      x):
        corpus, color, gen = written
        qs, _, _ = query_and_identity(corpus, color, gen)
        cfg = ScreenConfig(color=color, mixing=0.5 if color else 0.0,
                           similarity="tversky", tversky_weight=x)
        k = 5
        with closing(Engine(backend="cuda")) as engine:
            source = lambda: R3gSource(corpus, color=color,  # noqa: E731
                                       color_generator=gen,
                                       conformers_per_launch=65536,
                                       prefetch_depth=0)
            _, dense = engine.run(source(), qs, cfg, DenseScores())
            _, hits = engine.run(source(), qs, cfg, TopK(k=k))
            _, tan = engine.run(
                source(), qs,
                ScreenConfig(color=color, mixing=0.5 if color else 0.0),
                DenseScores())
        for qi, (rows, gids) in enumerate(hits):
            order = rank_order(dense.scores[qi, :, 0], dense.gids)[:k]
            np.testing.assert_array_equal(gids, dense.gids[order])
            np.testing.assert_array_equal(rows, dense.scores[qi, order])
        # Precondition, or the equality above could hold for a reducer that
        # ranked a Tanimoto: the Tversky ordering must actually differ from the
        # Tanimoto one on at least one query, else the fixture cannot tell them
        # apart and this test proves less than it appears to.
        differs = any(
            not np.array_equal(
                rank_order(dense.scores[q, :, 0], dense.gids),
                rank_order(tan.scores[q, :, 0], tan.gids))
            for q in range(dense.scores.shape[0]))
        assert differs, "fixture cannot distinguish a Tversky ranking"


    @pytest.mark.parametrize("x", [0.0, 1.0])
    def test_the_molecule_level_reducer_ranks_on_the_similarity(
            self, live_cuda, written, x):
        """`MoleculeTopK` keeps each molecule's best conformer and ranks the
        molecules. Under a Tversky 'best' and the ranking must both be on the
        Tversky column: compare with the same reduction done on the host from
        the unreduced scores. Nothing else exercised the molecule level with a
        similarity at all."""
        from roshambo3.engine import MoleculeTopK
        corpus, color, gen = written
        qs, _, _ = query_and_identity(corpus, color, gen)
        cfg = ScreenConfig(color=color, mixing=0.5 if color else 0.0,
                           similarity="tversky", tversky_weight=x)
        k = 4
        with closing(Engine(backend="cuda")) as engine:
            source = lambda: R3gSource(corpus, color=color,  # noqa: E731
                                       color_generator=gen,
                                       conformers_per_launch=65536,
                                       prefetch_depth=0)
            _, dense = engine.run(source(), qs, cfg, DenseScores())
            _, hits = engine.run(source(), qs, cfg, MoleculeTopK(k=k))
        counts = np.array([int(g["n_conf"]) for g in corpus.group_table])
        edges = np.cumsum([1, 3, 7, 40, 2, 17, 5, 33, 1])   # the fixture's molecules
        mol_of = np.searchsorted(edges, dense.gids, side="right")
        assert counts.sum() == edges[-1]
        for qi, (rows, gids) in enumerate(hits):
            col = dense.scores[qi, :, 0]
            best = []
            for m in np.unique(mol_of):
                idx = np.flatnonzero(mol_of == m)
                top = idx[rank_order(col[idx], dense.gids[idx])[0]]
                best.append(top)
            best = np.array(best)
            order = best[rank_order(col[best], dense.gids[best])[:k]]
            np.testing.assert_array_equal(gids, dense.gids[order])
            np.testing.assert_array_equal(rows, dense.scores[qi, order])

    def test_the_sink_is_stamped_and_the_hits_are_labelled(self, live_cuda,
                                                           written):
        corpus, color, gen = written
        qs, _, _ = query_and_identity(corpus, color, gen)
        cfg = ScreenConfig(color=color, mixing=0.5 if color else 0.0,
                           similarity="tversky", tversky_weight=0.5)
        sink = TopK(k=5)
        with closing(Engine(backend="cuda")) as engine:
            engine.run(R3gSource(corpus, color=color, color_generator=gen,
                                 prefetch_depth=0), qs, cfg, sink)
        assert sink.similarity == "tversky" and sink.tversky_weight == 0.5


def test_cpu_and_cuda_do_not_disagree_more_under_a_tversky(live_cuda):
    """The similarity must not introduce a NEW disagreement between backends.

    Scores are not bitwise portable across backends (NUMERICS_POLICY section 8),
    so the only honest cross-backend claim is relative: whatever spread the two
    show on the Tanimoto, the Tversky should show no more than that spread
    carried through a denominator that can be smaller. This is a bound on that,
    not an accuracy claim, and it is generous on purpose.
    """
    from roshambo3.backend import cpu
    raw = _panel(2048)
    gpu = _inputs(raw)

    def gap(**kw):
        c = cpu.score_pairs(**raw, steps=25, start_mode=1, **kw)
        g = live_cuda.score_pairs(**gpu, pose_search=PoseSearch.ANALYTIC,
                                  steps=25, start_mode=1, **kw)
        return float(np.abs(c[:, TAN_SHAPE].astype(np.float64)
                            - g[:, TAN_SHAPE].astype(np.float64)).max())

    base = gap()
    for x in WEIGHTS:
        bound = S.upper_bound("tversky", x)
        scale = min(max(1.0, bound if np.isfinite(bound) else 10.0), 10.0)
        assert gap(similarity="tversky", tversky_weight=x) <= (
            base * scale * 4 + 1e-6), f"X={x}"


@pytest.mark.parametrize("arm", ["symmetric", "adversarial"])
@pytest.mark.parametrize("search", [PoseSearch.FIELD, PoseSearch.ANALYTIC],
                         ids=["field", "analytic"])
@pytest.mark.parametrize("name,kw", [
    ("tanimoto", {}),
    ("tversky", dict(similarity="tversky", tversky_weight=1.0))])
def test_mode_3_places_a_fragment_where_shape_cannot(live_cuda, arm, search,
                                                     name, kw):
    """A behavioral exercise of CUDA's derived channel weight -- not a proof.

    The CPU's descent direction was compared with the float64 oracle's central
    difference. CUDA's weight is a different object -- the RESIDUAL dT/dC times
    the channel's self-overlap sum, because its gradients arrive pre-divided --
    so under a Tversky it is `sum/den` where the Tanimoto's is a square, and
    that form was derived rather than transcribed. A wrong RELATIVE weight
    between the two channels would not crash anything; it would steer mode 3 to
    the wrong placement. Recovery of a known pharmacophore alignment is what
    that error would damage, and it is judged by applying the reported pose to
    the library, independently of any score column. See fragment_cases.

    Limit: this catches a grossly wrong weight, not a modestly wrong one; the
    toy's pose is recoverable over a range of relative weights, and nothing here
    measures that range. No direct check of the GPU weight exists.
    """
    from tests.fragment_cases import (CONVENTION_REL_TOL, build, feature_errors,
                                      recovered_fraction)
    arrays, qf, lib, qr = build(arm)
    rows = live_cuda.score_pairs(
        **_inputs(arrays), pose_search=search, color=True, mixing=0.5,
        color_placement=ColorPlacement.IN_GRADIENT, steps=25, start_mode=1,
        library_color_offset=-1, **kw)
    dist, conv = feature_errors(rows, qf, lib, qr)
    assert conv.max() < CONVENTION_REL_TOL, "pose convention not validated"
    assert recovered_fraction(dist) >= 0.95


@pytest.mark.parametrize("search,canonical", [
    (PoseSearch.ANALYTIC, False), (PoseSearch.FIELD, True)],
    ids=["analytic", "field"])
@pytest.mark.parametrize("x", WEIGHTS)
def test_mode_2_columns_3_to_19_do_not_depend_on_the_similarity(
        live_cuda, search, canonical, x):
    """The mode 2 claim in doc/COLOR_CONTRACT.md section 11, on the device:
    the pose, the start and every volume (including the color ones) are the
    same whichever similarity is reported."""
    data = _inputs(_panel(2048, color=True), canonical=canonical)
    kw = dict(pose_search=search, color=True, mixing=0.5,
              color_placement=ColorPlacement.AT_POSE, start_mode=1, steps=25,
              library_color_offset=-1)
    base = live_cuda.score_pairs(**data, **kw)
    got = live_cuda.score_pairs(**data, **kw, similarity="tversky",
                                tversky_weight=x)
    moved = [c for c in range(3, N_SCORE_COLUMNS)
             if not np.array_equal(_bits(base[:, c]), _bits(got[:, c]))]
    assert moved == [], f"X={x} moved columns {moved}"
