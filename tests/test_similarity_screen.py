"""Tversky through the layers above the kernels. CPU only, so it runs everywhere.

Every Tversky test written when the feature first landed drove
``cpu.score_pairs`` directly. That left the engine, the sinks, ``api.screen``,
the exported table and the CLI untested, and a review found three defects in
exactly those layers: two engine routes silently reported Tanimoto, and the
provenance meant to prevent confusing the two was dead code. These tests drive
the layers a user actually goes through.

What each one would have caught is named in its docstring, because a regression
test that cannot say what it guards is not worth keeping.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from roshambo3 import similarity as S
from roshambo3.api import screen
from roshambo3.backend import cpu
from roshambo3.backend.spec import ColorPlacement
from roshambo3.engine import (CPUWorkerOptions, DenseScores, Engine, HostTopK,
                              R3gSource, ScreenConfig, TopK, from_arrays)
from roshambo3.numerics import WIRE_QUANT_STEP, rank_order
from roshambo3.scores import (OVERLAP_VOLUME, SELF_OVERLAP_LIBRARY,
                              SELF_OVERLAP_QUERY, TANIMOTO_SHAPE)
from tests.codec_fixtures import make_codec_fixture


@pytest.fixture
def shape_inputs(tmp_path):
    """A shape-only corpus and a query taken from it, as the native shape test
    in test_cpu_worker_public_optin builds them."""
    cpu.extension()  # a missing native backend must not become a green skip
    fx = make_codec_fixture(tmp_path / "shape", color_layout="none")
    queries = from_arrays(
        [fx.shape_xyz_i16[i, :, :int(fx.n_real[i])].T.astype(np.float32)
         * np.float32(WIRE_QUANT_STEP) for i in (0, 4)],
        ["q0", "q4"])
    return fx, queries


def _source(fx):
    return R3gSource(fx.corpus, color=False, tile=False, workers=1,
                     prefetch_depth=0, conformers_per_launch=3)


#: The two CPU routes a screen can take. The worker-owned route is the default
#: for `screen(backend="cpu")` and was one of the two that dropped the
#: similarity, so a test that covers only the ordinary route is not coverage.
ROUTES = [
    pytest.param(None, id="ordinary"),
    pytest.param(CPUWorkerOptions(workers=1), id="worker-owned"),
]


class TestTheConfigRefusesEarly:
    """At construction, not after the corpus is open and the queries built."""

    @pytest.mark.parametrize("kwargs", [
        dict(similarity="tversky"),                       # weight required
        dict(similarity="tversky", tversky_weight=1.5),   # outside [0, 1]
        dict(similarity="tversky", tversky_weight=-0.1),
        dict(similarity="tanimoto", tversky_weight=0.5),  # weight would be ignored
        dict(similarity="dice"),                          # not a name we score
        dict(tversky_weight=0.5),                         # same, via the default
    ])
    def test_a_bad_similarity_cannot_be_constructed(self, kwargs):
        with pytest.raises(S.SimilarityError):
            ScreenConfig(**kwargs)

    def test_a_valid_one_can(self):
        assert ScreenConfig(similarity="tversky",
                            tversky_weight=0.3).tversky_weight == 0.3
        assert ScreenConfig().similarity == "tanimoto"

    def test_replace_revalidates(self):
        """`replace()` re-runs __init__, so a weight cannot be set on a config
        that is not a Tversky -- the tests in this branch build configs that way."""
        with pytest.raises(S.SimilarityError):
            replace(ScreenConfig(), tversky_weight=0.5)


class TestTheScreenSaysWhatItScored:
    """`api.screen` -> hits -> `to_table`.

    Guards the defect where `QueryHits` was built without the similarity, so a
    Tversky screen exported a `similarity` column reading "tanimoto" -- worse
    than no column, because it asserts the wrong thing.
    """

    @pytest.mark.parametrize("worker", ROUTES)
    def test_hits_and_table_carry_the_similarity(self, shape_inputs, worker):
        fx, queries = shape_inputs
        cfg = ScreenConfig(similarity="tversky", tversky_weight=0.25,
                           cpu_worker=worker)
        result = screen(queries, fx.corpus, k=3, backend="cpu", workers=1,
                        config=cfg)
        assert all(h.similarity == "tversky" and h.tversky_weight == 0.25
                   for h in result)
        table = result.to_table()
        assert set(table["similarity"]) == {"tversky"}
        assert set(table["tversky_weight"]) == {0.25}

    def test_the_default_says_tanimoto_and_has_no_weight_column(self,
                                                                shape_inputs):
        fx, queries = shape_inputs
        result = screen(queries, fx.corpus, k=3, backend="cpu", workers=1)
        assert all(h.similarity == "tanimoto" and h.tversky_weight is None
                   for h in result)
        table = result.to_table()
        assert set(table["similarity"]) == {"tanimoto"}
        assert "tversky_weight" not in table

    @pytest.mark.parametrize("worker", ROUTES)
    def test_the_reported_ratio_is_the_tversky_of_the_volume_columns(
            self, shape_inputs, worker):
        """The score a user reads is recomputable from what the row carries.

        Also catches a route that labels the hits Tversky but scored Tanimoto:
        the label and the number would then disagree.
        """
        fx, queries = shape_inputs
        x = 1.0
        cfg = ScreenConfig(similarity="tversky", tversky_weight=x,
                           cpu_worker=worker)
        result = screen(queries, fx.corpus, k=5, backend="cpu", workers=1,
                        config=cfg)
        c = S.coefficients("tversky", x)
        for hit in result:
            for row in hit.scores:
                want = S.evaluate(float(row[OVERLAP_VOLUME]),
                                  float(row[SELF_OVERLAP_QUERY]),
                                  float(row[SELF_OVERLAP_LIBRARY]), c)
                tol = 8 * float(np.spacing(np.float32(max(want, 1e-30))))
                assert abs(float(row[TANIMOTO_SHAPE]) - want) <= tol


class TestTheSinkCarriesItAndMergeEnforcesIt:
    """Guards the defect where no sink ever set `.similarity`, so
    `TopK.merge_sinks` read the default on every sink and could not refuse
    anything -- the guard existed and was unreachable."""

    def _run(self, shape_inputs, **cfg):
        fx, queries = shape_inputs
        sink = HostTopK(3)
        Engine(backend="cpu").run(_source(fx), queries,
                                  ScreenConfig(**cfg), sink)
        return sink

    def test_engine_stamps_the_sink(self, shape_inputs):
        sink = self._run(shape_inputs, similarity="tversky",
                         tversky_weight=0.75)
        assert sink.similarity == "tversky" and sink.tversky_weight == 0.75

    def test_merging_across_similarities_is_refused(self, shape_inputs):
        a = self._run(shape_inputs)
        b = self._run(shape_inputs, similarity="tversky", tversky_weight=0.5)
        with pytest.raises(ValueError, match="different similarities"):
            TopK.merge_sinks([a, b], k=3)

    def test_merging_across_weights_is_refused(self, shape_inputs):
        a = self._run(shape_inputs, similarity="tversky", tversky_weight=0.25)
        b = self._run(shape_inputs, similarity="tversky", tversky_weight=0.75)
        with pytest.raises(ValueError, match="different similarities"):
            TopK.merge_sinks([a, b], k=3)

    def test_merging_like_with_like_still_works(self, shape_inputs):
        a = self._run(shape_inputs, similarity="tversky", tversky_weight=0.5)
        b = self._run(shape_inputs, similarity="tversky", tversky_weight=0.5)
        merged = TopK.merge_sinks([a, b], k=3)
        assert len(merged) == len(a.finalize())


class TestTheTopKIsRankedOnTheSimilarity:
    """The ranked quantity really is the Tversky.

    The top-K a screen returns must equal a re-rank of the unreduced dense
    scores by the SAME column. What this does and does not show: on the CPU the
    reducer ranks the column it is handed, so these tests catch a Tanimoto
    being relabelled afterwards or the worker route dropping the setting. They
    cannot catch a reducer that ranks something internal and unreported on a
    backend where selection happens on the device; that is what the CUDA
    device-vs-dense test in test_similarity_cuda.py is for.
    """

    @staticmethod
    def _dense(fx, queries, **cfg):
        _, dense = Engine(backend="cpu").run(
            _source(fx), queries, ScreenConfig(**cfg), DenseScores())
        return dense

    @pytest.mark.parametrize("x", [0.0, 0.2, 1.0])
    def test_topk_equals_a_rerank_of_the_dense_scores(self, shape_inputs, x):
        """Ordinary route: the reducer's output IS the re-rank, exactly."""
        fx, queries = shape_inputs
        k = 4
        dense = self._dense(fx, queries, similarity="tversky",
                            tversky_weight=x)
        cfg = ScreenConfig(similarity="tversky", tversky_weight=x)
        _, hits = Engine(backend="cpu").run(_source(fx), queries, cfg,
                                            HostTopK(k))
        for qi, (rows, gids) in enumerate(hits):
            order = rank_order(dense.scores[qi, :, 0], dense.gids)[:k]
            np.testing.assert_array_equal(gids, dense.gids[order])
            np.testing.assert_array_equal(rows, dense.scores[qi, order])

    @pytest.mark.parametrize("x", [0.0, 0.2, 1.0])
    def test_the_worker_route_ranks_on_the_reported_column(self, shape_inputs,
                                                           x):
        """Worker-owned route: judged against ITSELF, and against the other
        route only to the spread the two are declared to have.

        The two CPU routes are different numerical paths (winner-only final
        scoring, prepared self-overlaps), so their scores differ by ~1e-5 and a
        fixture with self-matching conformers -- scores of exactly 1.0 against
        0.999999 -- swaps near-ties between them. Comparing gids across routes
        fails for the Tanimoto default too, which is how this was established
        not to be a Tversky defect. What can be asserted is that the route
        ranks on the column it reports (so a reducer ranking some internal
        Tanimoto would come out unsorted by column 0), that truncating to k
        agrees with the full ranking, and that its values agree with the
        ordinary route's within that spread.
        """
        fx, queries = shape_inputs
        n = fx.shape_xyz_i16.shape[0]
        cfg = ScreenConfig(similarity="tversky", tversky_weight=x,
                           cpu_worker=CPUWorkerOptions(workers=1))
        engine = Engine(backend="cpu")
        _, full = engine.run(_source(fx), queries, cfg, HostTopK(n))
        _, top = engine.run(_source(fx), queries, cfg, HostTopK(4))
        dense = self._dense(fx, queries, similarity="tversky",
                            tversky_weight=x)
        for qi in range(len(full)):
            rows, gids = full[qi]
            np.testing.assert_array_equal(
                rank_order(rows[:, 0], gids), np.arange(len(gids)),
                err_msg="rows are not ranked on column 0")
            np.testing.assert_array_equal(top[qi][1], gids[:4])
            # The two routes converge to slightly different optima on any pair
            # that is not an exact self-match: interface.cpp records up to
            # 2.2e-3 in Tanimoto between CPU search arms. That is the spread
            # to allow, and it is still two orders of magnitude tighter than
            # what separates a Tversky from a Tanimoto here (0.75 against
            # 0.857, or about 2.0 against about 0.8 at X=1), which is all this
            # comparison exists to tell apart.
            ref = np.sort(dense.scores[qi, :, 0])[::-1][:4]
            np.testing.assert_allclose(rows[:4, 0], ref, rtol=2.5e-3)

    @pytest.mark.parametrize("x", [0.0, 0.2, 1.0])
    def test_the_tversky_top_k_is_not_the_tanimoto_top_k(self, shape_inputs, x):
        """Precondition for the tests above meaning anything, PER weight.

        'Top-K equals the Tversky re-rank' would also hold for a reducer that
        ranked Tanimoto, if the two top-k lists coincided on this fixture. So
        for each X tested, at least one query must return a different top-4
        (as an ordered list) under that X than under the Tanimoto. If this
        fails the fixture cannot discriminate at that X.
        """
        fx, queries = shape_inputs
        k = 4
        base = self._dense(fx, queries)
        d = self._dense(fx, queries, similarity="tversky", tversky_weight=x)
        differs = [not np.array_equal(
            rank_order(d.scores[q, :, 0], d.gids)[:k],
            rank_order(base.scores[q, :, 0], base.gids)[:k])
            for q in range(base.scores.shape[0])]
        assert any(differs), (
            f"at X={x} every query's top-{k} is the same under the Tversky as "
            "under the Tanimoto; the fixture cannot tell them apart here")


class TestTheCommandLine:
    """`--similarity` / `--tversky-weight` reach the config, and bad
    combinations fail at the command line rather than mid-scan."""

    @staticmethod
    def _config_for(argv, monkeypatch):
        import roshambo3
        from roshambo3 import cli

        class _Captured(Exception):
            pass

        seen = {}

        def fake_screen(*args, **kwargs):
            seen["config"] = kwargs["config"]
            raise _Captured

        monkeypatch.setattr(roshambo3, "screen", fake_screen)
        args = cli.build_parser().parse_args(
            ["screen", "queries.sdf", "corpus", "--backend", "cpu", *argv])
        with pytest.raises(_Captured):
            cli._cmd_screen(args)
        return seen["config"]

    def test_defaults_to_the_tanimoto(self, monkeypatch):
        cfg = self._config_for([], monkeypatch)
        assert cfg.similarity == "tanimoto" and cfg.tversky_weight is None

    def test_a_tversky_reaches_the_config(self, monkeypatch):
        cfg = self._config_for(["--similarity", "tversky",
                                "--tversky-weight", "0.3"], monkeypatch)
        assert cfg.similarity == "tversky" and cfg.tversky_weight == 0.3

    @pytest.mark.parametrize("argv", [
        ["--similarity", "tversky"],                   # weight missing
        ["--tversky-weight", "0.3"],                   # similarity missing
        ["--similarity", "tversky", "--tversky-weight", "2"],
    ])
    def test_bad_combinations_are_refused(self, monkeypatch, argv):
        with pytest.raises(S.SimilarityError):
            self._config_for(argv, monkeypatch)
