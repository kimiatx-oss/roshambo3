"""A result must say whether, and under which wall, it was scored.

The same hazard as the similarity, and the same reason for the same guards:
under a penalty, columns 0, 1 and 3 are different quantities (``V' = V - mu*E``)
and the rows do not say that a wall was there. Two lists scored under different
walls, or one with a wall and one without, merge into a list ordered by neither
and nothing fails.

Also here: the weight cap, the one-wall-many-queries refusal, the explicit
"this sink was never filled" error, and the regression for the CPU 'no start
taken' marker that a heavily penalized score could be mistaken for.
"""
import numpy as np
import pytest

from roshambo3 import penalty as penalty_module
from roshambo3 import similarity as S
from roshambo3.backend import cpu
from roshambo3.engine import (Engine, HostTopK, ScreenConfig, TopK,
                              from_arrays)
from roshambo3.penalty import GaussianWall, PenaltySpec
from roshambo3.results import QueryHits
from roshambo3.scores import PENALTY_OVERLAP
from tests.test_penalty_cuda import anchor, _wall  # noqa: F401  (fixture, wall)
from tests.test_penalty_similarity import _cpu_rows, _tversky


def _wall_at_origin():
    return GaussianWall(np.zeros((1, 3)), weights=1.0)


class TestTheSinkCarriesThePenalty:
    @staticmethod
    def _worker_run(tmp_path, spec):
        from tests.test_cpu_penalty_field import _engine_screen  # noqa: F401
        from roshambo3.engine import CPUWorkerOptions, R3gSource
        from roshambo3.numerics import WIRE_QUANT_STEP
        from tests.codec_fixtures import make_codec_fixture
        fx = make_codec_fixture(tmp_path / "corpus", color_layout="none")
        queries = from_arrays(
            [fx.shape_xyz_i16[0, :, :int(fx.n_real[0])].T.astype(np.float32)
             * np.float32(WIRE_QUANT_STEP)], ["q"])
        source = R3gSource(fx.corpus, color=False, tile=False, workers=1,
                           prefetch_depth=0)
        config = ScreenConfig(cpu_worker=CPUWorkerOptions("recompute", workers=1),
                              penalty=spec)
        sink = HostTopK(3)
        Engine(backend=cpu, pinned=False).run(source, queries, config, sink)
        return sink, queries

    def test_a_penalized_run_stamps_its_identity(self, tmp_path):
        from tests.test_cpu_penalty_field import _query_wall
        free_sink, queries = self._worker_run(tmp_path / "a", None)
        assert free_sink.penalty is None
        spec = PenaltySpec(_query_wall(queries), 16.0)
        sink, _ = self._worker_run(tmp_path / "b", spec)
        assert sink.penalty == spec.identity and "mu=16.0" in sink.penalty

    def test_mu_zero_is_the_baseline_and_stamps_as_none(self, tmp_path):
        spec = PenaltySpec(_wall_at_origin(), 0.0)
        sink, _ = self._worker_run(tmp_path, spec)
        assert sink.penalty is None

    def test_a_sink_that_cannot_be_stamped_is_refused_under_a_penalty(self):
        class Slotted:
            __slots__ = ("k", "rank_col")

            def __init__(self):
                self.k, self.rank_col = 3, 0
        spec = PenaltySpec(_wall_at_origin(), 4.0)
        q = from_arrays([np.zeros((5, 3), np.float32)], ["q"])
        with pytest.raises(TypeError, match="cannot record how it was scored"):
            Engine(backend=cpu, pinned=False).run(
                None, q, ScreenConfig(penalty=spec), Slotted())


class TestMergeRefusesMixedPenalties:
    @staticmethod
    def _filled(penalty=None):
        # Filled through the ordinary route (which cannot carry a penalty), then
        # stamped as an engine would have: the guard reads the stamp.
        from tests.test_similarity_screen import _source
        from tests.codec_fixtures import make_codec_fixture
        import tempfile, pathlib
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="r3-prov-"))
        fx = make_codec_fixture(tmp / "corpus", color_layout="none")
        queries = from_arrays(
            [fx.shape_xyz_i16[0, :, :int(fx.n_real[0])].T.astype(np.float32)
             * 0.0 + 1.0], ["q"])
        sink = HostTopK(3)
        Engine(backend="cpu").run(_source(fx), queries, ScreenConfig(), sink)
        sink.penalty = penalty
        return sink

    def test_with_and_without_a_wall_is_refused(self):
        a, b = self._filled(), self._filled("wall:mu=16.0")
        with pytest.raises(ValueError, match="different penalty fields"):
            TopK.merge_sinks([a, b], k=3)

    def test_different_weights_are_refused(self):
        a, b = self._filled("wall:mu=4.0"), self._filled("wall:mu=16.0")
        with pytest.raises(ValueError, match="different penalty fields"):
            TopK.merge_sinks([a, b], k=3)

    def test_like_with_like_still_merges(self):
        a, b = self._filled("wall:mu=4.0"), self._filled("wall:mu=4.0")
        assert len(TopK.merge_sinks([a, b], k=3)) == len(a.finalize())

    def test_a_sink_that_was_only_a_request_says_so(self):
        filled = self._filled()
        request = HostTopK(3)                               # never prepared
        with pytest.raises(ValueError, match="only a REQUEST"):
            TopK.merge_sinks([filled, request], k=3)


def test_the_hits_and_the_table_say_which_wall():
    hit = lambda pen: QueryHits(  # noqa: E731
        query_name="q", query_index=0, gids=np.array([1, 2]),
        scores=np.zeros((2, 21), np.float32), rank_col=0, level="conformer",
        mol_id=np.array([1, 2]), conf_idx=np.array([0, 0]), penalty=pen)
    from roshambo3.results import ScreenResult
    plain = ScreenResult(hits=[hit(None)], corpus=None, stats=None, _catalog=None)
    assert "penalty" not in plain.to_table()
    walled = ScreenResult(hits=[hit("wall:mu=16.0")], corpus=None, stats=None,
                          _catalog=None)
    assert walled.to_table()["penalty"] == ["wall:mu=16.0"] * 2


class TestOneWallForManyQueries:
    """A single-field spec is a statement about each query's PREPARED frame:
    legitimate for a wall written in prepared coordinates, a silent misplacement
    for a receptor in the input frame. The two cannot be told apart, so the
    suspicious case (queries that record differing frames) is warned about, not
    refused (tests/test_penalty_query_frames.py pins that it is accepted)."""

    @staticmethod
    def _queries(frames):
        rng = np.random.default_rng(1)
        coords = [rng.normal(size=(6, 3)).astype(np.float32) for _ in frames]
        return from_arrays(coords, [f"q{i}" for i in range(len(frames))],
                           frames=frames)

    def test_differing_frames_are_warned_about(self):
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        q = self._queries([(np.eye(3), np.zeros(3)), (rot, np.ones(3))])
        with pytest.warns(UserWarning, match="ONE field"):
            PenaltySpec(_wall_at_origin(), 4.0).check_queries(q)

    def test_one_shared_frame_is_silent(self):
        import warnings
        q = self._queries([(np.eye(3), np.zeros(3))] * 2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            PenaltySpec(_wall_at_origin(), 4.0).check_queries(q)

    def test_queries_that_record_no_frames_cannot_be_judged(self):
        import warnings
        q = from_arrays([np.zeros((5, 3), np.float32)] * 2, ["a", "b"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            PenaltySpec(_wall_at_origin(), 4.0).check_queries(q)


class TestTheWeightIsCapped:
    def test_an_absurd_weight_is_refused_on_every_backend(self):
        coords = np.zeros((1, 2, 3))
        ok = PenaltySpec(_wall_at_origin(), 4.0)
        assert len(ok.native_rows(coords, [1], 0.8)) == 1
        with pytest.raises(ValueError, match="swamps the overlap"):
            PenaltySpec(_wall_at_origin(), 1.0e12).native_rows(coords, [1], 0.8)

    def test_a_large_but_sensible_float_weight_is_still_accepted(self):
        # the CPU's float field has always allowed past the half range
        assert len(PenaltySpec(_wall_at_origin(), 1.0e7).native_rows(
            np.zeros((1, 2, 3)), [1], 0.8)) == 1


@pytest.mark.parametrize("x", [0.0, 1.0])
def test_a_ratio_that_rounds_to_the_old_marker_is_still_recomputed(
        anchor, monkeypatch, x):  # noqa: F811
    """With the cap lifted, a wall heavy enough that a penalized Tanimoto rounds
    to exactly -1.0f used to be taken for 'no start was taken' and passed through
    un-recomputed, so under a Tversky the row reported a Tanimoto. The decision
    is now a flag, not a value; every row must be the requested similarity of
    its own volume columns whatever the wall."""
    monkeypatch.setattr(penalty_module, "FLOAT_FIELD_LIMIT", float("inf"))
    spec = PenaltySpec(_wall(), 1.0e11)
    rows = _cpu_rows(anchor, spec, **_tversky(x))
    c = S.coefficients("tversky", x)
    assert np.isfinite(rows).all()
    want = np.array([S.evaluate(float(r[3]), float(r[5]), float(r[6]), c)
                     for r in rows])
    np.testing.assert_allclose(rows[:, 1].astype(np.float64), want, rtol=2e-5)
    # and the Tanimoto under the same wall really does reach the marker value
    tan = _cpu_rows(anchor, spec)
    assert (tan[:, 1] == -1.0).any(), "the wall must be heavy enough to collide"


@pytest.mark.parametrize("x", [None, 1.0])
def test_the_cpu_worker_route_reduces_at_the_molecule_level_with_a_wall(
        tmp_path, x):
    """`MoleculeTopK` on the worker route, with a wall and with a Tversky: the
    returned rows must carry the wall and be the requested similarity of their
    own volume columns, ordered on column 0."""
    from roshambo3.engine import (CPUWorkerOptions, MoleculeTopK, R3gSource)
    from roshambo3.numerics import WIRE_QUANT_STEP
    from tests.codec_fixtures import make_codec_fixture
    from tests.test_cpu_penalty_field import _query_wall
    fx = make_codec_fixture(tmp_path / "corpus", color_layout="none")
    queries = from_arrays(
        [fx.shape_xyz_i16[0, :, :int(fx.n_real[0])].T.astype(np.float32)
         * np.float32(WIRE_QUANT_STEP)], ["q"])
    source = R3gSource(fx.corpus, color=False, tile=False, workers=1,
                       prefetch_depth=0)
    cfg = ScreenConfig(
        cpu_worker=CPUWorkerOptions("recompute", workers=1),
        penalty=PenaltySpec(_query_wall(queries), 16.0),
        **({} if x is None else _tversky(x)))
    _, res = Engine(backend=cpu, pinned=False).run(source, queries, cfg,
                                                   MoleculeTopK(5))
    rows, gids = res[0]
    assert len(gids) > 0 and len(set(gids.tolist())) == len(gids)
    assert (np.diff(rows[:, 0]) <= 0).all()
    assert (rows[:, PENALTY_OVERLAP] > 0).any()
    c = S.coefficients("tanimoto" if x is None else "tversky", x)
    for row in rows:
        assert row[1] == pytest.approx(
            S.evaluate(float(row[3]), float(row[5]), float(row[6]), c),
            rel=5e-5, abs=1e-6)
