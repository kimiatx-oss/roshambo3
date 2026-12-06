"""The penalty field's engine wiring: which entry points check the query set,
and how a Metal context swap treats sinks and the opt-in.

The checks that need a corpus use the codec fixture; the Metal ordering is
exercised with a fake backend module because Metal itself cannot run here."""
import types

import numpy as np
import pytest

from roshambo3.backend import cpu
from roshambo3.engine import Engine, ScreenConfig, from_arrays
from roshambo3.penalty import GaussianWall, PenaltySpec


def _two_queries(order=(0, 1)):
    rng = np.random.default_rng(4)
    coords = [rng.normal(size=(7, 3)).astype(np.float32),
              rng.normal(size=(9, 3)).astype(np.float32)]
    frames = [(np.eye(3), np.zeros(3)),
              (np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
               np.array([1.0, 2.0, 3.0]))]
    picked = list(order)
    return from_arrays([coords[i] for i in picked], [f"q{i}" for i in picked],
                       frames=[frames[i] for i in picked])


def _per_query_spec(queries):
    return PenaltySpec.per_query(
        lambda rot, t: GaussianWall(np.zeros((1, 3)), frame=(rot, t)), queries, 1.0)


def test_the_engine_refuses_a_per_query_spec_built_for_other_queries():
    built_for = _two_queries((0, 1))
    spec = _per_query_spec(built_for)
    config = ScreenConfig(penalty=spec)
    reordered = _two_queries((1, 0))            # same count, other order
    # the check runs before the source is touched, so no corpus is needed
    with pytest.raises(ValueError, match="different QuerySet"):
        Engine(backend=cpu, pinned=False).run(None, reordered, config)


def test_the_worker_owned_cpu_entry_point_checks_the_query_set_too(tmp_path):
    from roshambo3.engine import R3gSource
    from roshambo3.numerics import WIRE_QUANT_STEP
    from tests.codec_fixtures import make_codec_fixture

    fx = make_codec_fixture(tmp_path / "corpus", color_layout="none")
    rows = [fx.shape_xyz_i16[i, :, :int(fx.n_real[i])].T.astype(np.float32)
            * np.float32(WIRE_QUANT_STEP) for i in (0, 1)]
    frames = _two_queries().frames
    built_for = from_arrays(rows, ["a", "b"],
                            frames=[(f[:3, :3], f[:3, 3]) for f in frames])
    reordered = from_arrays(rows[::-1], ["b", "a"],
                            frames=[(f[:3, :3], f[:3, 3]) for f in frames[::-1]])
    spec = _per_query_spec(built_for)
    source = R3gSource(fx.corpus, color=False, tile=False, workers=1,
                       prefetch_depth=0)
    with pytest.raises(ValueError, match="different QuerySet"):
        Engine(backend=cpu, pinned=False).run_worker_owned_cpu(
            source, reordered, ScreenConfig(penalty=spec), workers=1, k=3,
            shape_backend="pipelined_field", shape_grain="library_atom",
            shape_width=8)


# ------------------------------------------------- the Metal context handling

class _Context:
    def __init__(self, penalty_kernels=False):
        self.penalty_kernels = penalty_kernels
        self.closed = False

    def close(self):
        self.closed = True


class _Sink:
    def __init__(self, context):
        self.context = context
        self.states = [None]


def _fake_metal(opted_in):
    made = []
    fake = types.ModuleType("roshambo3.backend.metal")
    fake.score_pairs, fake.available, fake.extension = (
        cpu.score_pairs, cpu.available, cpu.extension)

    def create_context(device_id, **options):
        made.append(dict(options))
        return _Context(bool(options.get("penalty_kernels")))

    def make_topk(*, k, level, rank_col, context):
        return _Sink(context)

    def screen_args(config, width, shape_width, color_offset, **unused):
        return {}

    def require_penalty_opt_in():
        if not opted_in:
            raise NotImplementedError("opt-in needed")

    fake.create_context, fake.make_topk = create_context, make_topk
    fake.screen_args, fake.require_penalty_opt_in = screen_args, require_penalty_opt_in
    return fake, made


def test_a_context_swap_moves_unused_sinks_and_leaves_used_ones_failing_loudly():
    fake, made = _fake_metal(opted_in=True)
    engine = Engine(backend=fake, pinned=False)
    fresh, used = engine.make_topk(5), engine.make_topk(5)
    used.states = [object()]               # has already ranked rows
    old = fresh.context
    assert not old.penalty_kernels
    context = engine._context(penalty_kernels=True)
    assert old.closed and context.penalty_kernels
    assert fresh.context is context        # moved with the engine
    assert used.context is old and old.closed   # not silently mixed
    assert made[-1].get("penalty_kernels") is True


def test_the_opt_in_refusal_comes_before_anything_is_compiled():
    fake, made = _fake_metal(opted_in=False)
    engine = Engine(backend=fake, pinned=False)
    spec = PenaltySpec(GaussianWall(np.zeros((1, 3))), 1.0)
    with pytest.raises(NotImplementedError, match="opt-in"):
        engine.run(None, None, ScreenConfig(penalty=spec))
    # no penalty-capable context was built (the shader would have been compiled)
    assert not any(options.get("penalty_kernels") for options in made)
    assert not engine._backend_context.closed
