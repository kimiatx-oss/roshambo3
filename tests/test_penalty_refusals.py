"""Where a penalty is refused, by name: the backends that do not carry one.

Silent acceptance is the failure here: a screen that ignored the penalty would
report scores with no steric term in them. CUDA, Metal and the CPU worker route carry a
penalty; the ordinary CPU route and the analytic searches do not, and say so.
"""
import pytest

from roshambo3.engine import Engine, ScreenConfig
from roshambo3.penalty import GaussianWall, PenaltySpec

import numpy as np


def _spec(mu=1.0):
    xyz = np.array([(x, y, z) for x in (2.0, 4.0) for y in (-2.0, 0.0, 2.0)
                    for z in (-2.0, 0.0, 2.0)])
    return PenaltySpec(GaussianWall(xyz, weights=1.0, beta=0.4), mu)


def test_metal_still_refuses_what_a_penalty_cannot_ride_on():
    from roshambo3.backend import metal
    from roshambo3.backend.spec import PoseSearch

    # Metal carries a penalty on its field search only; the analytic search has
    # no lattice to merge it into.
    config = ScreenConfig(pose_search=PoseSearch.ANALYTIC, penalty=_spec())
    with pytest.raises(NotImplementedError, match="FIELD"):
        metal.screen_args(config, 32, 32, 32)


def test_a_metal_context_without_penalty_kernels_refuses_a_penalty(monkeypatch):
    from roshambo3.backend import metal

    # Past the opt-in refusal, so the context check below is the one reached.
    monkeypatch.setenv("ROSHAMBO3_ALLOW_UNVERIFIED_METAL_PENALTY", "1")

    class NoPenaltyKernels:
        penalty_kernels = False
        closed = False
        device_id = 0

    with pytest.raises(ValueError, match="penalty_kernels"):
        metal.score_pairs(
            query_coords=np.zeros((1, 4, 4), np.float32),
            query_types=np.zeros((1, 4), np.int32),
            query_n_atoms=np.array([2], np.int32),
            library_coords=np.zeros((32, 4, 4), np.float32),
            library_counts=np.full((1, 1), 2, np.uint8),
            pair_query_row=None, pair_library_row=None,
            interaction_r=np.ones((1, 1), np.float32),
            interaction_p=np.zeros((1, 1), np.float32),
            context=NoPenaltyKernels(), penalty=_spec())


def test_the_ordinary_cpu_route_refuses_a_penalty():
    with pytest.raises(NotImplementedError, match="CPU worker route"):
        Engine(backend="cpu").run(object(), None, ScreenConfig(penalty=_spec()))


def test_a_non_spec_penalty_is_a_type_error():
    with pytest.raises(TypeError, match="PenaltySpec"):
        Engine(backend="cpu").run(object(), None, ScreenConfig(penalty=3))
