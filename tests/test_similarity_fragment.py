"""Color in the gradient places a fragment where shape alone cannot.

The point of making the Tversky usable with color at all. For a small fragment
the shape landscape is flat -- it fits equally well in several places -- so the
shape objective has nothing to say about which placement is right, and a
ref-weighted similarity (X=1, C/A) makes those placements all score well. Only a
pharmacophore can choose. See `tests/fragment_cases.py` for the construction and
for what it does NOT establish.

Two separate claims are pinned, because they are easy to run together:

* POSE: mode 3 recovers the pharmacophore-correct pose, where shape-only (and
  mode 2, whose pose IS the shape-only pose) are unreliable. This holds for the
  Tanimoto too -- it is a property of putting color in the gradient.
* SCORE: the similarity changes what the recovered pose scores. A fragment half
  the size of its host reads about 0.5 under the Tanimoto and about 1.0 under
  Tversky X=1, which is what lets a screen retrieve it at all.

A known limit is deliberately NOT asserted as a contract, only documented
(USER_GUIDE): recovery falls off when the library must travel more than about
3.5 A to reach the right placement (84% at 3.5 A, roughly half from 4.5 A), and
more steps do not help until about 6.5 A. Pinning those numbers would make a
limitation look like a specification.
"""
import numpy as np
import pytest

from roshambo3.backend import cpu
from roshambo3.reference.color import MODE_COMBO_OPTIMAL, MODE_SHAPE_POSE_COLOR_RESCORE
from tests.fragment_cases import (CONVENTION_REL_TOL, build, feature_errors,
                                  recovered_fraction)

ARMS = ["symmetric", "adversarial"]

#: Shape-only recovery must stay below this for the premise (a flat landscape)
#: to hold. Observed 0.16 and 0.36 on x86; the ceiling leaves room for another
#: libm or FMA contraction to move a fraction of the starts on ARM, while still
#: being far below the 0.95 that mode 3 must reach. A failure here means the toy
#: has stopped being flat, not that a platform differs by a few percent.
SHAPE_ONLY_CEILING = 0.7


def _run(arm, **kw):
    arrays, qf, lib, qr = build(arm)
    rows = cpu.score_pairs(**arrays, steps=25, start_mode=1, **kw)
    dist, conv = feature_errors(rows, qf, lib, qr)
    return rows, dist, conv


TVERSKY = dict(similarity="tversky", tversky_weight=1.0)


@pytest.mark.parametrize("arm", ARMS)
class TestThePoseIsRecovered:
    def test_mode_3_recovers_it(self, arm):
        rows, dist, conv = _run(arm, color=True, color_mode=MODE_COMBO_OPTIMAL,
                                mixing=0.5, **TVERSKY)
        assert conv.max() < CONVENTION_REL_TOL, (
            "the reported pose does not reproduce the reported overlap, so the "
            "distances below mean nothing")
        assert recovered_fraction(dist) >= 0.95

    def test_shape_alone_does_not(self, arm):
        """The premise, checked rather than assumed: with shape alone the
        placement is not reliably right. If this ever starts passing at 95% the
        toy has stopped being a flat landscape and the test above proves less."""
        rows, dist, conv = _run(arm, color=False, mixing=0.0, **TVERSKY)
        assert conv.max() < CONVENTION_REL_TOL
        assert recovered_fraction(dist) <= SHAPE_ONLY_CEILING

    def test_mode_2_cannot_help_because_its_pose_is_the_shape_pose(self, arm):
        shape, *_ = _run(arm, color=False, mixing=0.0, **TVERSKY)
        rescore, dist, _ = _run(arm, color=True,
                                color_mode=MODE_SHAPE_POSE_COLOR_RESCORE,
                                mixing=0.5, **TVERSKY)
        # pose, start quaternion, every volume and the penalty column: all of 9 onward
        np.testing.assert_array_equal(
            np.ascontiguousarray(shape[:, 9:]).view(np.uint8),
            np.ascontiguousarray(rescore[:, 9:]).view(np.uint8))
        assert recovered_fraction(dist) <= SHAPE_ONLY_CEILING


@pytest.mark.parametrize("arm", ARMS)
def test_the_similarity_changes_the_score_not_the_recovery(arm):
    """Same pose, two readings of it."""
    scores = {}
    for name, kw in (("tanimoto", {}), ("tversky", TVERSKY)):
        rows, dist, _ = _run(arm, color=True, color_mode=MODE_COMBO_OPTIMAL,
                             mixing=0.5, **kw)
        assert recovered_fraction(dist) >= 0.95, name
        hit = dist < 0.6
        scores[name] = float(rows[hit, 1].mean())          # reported shape ratio
    # the fragment is about half the host (A ~ 258, B ~ 524): C/(A+B-C) ~ 0.5
    # while C/A ~ 1. Loose on purpose; the separation is a factor of two.
    assert scores["tanimoto"] < 0.6
    assert scores["tversky"] > 0.9
