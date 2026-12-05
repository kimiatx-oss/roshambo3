"""Tversky as a selectable similarity: the algebra, and what a screen may assume.

The property the whole design rests on, and the one worth pinning hardest, is
that the similarity is a **reporting** choice and not a search choice. Since
``doc/NUMERICS_POLICY.md`` section 4i the start is selected on the raw overlap,
and every similarity here is strictly increasing in that overlap at the pair's
fixed self-overlaps, so changing it must not move the pose, the winning start,
or any volume. :func:`test_only_the_ratio_columns_change` asserts that as byte
identity over the other eighteen columns rather than as a tolerance, because a
tolerance would pass even if the optimizer had quietly moved.

The second theme is that Tversky is **not bounded by 1** away from X=0.5, so
every ``0 <= s <= 1`` assumption inherited from the Tanimoto is wrong. That is
not hypothetical: on the committed anchor panel X=1 exceeds 1 on real
conformers, because the first-order Gaussian expression has no
inclusion-exclusion (``reference.overlap.tanimoto`` records the same fact for
``V_AB <= min(V_AA, V_BB)``, measured to 2.25).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from roshambo3 import similarity as S
from roshambo3.reference.overlap import tanimoto

TAN_COMBO, TAN_SHAPE = 0, 1
OVERLAP, SELF_Q, SELF_L = 3, 5, 6

#: Spans both endpoints and the Dice midpoint. The endpoints are the point of
#: the feature -- "how much of my query is covered" is X=1 -- so they are
#: tested, not excluded.
WEIGHTS = (0.0, 0.1, 0.5, 0.9, 1.0)


class TestTheAlgebra:
    def test_tanimoto_is_bitwise_what_it_always_was(self):
        """The default must not move by one ULP through the new seam.

        The coefficient form ``wA*A + wB*B + wC*C`` is the same value as
        ``A + B - C``, but routing the shipped default through it would make a
        declared numerics change out of a refactor. ``evaluate`` keeps the
        literal spelling; this is what says so.
        """
        rng = np.random.default_rng(0)
        coeffs = S.coefficients(S.TANIMOTO)
        for _ in range(5000):
            a = float(rng.uniform(0.1, 500.0))
            b = float(rng.uniform(0.1, 500.0))
            c = float(rng.uniform(0.0, math.sqrt(a * b)))
            assert S.evaluate(c, a, b, coeffs) == tanimoto(c, a, b)

    def test_half_is_dice(self):
        for a, b, c in ((3.0, 5.0, 2.0), (100.0, 1.0, 7.0), (1.0, 1.0, 1.0)):
            got = S.evaluate(c, a, b, S.coefficients(S.TVERSKY, 0.5))
            assert got == pytest.approx(2.0 * c / (a + b), rel=1e-15)

    def test_the_endpoints_are_the_asymmetric_coverage_measures(self):
        """X=1 divides by the QUERY self-overlap, X=0 by the library's.

        Getting this backwards silently inverts what the weight means for every
        caller, and both forms are plausible-looking, so it is pinned.
        """
        assert S.evaluate(4.0, 8.0, 99.0, S.coefficients(S.TVERSKY, 1.0)) == 0.5
        assert S.evaluate(4.0, 99.0, 8.0, S.coefficients(S.TVERSKY, 0.0)) == 0.5

    def test_an_empty_plane_guards_to_zero_rather_than_dividing(self):
        """At X=1 an empty query makes the denominator vanish on its own.

        Unlike the Tanimoto, where a zero denominator means BOTH sides are
        empty, here one side suffices. The answer is still 0 and the choice is
        deliberate: an empty query has no answer to "what fraction of it is
        covered", and 0 ranks it last where 1 would rank it first.
        """
        assert S.evaluate(0.0, 0.0, 3.7, S.coefficients(S.TVERSKY, 1.0)) == 0.0
        assert S.evaluate(0.0, 3.7, 0.0, S.coefficients(S.TVERSKY, 0.0)) == 0.0
        assert S.evaluate(0.0, 0.0, 0.0, S.coefficients(S.TVERSKY, 0.5)) == 0.0

    @pytest.mark.parametrize("x", (0.5, 0.3, 0.1, 0.05))
    def test_the_ceiling_is_attained_and_is_not_one(self, x):
        """``1/(2*sqrt(X(1-X)))`` is the sup of C/(XA+(1-X)B) under C<=sqrt(AB).

        Checked against a direct sweep rather than asserted, because this
        number is what replaces the ``<= 1`` invariant everywhere.
        """
        lam = np.linspace(1e-4, 50.0, 400_000)
        sweep = float(np.max(lam / (x + (1.0 - x) * lam * lam)))
        assert S.upper_bound(S.TVERSKY, x) == pytest.approx(sweep, rel=1e-5)
        if x != 0.5:
            assert S.upper_bound(S.TVERSKY, x) > 1.0

    def test_the_ceiling_is_infinite_at_the_endpoints(self):
        """Returned as inf, not as a large number that would look like a bound."""
        assert S.upper_bound(S.TVERSKY, 0.0) == math.inf
        assert S.upper_bound(S.TVERSKY, 1.0) == math.inf
        assert S.upper_bound(S.TANIMOTO) == 1.0

    @pytest.mark.parametrize("args", [
        (S.TVERSKY, None),        # a weight is required
        (S.TVERSKY, 1.5),         # outside [0, 1]
        (S.TVERSKY, -0.1),
        (S.TVERSKY, float("nan")),
        (S.TANIMOTO, 0.5),        # a weight that would be silently ignored
        ("dice", None),           # not a name we score
    ])
    def test_refused_rather_than_coerced(self, args):
        with pytest.raises(S.SimilarityError):
            S.validate(*args)


def _panel():
    z = np.load("tests/data/anchor_fixture.npz", allow_pickle=True)
    rec = json.loads(str(z["record"]))
    arrays = {k: z[k] for k in
              ("query_coords", "query_n_atoms", "library_coords",
               "library_counts", "pair_query_row", "pair_library_row")}
    return dict(steps=rec["settings"]["steps"],
                start_mode=rec["settings"]["start_mode"], **arrays)


def _bits(a):
    """Bit pattern of a float32 slice.

    A column of a 2-D array is not contiguous, and `view` to a different
    itemsize needs a contiguous last axis -- so copy first. Comparing bits
    rather than values is deliberate: it catches a -0.0/0.0 flip or a NaN
    payload change that `==` would call equal.
    """
    return np.ascontiguousarray(a).view(np.uint8)


@pytest.fixture(scope="module")
def panel():
    return _panel()


@pytest.fixture(scope="module")
def tanimoto_rows(panel):
    from roshambo3.backend import cpu
    return cpu.score_pairs(**panel)


class TestTheCpuScreenReportsIt:
    """End to end on the committed anchor panel: 16,384 real conformer pairs."""

    @pytest.mark.parametrize("x", WEIGHTS)
    def test_only_the_ratio_columns_change(self, panel, tanimoto_rows, x):
        """Columns 2-19 BYTE-identical: the similarity is not a search choice.

        Byte identity and not a tolerance. The whole argument for leaving the
        optimizer untouched is that the pose and the winning start cannot
        depend on which ratio is reported; a tolerance here would still pass if
        they had moved slightly, which is exactly the failure worth catching.
        """
        from roshambo3.backend import cpu
        got = cpu.score_pairs(similarity="tversky", tversky_weight=x, **panel)
        if np.array_equal(_bits(tanimoto_rows[:, 2:]), _bits(got[:, 2:])):
            return
        moved = [c for c in range(2, 20)
                 if not np.array_equal(_bits(tanimoto_rows[:, c]),
                                       _bits(got[:, c]))]
        pytest.fail(f"X={x} moved columns {moved}: the similarity must not "
                    "change the pose, the winning start, or any volume")

    @pytest.mark.parametrize("x", WEIGHTS)
    def test_the_reported_ratio_is_the_tversky_of_columns_3_5_6(self, panel, x):
        """And so is recomputable from the row, which is what makes a stored
        result re-interpretable without rescoring."""
        from roshambo3.backend import cpu
        got = cpu.score_pairs(similarity="tversky", tversky_weight=x, **panel)
        c = got[:, OVERLAP].astype(np.float64)
        a = got[:, SELF_Q].astype(np.float64)
        b = got[:, SELF_L].astype(np.float64)
        den = x * a + (1.0 - x) * b
        want = np.where(den > 0.0, c / np.where(den > 0.0, den, 1.0), 0.0)
        # float32 ULP of the reported value: the kernel divides UNSCALED
        # overlaps while these columns carry prefactor-scaled ones, so the two
        # agree to rounding and not bitwise.
        tol = 8 * np.spacing(np.maximum(want, 1e-30).astype(np.float32))
        for col in (TAN_SHAPE, TAN_COMBO):
            assert np.all(np.abs(got[:, col].astype(np.float64) - want) <= tol)

    def test_the_asymmetry_is_real_on_real_molecules(self, panel):
        from roshambo3.backend import cpu
        lo = cpu.score_pairs(similarity="tversky", tversky_weight=0.0, **panel)
        hi = cpu.score_pairs(similarity="tversky", tversky_weight=1.0, **panel)
        uneven = np.abs(lo[:, SELF_Q] - lo[:, SELF_L]) > 1e-3
        assert uneven.any(), "panel has no asymmetric pair to test with"
        assert not np.array_equal(lo[uneven, TAN_SHAPE], hi[uneven, TAN_SHAPE])

    def test_values_above_one_occur_and_stay_under_the_ceiling(self, panel):
        """X=1 exceeds 1 on this panel. Pinned so nobody reinstates a <=1 clamp.

        ``V_AB > V_AA`` is legal: the first-order Gaussian expression has no
        inclusion-exclusion. What does bound it is Cauchy-Schwarz, through
        :func:`similarity.upper_bound`.
        """
        from roshambo3.backend import cpu
        got = cpu.score_pairs(similarity="tversky", tversky_weight=1.0, **panel)
        assert got[:, TAN_SHAPE].max() > 1.0
        for x in (0.1, 0.5, 0.9):
            rows = cpu.score_pairs(similarity="tversky", tversky_weight=x,
                                   **panel)
            bound = S.upper_bound(S.TVERSKY, x)
            assert rows[:, TAN_SHAPE].max() <= bound * (1 + 1e-6)

    def test_everything_stays_finite(self, panel):
        from roshambo3.backend import cpu
        for x in WEIGHTS:
            got = cpu.score_pairs(similarity="tversky", tversky_weight=x,
                                  **panel)
            assert np.isfinite(got).all()

    def test_the_default_still_reproduces_the_committed_fixture(self,
                                                               tanimoto_rows):
        z = np.load("tests/data/anchor_fixture.npz", allow_pickle=True)
        assert np.array_equal(tanimoto_rows.view(np.uint8),
                              z["scores"].view(np.uint8))


class TestItRefusesRatherThanReportingSomethingElse:
    """A screen that cannot honor the request must say so.

    The hazard this guards is the one `api.py` and `cli.py` already guard
    elsewhere: a request that quietly degrades to the default returns numbers
    that look right and are not what was asked for.
    """

    @pytest.mark.parametrize("kwargs", [
        dict(similarity="tversky"),
        dict(similarity="tversky", tversky_weight=1.5),
        dict(similarity="tanimoto", tversky_weight=0.5),
        dict(similarity="dice"),
    ])
    def test_bad_requests(self, kwargs):
        from roshambo3.backend import cpu
        with pytest.raises(Exception):
            cpu.score_pairs(**kwargs, **_panel())

    def test_color_and_combination_are_refused_for_now(self):
        """Deferred, not silently Tanimoto.

        Under a Tversky with X != 0.5 the shape and color channels have
        different ceilings, so `mixing` stops weighting comparable quantities.
        That is an open design question; reporting a number anyway would answer
        it by accident.
        """
        from roshambo3.backend import cpu
        panel = _panel()
        with pytest.raises(ValueError, match="shape-only"):
            cpu.score_pairs(similarity="tversky", tversky_weight=0.5,
                            color=True, mixing=0.5, **panel)
