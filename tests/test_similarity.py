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

from roshambo3.scores import N_SCORE_COLUMNS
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


def _color_panel(n=48, seed=11):
    """Pairs carrying real color on both sides.

    The anchor fixture is shape-only, so the color modes need their own panel.
    Feature types 1 and 2 with a non-trivial interaction matrix, so the color
    channel is neither empty nor degenerate.
    """
    rng = np.random.default_rng(seed)
    nat, nf = 8, 3
    q = np.zeros((n, nat + nf, 4), np.float32)
    b = np.zeros_like(q)
    q[:, :nat, :3] = rng.normal(0, 1.3, (n, nat, 3))
    b[:, :nat, :3] = rng.normal(0, 1.1, (n, nat, 3))
    q[:, nat:, :3] = rng.normal(0, 1.3, (n, nf, 3))
    b[:, nat:, :3] = rng.normal(0, 1.1, (n, nf, 3))
    q[:, :, 3] = b[:, :, 3] = 1
    return dict(
        query_coords=q,
        query_types=np.tile(np.array([0] * nat + [1, 1, 2], np.int32), (n, 1)),
        query_n_atoms=np.full(n, nat, np.int32),
        library_coords=b,
        library_counts=np.tile([nat, 2, 1], (n, 1)).astype(np.uint8),
        pair_query_row=np.arange(n, dtype=np.int32),
        pair_library_row=np.arange(n, dtype=np.int32),
        interaction_r=np.array([[0, 0, 0], [0, .8, 1.3], [0, 1.3, .7]],
                               np.float32),
        interaction_p=np.array([[0, 0, 0], [0, 1., .6], [0, .6, .9]],
                               np.float32),
    )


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
        moved = [c for c in range(2, N_SCORE_COLUMNS)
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
        """Bit identity, but only where the fixture claims it.

        The fixture was committed from an x86 libm and is NOT claimed bitwise
        portable: `test_anchor` relaxes it to a p99 tolerance on any other
        ISA. Asserting bytes here on an ARM or macOS runner would fail for
        reasons that have nothing to do with the similarity, so this follows
        the same rule and leaves the cross-platform question to `test_anchor`.
        """
        import json
        import platform
        z = np.load("tests/data/anchor_fixture.npz", allow_pickle=True)
        recorded = json.loads(str(z["record"]))["platform"]["machine"]
        if platform.machine().lower() != recorded.lower():
            pytest.skip(f"fixture was committed on {recorded}; bit identity is "
                        "not claimed on this platform (see test_anchor)")
        # The fixture predates the penalty column: compare the columns that
        # existed, and require the new one to be exactly zero.
        from roshambo3.scores import BASELINE_COLUMNS, PENALTY_OVERLAP
        assert np.array_equal(
            np.ascontiguousarray(tanimoto_rows[:, BASELINE_COLUMNS]).view(np.uint8),
            z["scores"].view(np.uint8))
        assert not tanimoto_rows[:, PENALTY_OVERLAP].any()


class TestEveryCpuShapeArmReportsIt:
    """The CPU has several shape search arms (scalar analytic, query-atom and
    library-atom grains, the conformer-SIMD grain at widths 1, 8 and 16) and each
    forms its own per-pair result before the ratio is recomputed from the
    overlaps. Start selection was rewritten in every one of them, so each must be
    shown to report the requested similarity and to leave the search alone."""

    ARMS = [(-1, 1, False), (0, 1, False), (1, 1, False), (1, 8, False),
            (2, 1, True), (2, 8, True), (2, 16, True)]

    @staticmethod
    def _width_available(width):
        from roshambo3.backend import cpu
        if width == 1:
            return True
        need = {8: "X86_64_V3", 16: "X86_64_V4"}.get(width)
        try:
            return need in set(cpu.extension().compiled_targets().split(","))
        except Exception:
            return False

    @pytest.mark.parametrize("arm", ARMS, ids=lambda a: f"grain{a[0]}-w{a[1]}")
    @pytest.mark.parametrize("x", [0.0, 1.0])
    def test_the_arm_reports_the_tversky_and_leaves_the_search_alone(
            self, panel, arm, x):
        from roshambo3.backend import cpu
        grain, width, poly = arm
        if not self._width_available(width):
            pytest.skip(f"this build does not carry width {width}")
        knobs = dict(grain=grain, width=width, poly=poly)
        base = cpu.score_pairs(**panel, **knobs)
        got = cpu.score_pairs(**panel, **knobs, similarity="tversky",
                              tversky_weight=x)
        c = S.coefficients("tversky", x)
        want = np.array([S.evaluate(float(r[OVERLAP]), float(r[SELF_Q]), float(r[SELF_L]), c)
                         for r in got])
        np.testing.assert_allclose(got[:, TAN_SHAPE].astype(np.float64), want,
                                   rtol=2e-5, atol=1e-7)
        keep = [k for k in range(N_SCORE_COLUMNS) if k not in (TAN_COMBO, TAN_SHAPE)]
        np.testing.assert_array_equal(
            np.ascontiguousarray(base[:, keep]).view(np.uint8),
            np.ascontiguousarray(got[:, keep]).view(np.uint8))
        assert not np.array_equal(base[:, TAN_SHAPE], got[:, TAN_SHAPE])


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

    def test_a_color_mode_contradicting_the_color_flag_is_refused(self):
        """`color` and `color_mode` name one choice, so a disagreement raises.

        Reconciling them silently would hand the caller whichever of the two
        they did not mean, with scores that look entirely reasonable.
        """
        from roshambo3.backend import cpu
        from roshambo3.backend.spec import ColorMode
        for kwargs in (dict(color=False, color_mode=ColorMode.COMBO_OPTIMAL),
                       dict(color=True, color_mode=ColorMode.SHAPE_ONLY)):
            with pytest.raises(ValueError, match="contradicts"):
                cpu.score_pairs(**kwargs, **_panel())


class TestTheColorModeVocabulary:
    """Three states, named once.

    `(color: bool, ColorPlacement)` spans them across two fields, and
    `reference.color` spells them as strings. ColorMode is the single value;
    these pin that the spellings cannot drift apart.
    """

    def test_the_enum_values_are_the_oracle_strings(self):
        from roshambo3.backend.spec import ColorMode
        from roshambo3.reference import color as oracle
        assert ColorMode.SHAPE_ONLY.value == oracle.MODE_SHAPE_ONLY
        assert (ColorMode.RESCORE_AT_POSE.value
                == oracle.MODE_SHAPE_POSE_COLOR_RESCORE)
        assert ColorMode.COMBO_OPTIMAL.value == oracle.MODE_COMBO_OPTIMAL

    @pytest.mark.parametrize("color,placement,expected", [
        (False, "AT_POSE", "SHAPE_ONLY"),
        (False, "IN_GRADIENT", "SHAPE_ONLY"),
        (True, "AT_POSE", "RESCORE_AT_POSE"),
        (True, "IN_GRADIENT", "COMBO_OPTIMAL"),
    ])
    def test_the_two_fields_map_onto_the_three_states(self, color, placement,
                                                      expected):
        from roshambo3.backend.spec import ColorMode, ColorPlacement
        got = ColorMode.of(color, getattr(ColorPlacement, placement))
        assert got.name == expected
        assert got.scores_color == color

    def test_screen_config_reports_its_mode(self):
        from roshambo3.backend.spec import ColorMode, ColorPlacement
        from roshambo3.engine.config import ScreenConfig
        assert ScreenConfig().color_mode is ColorMode.SHAPE_ONLY
        assert ScreenConfig(color=True).color_mode is ColorMode.RESCORE_AT_POSE
        assert ScreenConfig(
            color=True, color_placement=ColorPlacement.IN_GRADIENT
        ).color_mode is ColorMode.COMBO_OPTIMAL


class TestColorAndCombinationHonourTheSimilarity:
    """Every ratio column, in both color modes.

    The bug this pins is silent: the mode 2 rescore open-codes its own ratio,
    so an earlier version of this work reported a Tversky shape score in
    column 1 and a Tanimoto color score in column 2, with column 0 blending
    the two. Nothing raises; the numbers just stop meaning anything.
    """

    @pytest.mark.parametrize("mode_name", ["RESCORE_AT_POSE", "COMBO_OPTIMAL"])
    @pytest.mark.parametrize("x", [0.0, 0.5, 1.0])
    def test_all_three_ratio_columns_follow_the_similarity(self, mode_name, x):
        import numpy as np
        from roshambo3.backend import cpu
        from roshambo3.backend.spec import ColorMode
        panel = _color_panel()
        common = dict(color=True, mixing=0.5, steps=25, start_mode=1,
                      color_mode=getattr(ColorMode, mode_name), **panel)
        got = cpu.score_pairs(similarity="tversky", tversky_weight=x, **common)
        c = S.coefficients("tversky", x)
        ts = np.array([S.evaluate(float(r[OVERLAP]), float(r[SELF_Q]),
                                  float(r[SELF_L]), c) for r in got])
        tc = np.array([S.evaluate(float(r[4]), float(r[7]), float(r[8]), c)
                       for r in got])
        for col, want in ((TAN_SHAPE, ts), (2, tc),
                          (TAN_COMBO, 0.5 * ts + 0.5 * tc)):
            tol = 32 * np.spacing(
                np.maximum(np.abs(want), 1e-30).astype(np.float32))
            assert np.all(np.abs(got[:, col].astype(np.float64) - want) <= tol)


class TestTheMixedDescentDirection:
    """The analytic direction against the float64 oracle's central difference.

    This is the check the reporting tests cannot do. Mode 3 ascends the mixed
    objective, and each channel's raw overlap derivative is weighted by that
    channel's own dT/dC before mixing. Get that weight wrong and the optimizer
    still converges, to a pose that looks entirely reasonable, and every check
    of the reported columns still passes -- because those columns are evaluated
    at whatever pose the search landed on. Only an independently computed
    derivative can see it.

    Two KNOWN convention constants separate the two vectors, and neither is a
    similarity question: the kernel's rotation generators are space-frame
    half-angle where the oracle's are axis-angle (a factor of 2), and the
    kernel works in the reduced frame (a factor of 1/COORD_SCALE). They are
    corrected for here rather than absorbed into a tolerance, so this is an
    equality and not a direction-only comparison.
    """

    @staticmethod
    def _case(seed):
        rng = np.random.default_rng(seed)
        nat, nf = 7, 3
        qc = np.zeros((nat + nf, 4), np.float32)
        qc[:nat, :3] = rng.normal(0, 1.3, (nat, 3))
        qc[nat:, :3] = rng.normal(0, 1.3, (nf, 3))
        lc = np.zeros_like(qc)
        lc[:nat, :3] = rng.normal(0, 1.1, (nat, 3))
        lc[nat:, :3] = rng.normal(0, 1.1, (nf, 3))
        qc[:, 3] = lc[:, 3] = 1
        r = np.zeros((3, 3), np.float32)
        p = np.zeros((3, 3), np.float32)
        r[1:, 1:] = [[0.8, 1.3], [1.3, 0.7]]
        p[1:, 1:] = [[1.0, 0.6], [0.6, 0.9]]
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        return (qc, np.array([0] * nat + [1, 1, 2], np.int32), nat, lc,
                np.array([nat, 2, 1], np.uint8), r, p,
                q.astype(np.float32),
                rng.normal(scale=0.4, size=3).astype(np.float32))

    @pytest.mark.parametrize("name,x", [("tanimoto", None), ("tversky", 0.0),
                                        ("tversky", 0.25), ("tversky", 0.5),
                                        ("tversky", 1.0)])
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_it_matches_the_oracle(self, name, x, seed):
        from roshambo3.backend import cpu
        from roshambo3.numerics import COORD_SCALE
        from roshambo3.reference.color import mixed_similarity_gradient

        qc, qt, nat, lc, lcnt, r, p, q, t = self._case(seed)
        kw = ({} if name == "tanimoto" else
              {"similarity_coefficients":
               [float(c) for c in S.coefficients(name, x)]})
        analytic = np.asarray(cpu.extension().scalar_combo_direction(
            qc, qt, nat, lc, lcnt, r, p, q, t, np.float32(0.5), **kw),
            dtype=np.float64)
        numerical = np.asarray(mixed_similarity_gradient(
            qc[:nat, :3].astype(np.float64), lc[:nat, :3].astype(np.float64),
            qc[nat:, :3].astype(np.float64), qt[nat:].astype(np.int64),
            lc[nat:, :3].astype(np.float64), np.array([1, 1, 2], np.int64),
            r.astype(np.float64), p.astype(np.float64), 0.5,
            q.astype(np.float64), t.astype(np.float64),
            similarity=name, tversky_weight=x), dtype=np.float64)

        # kernel: [unused, 3 rotation, 3 translation]; oracle: [3 rot, 3 trans]
        a_rot, a_trn = analytic[1:4], analytic[4:7]
        n_rot, n_trn = numerical[0:3], numerical[3:6]
        for a, n, conv, what in ((a_rot, n_rot, 2.0, "rotation"),
                                 (a_trn, n_trn, 1.0 / float(COORD_SCALE),
                                  "translation")):
            assert np.linalg.norm(n) > 0, f"{what}: oracle gradient vanished"
            signed = float(np.dot(a, n)
                           / (np.linalg.norm(a) * np.linalg.norm(n)))
            # The kernel gradient is NEGATED (subtracting it ascends the
            # score), the oracle's is the plain derivative: exactly opposite.
            # Checked with its sign, so a flipped descent direction fails.
            assert signed < -(1 - 1e-6), f"{what} direction: cos {signed}"
            ratio = np.linalg.norm(a) / np.linalg.norm(n) / conv
            assert abs(ratio - 1.0) < 2e-3, f"{what} magnitude: {ratio}"


def _one_sided_panel(empty: str, n=16, seed=3):
    """A color panel where one side has NO color features at all.

    `empty` is "query" or "library". The Tanimoto's guard reads a non-positive
    denominator as "both sides empty"; a Tversky at X=0 or X=1 drops one
    self-overlap from its denominator, so the same guard also fires when only
    the side it divides by is empty. The score must still be a finite 0.
    """
    rng = np.random.default_rng(seed)
    nat, nf = 8, 3
    width = nat if empty == "query" else nat + nf
    q = np.zeros((n, width, 4), np.float32)
    q[:, :nat, :3] = rng.normal(0, 1.3, (n, nat, 3))
    q[:, :, 3] = 1
    b = np.zeros((n, nat + nf, 4), np.float32)
    b[:, :nat, :3] = rng.normal(0, 1.1, (n, nat, 3))
    b[:, nat:, :3] = rng.normal(0, 1.1, (n, nf, 3))
    b[:, :, 3] = 1
    if empty == "library":
        # The layout is a contiguous heavy-atom prefix, then the color
        # features, then zero-weight padding. A library with no features has
        # NOTHING in the feature slots -- leaving coordinates and weights there
        # is an occupied slot beyond n_real + n_color, which the loader refuses.
        b[:, nat:, :] = 0.0
    qt = np.zeros((n, width), np.int32)
    if empty != "query":
        qt[:, nat:] = [1, 1, 2]
    counts = np.tile([nat, 2, 1], (n, 1)) if empty != "library" \
        else np.tile([nat, 0, 0], (n, 1))
    return dict(
        query_coords=q, query_types=qt,
        query_n_atoms=np.full(n, nat, np.int32),
        library_coords=b, library_counts=counts.astype(np.uint8),
        pair_query_row=np.arange(n, dtype=np.int32),
        pair_library_row=np.arange(n, dtype=np.int32),
        interaction_r=np.array([[0, 0, 0], [0, .8, 1.3], [0, 1.3, .7]], np.float32),
        interaction_p=np.array([[0, 0, 0], [0, 1., .6], [0, .6, .9]], np.float32),
    )


class TestAnEmptyColorPlaneOnOneSide:
    """The guard at the kernel, not just in the Python `evaluate`.

    `test_an_empty_plane_guards_to_zero_rather_than_dividing` covers the Python
    function. This drives the C++ ratio helpers, which have their own copy of
    the guard and are what a screen actually runs.
    """

    @pytest.mark.parametrize("empty", ["query", "library"])
    @pytest.mark.parametrize("x", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("mode", ["RESCORE_AT_POSE", "COMBO_OPTIMAL"])
    def test_it_is_a_finite_zero_never_nan(self, empty, x, mode):
        from roshambo3.backend import cpu
        from roshambo3.backend.spec import ColorMode
        got = cpu.score_pairs(
            color=True, mixing=0.5, steps=25, start_mode=1,
            color_mode=getattr(ColorMode, mode),
            similarity="tversky", tversky_weight=x,
            **_one_sided_panel(empty))
        assert np.isfinite(got).all(), "a one-sided empty plane produced NaN/Inf"
        # nothing on one side to overlap with, whatever the denominator is
        assert np.all(got[:, 2] == 0.0)
        assert np.all(got[:, 4] == 0.0)


class TestMode2IsIndependentOfTheSimilarityExceptTheRatios:
    """Mode 2's pose is the shape-only pose, so the similarity can only change
    columns 0 to 2. Asserted as byte identity over everything else -- the
    volumes, the self-overlaps, the pose and the start -- because that is the
    claim doc/COLOR_CONTRACT.md section 11 makes, and the shape-only version of
    this test says nothing about the color volumes (columns 4, 7, 8)."""

    @pytest.mark.parametrize("x", WEIGHTS)
    def test_columns_3_to_19_do_not_move(self, x):
        from roshambo3.backend import cpu
        from roshambo3.backend.spec import ColorMode
        panel = _color_panel()
        common = dict(color=True, mixing=0.5, steps=25, start_mode=1,
                      color_mode=ColorMode.RESCORE_AT_POSE, **panel)
        base = cpu.score_pairs(**common)
        got = cpu.score_pairs(similarity="tversky", tversky_weight=x, **common)
        moved = [c for c in range(3, N_SCORE_COLUMNS)
                 if not np.array_equal(_bits(base[:, c]), _bits(got[:, c]))]
        assert moved == [], f"X={x} moved columns {moved}"
