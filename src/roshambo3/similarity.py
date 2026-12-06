"""Which similarity a screen reports, and the one place its algebra lives.

Every reported similarity in ROSHAMBO3 has the shape ``C / den`` where ``C`` is
the cross overlap and the denominator is a fixed linear combination of the two
self-overlaps and ``C`` itself::

    den = wA*A + wB*B + wC*C

so a similarity is three coefficients, not a branch. ``A`` is the **query**
self-overlap and ``B`` the **library** one -- the asymmetry is the whole point
of Tversky and getting it backwards silently inverts what the weight means.

===============  ====================  ==========================================
name             (wA, wB, wC)          is
===============  ====================  ==========================================
``tanimoto``     ``(1, 1, -1)``        Grant-Pickup, the shipped default
``tversky``      ``(X, 1-X, 0)``       X=1 is C/A ("how much of the query is
                                       covered"), X=0 is C/B, X=0.5 is Dice
===============  ====================  ==========================================

**Named ``similarity`` and not ``metric`` on purpose.** ``roshambo3.metrics`` is
the evaluation machinery -- recall, enrichment, rank agreement -- and a second
meaning of "metric" in the same package would be a standing trap. (Neither is a
metric in the mathematical sense either.)

Two properties of the Tversky family that the rest of the codebase has to
respect, because the Tanimoto does not have them:

* **It is not bounded by 1.** With ``C <= sqrt(A*B)`` (Cauchy-Schwarz, the same
  bound ``scores.check_self_overlap_bound`` rests on) the supremum is
  ``1/(2*sqrt(X*(1-X)))`` -- exactly 1 only at X=0.5, 1.67 at X=0.1, 5.03 at
  X=0.01, unbounded as X approaches either end. Any ``0 <= s <= 1`` assumption
  is wrong for X != 0.5. :func:`upper_bound` is that ceiling, for the places
  that need something to assert.
* **Its denominator cannot cancel.** ``wC`` is zero, so the denominator is a
  sum of non-negative terms with no pole and no catastrophic cancellation --
  unlike ``A + B - C``, which approaches zero exactly where the Tanimoto
  approaches 1.

**In shape-only and mode 2, the similarity changes nothing but the reported
ratio** -- not the pose, not the winning start, not the overlaps. Every
similarity here is a strictly increasing function of ``C`` at fixed ``A`` and
``B`` (for Tversky trivially, since the denominator does not involve ``C``; for
Tanimoto because ``dT/dC = (A+B)/(A+B-C)^2 > 0``), so a single-channel search
maximizes the same thing whichever is reported. That is what lets the optimizer
stay untouched there, and why start selection compares the raw overlap
(``doc/NUMERICS_POLICY.md`` section 4i).

**Mode 3 is different and the distinction matters.** Its objective is the
blend ``(1-m)*T_shape + m*T_color``, which is NOT monotone in either channel's
overlap alone, so under mode 3 the similarity enters the descent direction --
through each channel's ``dT/dC`` -- and the cross-start selection. Poses move.
Any claim that the pose is similarity-independent is a claim about shape-only
and mode 2 only.
"""

from __future__ import annotations

import math

#: The Grant-Pickup Tanimoto, ``C / (A + B - C)``. The shipped default.
TANIMOTO = "tanimoto"

#: ``C / (X*A + (1-X)*B)``, with ``X`` the **query** weight in ``[0, 1]``.
TVERSKY = "tversky"

#: Every similarity a screen may request.
SIMILARITIES = (TANIMOTO, TVERSKY)

#: Coefficients of the shipped default, as :func:`coefficients` returns them.
TANIMOTO_COEFFICIENTS = (1.0, 1.0, -1.0)


class SimilarityError(ValueError):
    """A similarity name or weight that cannot be scored."""


def validate(similarity: str, tversky_weight=None) -> None:
    """Refuse a similarity/weight pair, with the reason.

    Deliberately strict in both directions: an unknown name is refused, and so
    is a weight supplied for a similarity that has none. A caller who sets
    ``tversky_weight`` and leaves ``similarity`` at its default has almost
    certainly not asked for what they think, and silently ignoring the weight
    would report Tanimotos under a Tversky-shaped call.
    """
    if similarity not in SIMILARITIES:
        raise SimilarityError(
            f"unknown similarity {similarity!r}; expected one of "
            f"{', '.join(map(repr, SIMILARITIES))}")
    if similarity == TVERSKY:
        if tversky_weight is None:
            raise SimilarityError(
                "similarity='tversky' requires tversky_weight, the query "
                "weight X in [0, 1]: X=1 scores C/A ('how much of the query "
                "is covered'), X=0 scores C/B, X=0.5 is Dice")
        x = float(tversky_weight)
        if not 0.0 <= x <= 1.0 or math.isnan(x):
            raise SimilarityError(
                f"tversky_weight must be in [0, 1], got {tversky_weight!r}")
    elif tversky_weight is not None:
        raise SimilarityError(
            f"tversky_weight is only meaningful for similarity='tversky', "
            f"not {similarity!r}; leave it unset")


def coefficients(similarity: str, tversky_weight=None):
    """``(wA, wB, wC)`` for ``den = wA*A + wB*B + wC*C``.

    The single definition. Backends receive these three floats rather than a
    name, so adding a similarity does not add a branch to any kernel.
    """
    validate(similarity, tversky_weight)
    if similarity == TANIMOTO:
        return TANIMOTO_COEFFICIENTS
    x = float(tversky_weight)
    return (x, 1.0 - x, 0.0)


def evaluate(v_ab: float, v_aa: float, v_bb: float, coeffs) -> float:
    """``C / (wA*A + wB*B + wC*C)``, guarded, in float64.

    The guard is ``den <= 0 -> 0.0``, the same rule and the same reason as the
    Tanimoto's (``reference.overlap.tanimoto``): with every coefficient
    positive -- which for Tversky means ``0 < X < 1`` -- a non-positive
    denominator means both sides are empty on this channel, and the only honest
    similarity to report is none.

    **At the endpoints that reading weakens and the behavior is kept
    deliberately.** At ``X=1`` the denominator is ``A`` alone, so an empty
    query plane gives ``den == 0`` while the library may be far from empty.
    Reporting 0 there is a choice, not a derivation: "what fraction of my query
    is covered" has no answer for an empty query, and 0 ranks it last, which is
    what an empty query deserves against a real one. Reporting 1 (vacuously
    covered) would rank every featureless query first. The guard is not the
    place to resolve that -- the caller should not be asking.
    """
    wa, wb, wc = coeffs
    if (wa, wb, wc) == TANIMOTO_COEFFICIENTS:
        # The literal expression, not the general form. In float64 the two are
        # bitwise equal, but keeping one spelling for the shipped default means
        # the oracle and the kernels agree about what "unchanged" means -- the
        # kernels DO have to keep the literal form, because `wA*A + wB*B + wC*C`
        # is a different FMA contraction from `A + B - C`.
        den = v_aa + v_bb - v_ab
    else:
        den = wa * v_aa + wb * v_bb + wc * v_ab
    return float(v_ab / den) if den > 0.0 else 0.0


def upper_bound(similarity: str, tversky_weight=None) -> float:
    """The largest value this similarity can take on consistent inputs.

    1.0 for the Tanimoto. For Tversky, ``1/(2*sqrt(X*(1-X)))``: maximize
    ``C/(X*A + (1-X)*B)`` subject to Cauchy-Schwarz ``C <= sqrt(A*B)``, which
    is attained at ``B/A = X/(1-X)``. Equals 1 only at X=0.5 (Dice) and
    diverges at either endpoint, so this is a real bound only in the interior
    -- ``inf`` is returned at X=0 and X=1 rather than a number that would
    invite a false sense of a ceiling.

    Use it where ``<= 1`` used to be asserted. It is checkable from the score
    row alone, since columns 3/5/6 carry ``C``, ``A`` and ``B``.
    """
    validate(similarity, tversky_weight)
    if similarity == TANIMOTO:
        return 1.0
    x = float(tversky_weight)
    d = x * (1.0 - x)
    return math.inf if d <= 0.0 else 1.0 / (2.0 * math.sqrt(d))
