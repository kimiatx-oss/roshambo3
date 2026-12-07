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

Search is unaffected by the similarity, as without a penalty: the penalty is
merged into the field the search samples, both similarities are increasing in
``V'`` at fixed ``A, B``, so the pose, the start and every volume must be
bit-identical across similarities and only the ratio columns may differ.
"""
import numpy as np
import pytest

from roshambo3 import similarity as S
from roshambo3.backend import cpu, cuda
from roshambo3.optimizer import lr_t_for_steps
from roshambo3.penalty import PenaltySpec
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


def test_the_two_similarities_feel_the_same_penalty_differently(anchor):
    """The documented asymmetry, measured: at one mu the Tanimoto counts the
    penalty in numerator AND denominator, a Tversky only in the numerator, so
    the two lose different fractions of their un-penalized score."""
    spec = PenaltySpec(_wall(), MU)
    free = _cpu_rows(anchor, None, **_tversky(0.5))
    walled = _cpu_rows(anchor, spec, **_tversky(0.5))
    free_t, walled_t = _cpu_rows(anchor, None), _cpu_rows(anchor, spec)
    hit = walled_t[:, PENALTY_OVERLAP] > 0
    assert hit.any()
    # Same pair, penalized vs not: how much of the score the wall removed.
    lost_dice = 1.0 - walled[hit, 1].astype(np.float64) / np.maximum(free[hit, 1], 1e-9)
    lost_tan = 1.0 - walled_t[hit, 1].astype(np.float64) / np.maximum(free_t[hit, 1], 1e-9)
    assert np.isfinite(lost_dice).all() and np.isfinite(lost_tan).all()
    assert not np.allclose(lost_dice, lost_tan, rtol=1e-3)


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
