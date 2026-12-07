"""The penalty column is exactly zero when no penalty is in play.

``scores.PENALTY_OVERLAP`` was added to the row after the committed fixtures
were pinned, and every row writer (CPU legacy and combo routes, the CUDA
analytic and field kernels, the Metal row writer) had to start writing it. A
writer that forgot would leave whatever the output buffer held. The CUDA tests
fill the buffer with NaN first, so an unwritten column stays NaN and a column
written as anything but zero fails too. The CPU scorer allocates its own output
(uninitialized), so its test cannot pre-fill it: it can only pin that the column
reads zero, which a forgotten write would usually, not always, fail; the CPU
writers are pinned against the reference with a penalty in
``test_cpu_penalty_field.py``.

The penalty term itself is tested elsewhere (``test_penalty_reference.py`` for
the contract, the backend tests for each implementation); this file only pins
the no-penalty case that every pre-existing caller is in.
"""
import json
import pathlib

import numpy as np
import pytest

from roshambo3.scores import N_SCORE_COLUMNS, PENALTY_OVERLAP

FIXTURE = pathlib.Path(__file__).resolve().parent / "data" / "anchor_fixture.npz"


class TestCpu:

    @pytest.mark.skipif(not FIXTURE.exists(), reason="no anchor fixture")
    def test_cpu_rows_carry_an_exact_zero_penalty_column(self):
        from roshambo3 import backend

        z = np.load(FIXTURE, allow_pickle=False)
        record = json.loads(str(z["record"]))
        arrays = {k: z[k] for k in
                  ("query_coords", "query_n_atoms", "library_coords",
                   "library_counts", "pair_query_row", "pair_library_row")}
        scores = backend.select("cpu").score_pairs(
            steps=record["settings"]["steps"],
            start_mode=record["settings"]["start_mode"], **arrays)
        assert scores.shape[1] == N_SCORE_COLUMNS
        assert np.array_equal(scores[:, PENALTY_OVERLAP],
                              np.zeros(len(scores), np.float32))
        assert np.isfinite(scores).all()


class TestCudaColumn:
    """GPU class: declared as such in ``suite_resources.json``."""

    @pytest.mark.parametrize("pose_search", ["FIELD", "ANALYTIC"])
    def test_cuda_rows_carry_an_exact_zero_penalty_column(self, pose_search):
        from roshambo3.backend import cuda

        if not cuda.available():
            pytest.skip("no CUDA extension in this build")
        import bench.make_golden as mk
        from roshambo3.backend import PoseSearch, UpdateRule, score_pairs
        from roshambo3.layout import tile32

        coords, n_real = mk.make_input()
        nq, nl = mk.N_QUERIES, mk.N_LIBRARY
        qc = np.ascontiguousarray(coords[:nq])
        qn = np.ascontiguousarray(n_real[:nq])
        tn = np.ascontiguousarray(n_real[nq:])
        n_pairs = nq * nl
        out = np.full((n_pairs, N_SCORE_COLUMNS), np.nan, np.float32)
        score_pairs(
            query_coords=qc, query_types=np.zeros((nq, mk.L), np.int32),
            query_n_atoms=qn, library_coords=tile32(coords[nq:]),
            library_counts=tn.astype(np.uint8).reshape(-1, 1),
            pair_query_row=np.repeat(np.arange(nq, dtype=np.int32), nl),
            pair_library_row=np.tile(np.arange(nl, dtype=np.int32), nq),
            interaction_r=np.ones((1, 1), np.float32),
            interaction_p=np.zeros((1, 1), np.float32),
            pose_search=PoseSearch[pose_search],
            update_rule=UpdateRule.ADAGRAD_QADD, out=out, **mk.OPT)
        assert np.array_equal(out[:, PENALTY_OVERLAP],
                              np.zeros(n_pairs, np.float32))
        assert np.isfinite(out).all()


def test_the_result_invariants_accept_a_penalized_negative_overlap():
    """V' = V - mu*E is legitimately negative where the penalty exceeds the
    overlap; what a sum of positive Gaussians cannot do is make V negative,
    which is V' plus the penalty column."""
    from roshambo3 import scores as cols
    from roshambo3.numerics import check_result_invariants

    row = np.zeros((1, N_SCORE_COLUMNS), np.float32)
    row[0, cols.POSE_QUAT] = (1.0, 0.0, 0.0, 0.0)
    row[0, cols.SELF_OVERLAP_QUERY] = 100.0
    row[0, cols.SELF_OVERLAP_LIBRARY] = 100.0
    row[0, cols.OVERLAP_VOLUME] = -10.0
    row[0, PENALTY_OVERLAP] = 60.0           # V = 50, penalized V' = -10
    assert check_result_invariants(row) == []
    row[0, PENALTY_OVERLAP] = 0.0            # nothing explains the negative
    assert any("negative" in p for p in check_result_invariants(row))

    # the penalty volume is a non-negative quantity, and the unpenalized
    # overlap it implies is still bounded by Cauchy-Schwarz: garbage in column 20
    # cannot be used to hide either kind of fault
    row[0, PENALTY_OVERLAP] = -1.0
    assert any("negative penalty" in p for p in check_result_invariants(row))
    row[0, cols.OVERLAP_VOLUME] = 10.0
    row[0, PENALTY_OVERLAP] = 500.0          # V = 510 > sqrt(100 * 100)
    assert any("Cauchy-Schwarz" in p for p in check_result_invariants(row))
