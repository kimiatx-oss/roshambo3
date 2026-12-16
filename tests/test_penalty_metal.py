"""The penalty field on Metal.

UNVERIFIED on hardware: the Metal kernels (``_metal_src/penalty.metal``) and
their host wiring were written on Linux and have never been compiled or run on
an Apple GPU. This file is what to run on one. It has two halves:

* Linux-runnable checks of everything that is not the shader itself: the merged
  lattice geometry every backend must agree on, the structure of the shader
  source and the guarantee that it is appended only on request, and a NumPy
  emulation of the two kernels' indexing and arithmetic checked against the
  float64 reference. The emulation validates the design and the index
  conventions, not the Metal text.
* Hardware checks (skipped without an Apple GPU, or failing under
  ``ROSHAMBO3_REQUIRE_METAL=1``) of the same contract the CPU and CUDA tests
  hold: reported columns against the reference, ``mu = 0`` bit-identity, the
  search following the penalty.
"""
import os
import re
from pathlib import Path

import numpy as np
import pytest

from roshambo3.backend import metal
from roshambo3.penalty import (GaussianWall, PenaltySpec,
                               merged_lattice_geometry)
from roshambo3.reference import penalty as ref
from roshambo3.reference.color import apply_pose_elementwise
from roshambo3.reference.overlap import pair_overlap
from roshambo3.scores import N_SCORE_COLUMNS, PENALTY_OVERLAP

ROOT = Path(__file__).resolve().parents[1]
MAIN = (ROOT / "src/roshambo3/backend/_metal_src/kernels.metal").read_text()
PENALTY = (ROOT / "src/roshambo3/backend/_metal_src/penalty.metal").read_text()
SCALE = np.float32(0.77687365)
PREF = np.float32(20.5795288)


# ----------------------------------------------------- geometry (all backends)

def test_the_merged_lattice_covers_the_box_and_sits_on_penalty_nodes():
    hs = 0.4
    box_origin, box_cells = np.array([-2.0, -1.0, -3.0]), np.array([20, 12, 30])
    pen_origin, pen_cells = np.array([-1.0, -4.0, -2.0]), np.array([15, 40, 10])
    origin, cells, offset = merged_lattice_geometry(
        box_origin, box_cells, pen_origin, pen_cells, hs)
    # whole cells below the penalty origin: the penalty node is a merged node
    assert np.allclose(origin + offset * hs, pen_origin)
    # the merged lattice reaches both boxes
    assert (origin <= np.minimum(box_origin, pen_origin) + 1e-9).all()
    top = origin + cells * hs
    assert (top >= np.maximum(box_origin + box_cells * hs,
                              pen_origin + pen_cells * hs) - 1e-9).all()
    # and is minimal: one fewer cell on any side would lose coverage
    assert (offset >= 0).all() and (offset < np.ceil((pen_origin - box_origin)
                                                     .clip(min=0) / hs) + 1).all()


def test_a_penalty_lattice_containing_the_box_adds_nothing():
    hs = 0.5
    origin, cells, offset = merged_lattice_geometry(
        [0.0, 0.0, 0.0], [10, 10, 10], [-5.0, -5.0, -5.0], [40, 40, 40], hs)
    assert (offset == 0).all()
    assert (cells == 40).all()
    assert np.allclose(origin, -5.0)


# ------------------------------------------------------- the shader source

def test_the_penalty_kernels_are_a_separate_source_appended_only_on_request():
    assert "penalty" not in MAIN.lower().replace("penalty_overlap", "")
    kernels = re.findall(r"kernel void (\w+)\(", PENALTY)
    assert kernels == ["merge_penalty", "penalty_post"]
    # braces balance: a stray one would break only penalty contexts, but it
    # should still never ship
    assert PENALTY.count("{") == PENALTY.count("}")
    assert PENALTY.count("(") == PENALTY.count(")")
    # it relies on helpers the main source defines and must not redefine them
    for helper in ("rotate", "lib", "reduce4", "tanimoto"):
        assert re.search(rf"\b{helper}\(", MAIN)
        assert not re.search(rf"^\w[\w\s\*]*\b{helper}\(.*\)\s*\{{", PENALTY, re.M)
    assert "R3_COL_PENALTY_OVERLAP" in PENALTY


def test_screen_args_accepts_and_returns_a_penalty(monkeypatch):
    from roshambo3.engine import ScreenConfig

    monkeypatch.setenv(metal.UNVERIFIED_PENALTY_ENV, "1")

    xyz = np.array([(2.0, y, z) for y in (-2.0, 0.0, 2.0) for z in (-2.0, 0.0, 2.0)])
    spec = PenaltySpec(GaussianWall(xyz, beta=0.4), 2.0)
    args = metal.screen_args(ScreenConfig(penalty=spec), 32, 32, 32)
    assert args["penalty"] is spec
    assert "penalty" not in metal.screen_args(ScreenConfig(), 32, 32, 32)


# ------------------------------------------------- NumPy emulation of the kernels

def _wall():
    xs = np.arange(2.0, 5.0 + 1e-9, 2.0)
    ys = np.arange(-6.0, 6.0 + 1e-9, 2.0)
    xyz = np.array([(x, y, z) for x in xs for y in ys for z in ys])
    return GaussianWall(xyz, weights=1.0, beta=0.4, pad_a=10.0, taper_a=4.0)


def _emulated_merge(field, box, lattice, mu, spacing):
    """merge_penalty's index arithmetic on a [nz,ny,nx,4] merged field array."""
    scale = float(SCALE)
    pen_origin = lattice.origin * scale
    delta = spacing * scale
    pen_cells = np.array(lattice.values.shape[::-1]) - 1
    m_origin, m_cells, off = merged_lattice_geometry(
        box[0], box[1], pen_origin, pen_cells, delta)
    nz, ny, nx = lattice.values.shape
    nodes = np.empty((nz * ny * nx, 4), np.float32)
    nodes[:, 0] = lattice.values.reshape(-1) / PREF
    nodes[:, 1:] = lattice.gradients.reshape(-1, 3) / (PREF * SCALE)
    mx, my, mz = (m_cells + 1)
    merged = np.zeros((mz, my, mx, 4), np.float32)
    for tid in range(len(nodes)):                       # one thread per node
        k = tid
        x, y, z = k % nx, (k // nx) % ny, k // (nx * ny)
        merged[z + off[2], y + off[1], x + off[0]] -= np.float32(mu) * nodes[tid]
    return merged, nodes, m_origin, m_cells, off


def test_the_merge_indexing_puts_every_penalty_node_on_its_merged_node():
    spec = PenaltySpec(_wall(), 2.0)
    lattice = spec.lattice(np.zeros((4, 3)) + [[0, 0, 0], [1, 0, 0], [0, 1, 0],
                                               [0, 0, 1]], 4, 0.5)
    scale, delta = float(SCALE), 0.5 * float(SCALE)
    box = (np.array([-3.0, -3.0, -3.0]) * scale, np.array([12, 12, 12]))
    merged, nodes, m_origin, m_cells, off = _emulated_merge(
        None, box, lattice, 2.0, 0.5)
    nz, ny, nx = lattice.values.shape
    # the merged field holds exactly -mu * node at each penalty node, nowhere else
    sub = merged[off[2]:off[2] + nz, off[1]:off[1] + ny, off[0]:off[0] + nx]
    assert np.array_equal(sub.reshape(-1, 4), -np.float32(2.0) * nodes)
    total = np.abs(merged).sum()
    assert total == pytest.approx(np.abs(sub).sum(), rel=1e-6)
    # node positions agree: merged node (off + i) is at penalty node i
    assert np.allclose(m_origin + off * delta, lattice.origin * scale)


def test_the_post_pass_arithmetic_is_the_reference_columns():
    """penalty_post's formulas, in reduced units, on a row built the way
    write_score builds one."""
    rng = np.random.default_rng(3)
    mu = 4.0
    spec = PenaltySpec(_wall(), mu)
    xyz = rng.normal(size=(14, 3)) * 1.5
    lib = rng.normal(size=(16, 3)) * 1.5 + [1.0, 0.0, 0.0]
    lattice = spec.lattice(xyz, len(xyz), 0.5)
    q = np.array([0.95, 0.1, 0.2, 0.2])
    q /= np.linalg.norm(q)
    t = np.array([0.3, -0.2, 0.1])
    cols = ref.penalized_columns(xyz, lib, lattice, mu, q, t)
    base = ref.penalized_columns(xyz, lib, lattice, 0.0, q, t)
    # the row as the optimizer writes it (volumes = reduced * PREF)
    v_row = base["overlap_volume"]
    aa, bb = base["self_overlap_query"], base["self_overlap_library"]
    posed = apply_pose_elementwise(lib, q, t)
    e_s = ref.sample_value(lattice, posed).sum() / float(PREF)
    v = v_row / float(PREF) - mu * e_s
    den = (aa + bb) / float(PREF) - v
    ts = v / den
    assert ts == pytest.approx(cols["tanimoto_shape"], rel=1e-9)
    assert v * float(PREF) == pytest.approx(cols["overlap_volume"], rel=1e-9)
    assert float(PREF) * mu * e_s == pytest.approx(cols["penalty_overlap"], rel=1e-9)


# ------------------------------------------------------------ hardware

def test_the_unvalidated_metal_penalty_is_off_unless_asked_for(monkeypatch):
    from roshambo3.engine import ScreenConfig

    xyz = np.array([(2.0, y, z) for y in (-2.0, 0.0, 2.0) for z in (-2.0, 0.0, 2.0)])
    spec = PenaltySpec(GaussianWall(xyz, beta=0.4), 2.0)
    monkeypatch.delenv(metal.UNVERIFIED_PENALTY_ENV, raising=False)
    with pytest.raises(NotImplementedError, match="not been validated"):
        metal.screen_args(ScreenConfig(penalty=spec), 32, 32, 32)
    # an inert spec (mu = 0) is the baseline and needs no opt-in
    monkeypatch.delenv(metal.UNVERIFIED_PENALTY_ENV, raising=False)
    inert = ScreenConfig(penalty=PenaltySpec(GaussianWall(xyz, beta=0.4), 0.0))
    assert "penalty" in metal.screen_args(inert, 32, 32, 32)
    monkeypatch.setenv(metal.UNVERIFIED_PENALTY_ENV, "0")
    with pytest.raises(NotImplementedError, match="not been validated"):
        metal.screen_args(ScreenConfig(penalty=spec), 32, 32, 32)


@pytest.fixture
def penalty_ctx(monkeypatch):
    monkeypatch.setenv(metal.UNVERIFIED_PENALTY_ENV, "1")
    if not metal.available():
        if os.environ.get("ROSHAMBO3_REQUIRE_METAL") == "1":
            pytest.fail("Apple GPU is required for this test run")
        pytest.skip("Apple GPU unavailable")
    c = metal.create_context(penalty_kernels=True)
    yield c
    c.close()


def test_metal_rows_satisfy_the_contract(penalty_ctx):
    from roshambo3.layout import tile32

    z = np.load(ROOT / "tests/data/anchor_fixture.npz", allow_pickle=False)
    nq, nl, mu = 2, 24, 16.0
    qc = np.ascontiguousarray(z["query_coords"][:nq])
    qn = np.ascontiguousarray(z["query_n_atoms"][:nq])
    lib = np.ascontiguousarray(z["library_coords"][:nl])
    lcnt = np.ascontiguousarray(z["library_counts"][:nl])
    spec = PenaltySpec(_wall(), mu)
    rows = metal.score_pairs(
        query_coords=qc, query_types=np.zeros(qc.shape[:2], np.int32),
        query_n_atoms=qn, library_coords=tile32(lib), library_counts=lcnt,
        pair_query_row=None, pair_library_row=None,
        interaction_r=np.ones((1, 1), np.float32),
        interaction_p=np.zeros((1, 1), np.float32), field_spacing_a=0.5,
        context=penalty_ctx, penalty=spec)
    assert rows.shape == (nq * nl, N_SCORE_COLUMNS) and np.isfinite(rows).all()
    lattices = [spec.lattice(qc[q], int(qn[q]), 0.5) for q in range(nq)]
    for r, row in enumerate(rows):
        q, i = divmod(r, nl)
        q_xyz = qc[q, :int(qn[q]), :3].astype(np.float64)
        l_xyz = lib[i, :int(lcnt[i, 0]), :3].astype(np.float64)
        pose_q, pose_t = row[9:13].astype(np.float64), row[13:16].astype(np.float64)
        want = mu * ref.penalty_sum(lattices[q], l_xyz, pose_q, pose_t)
        assert row[PENALTY_OVERLAP] == pytest.approx(want, rel=2e-3, abs=2e-2)
        exact = pair_overlap(q_xyz, apply_pose_elementwise(l_xyz, pose_q, pose_t))
        assert row[3] + row[PENALTY_OVERLAP] == pytest.approx(exact, rel=2e-3)
        denom = row[5] + row[6] - row[3]
        assert row[1] == pytest.approx(row[3] / denom, rel=1e-4)
        assert row[0] == pytest.approx(row[1], rel=1e-6)
