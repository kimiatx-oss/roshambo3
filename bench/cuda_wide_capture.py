#!/usr/bin/env python3
"""A wide CUDA capture, and its comparison, for a bit-level look across builds.

NUMERICS_POLICY section 4j declares that CUDA field search with color at the
pose differs from `main` in the last bits. This is the grid that measured it, as
a tool: run `capture` once under each build, then `compare` the two files.

It imports nothing a later change added, so `capture` runs unchanged against a
build of `main` or of any intermediate commit. Grid: atom counts 8 and 14, start
modes 1 and 2, steps 25 and 100; for each, the shape-only analytic and field
searches and the four color paths (analytic and field, at the pose and in the
gradient), 4,096 pairs per cell. The GPU lock is held. Install and verify the
build under test first (`get_build_info().cuda_src_sha256`); the file records it.

    python bench/cuda_wide_capture.py capture OUT.npz
    python bench/cuda_wide_capture.py compare A.npz B.npz
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

ROWS = 4096


def panel(nat, nf, seed, rows=ROWS):
    rng = np.random.default_rng(seed)
    q = np.zeros((rows, nat + nf, 4), np.float32)
    b = np.zeros_like(q)
    q[:, :nat, :3] = rng.normal(0, 1.3, (rows, nat, 3))
    b[:, :nat, :3] = rng.normal(0, 1.1, (rows, nat, 3))
    if nf:
        q[:, nat:, :3] = rng.normal(0, 1.3, (rows, nf, 3))
        b[:, nat:, :3] = rng.normal(0, 1.1, (rows, nf, 3))
    q[:, :, 3] = b[:, :, 3] = 1
    d = dict(query_coords=q, library_coords=b,
             query_n_atoms=np.full(rows, nat, np.int32),
             library_counts=(np.tile([nat, 2, 1], (rows, 1)) if nf
                             else np.full((rows, 1), nat)).astype(np.uint8),
             pair_query_row=np.arange(rows, dtype=np.int32),
             pair_library_row=np.arange(rows, dtype=np.int32))
    if nf:
        d["query_types"] = np.tile(np.array([0] * nat + [1, 1, 2], np.int32),
                                   (rows, 1))
    return d


def capture(out_path):
    from bench.gpu_lock import GpuLock, resolve_device
    device = resolve_device(visible_index=0)          # before any CUDA context
    from bench.numerics_cuda_winners import gpu_inputs
    from roshambo3 import get_build_info
    from roshambo3.backend import cuda
    from roshambo3.backend.spec import ColorPlacement, PoseSearch
    r = np.zeros((3, 3), np.float32)
    p = np.zeros((3, 3), np.float32)
    r[1, 1] = r[2, 2] = p[1, 1] = p[2, 2] = 1.0       # canonical, for FIELD
    rg = np.zeros((3, 3), np.float32)
    pg = np.zeros((3, 3), np.float32)
    rg[1:, 1:] = [[0.8, 1.3], [1.3, 0.7]]             # general, for ANALYTIC
    pg[1:, 1:] = [[1.0, 0.6], [0.6, 0.9]]
    out = {"__cuda_src_sha256__": np.array(get_build_info().cuda_src_sha256)}
    with GpuLock("cuda-wide-capture", device, blocking=True, timeout_s=3600):
        for nat, sm, steps in itertools.product((8, 14), (1, 2), (25, 100)):
            tag = f"n{nat}-sm{sm}-s{steps}"
            shape = gpu_inputs(panel(nat, 0, 71 + nat))
            for search in (PoseSearch.ANALYTIC, PoseSearch.FIELD):
                out[f"{tag}-shape-{search.name}"] = cuda.score_pairs(
                    **shape, pose_search=search, start_mode=sm, steps=steps)
            col = panel(nat, 3, 5150 + nat)
            for search, (rr, pp) in ((PoseSearch.ANALYTIC, (rg, pg)),
                                     (PoseSearch.FIELD, (r, p))):
                data = gpu_inputs(dict(col, interaction_r=rr, interaction_p=pp))
                for placement in (ColorPlacement.AT_POSE,
                                  ColorPlacement.IN_GRADIENT):
                    key = f"{tag}-color-{search.name}-{placement.name}"
                    out[key] = cuda.score_pairs(
                        **data, pose_search=search, color=True, mixing=0.5,
                        color_placement=placement, start_mode=sm, steps=steps,
                        library_color_offset=-1)
    np.savez(out_path, **out)
    print(f"saved {len(out) - 1} cells to {out_path}")


def compare(path_a, path_b):
    a, b = np.load(path_a), np.load(path_b)
    print(f"A cuda source {a['__cuda_src_sha256__']}   "
          f"B cuda source {b['__cuda_src_sha256__']}")
    print(f"{'cell':44s} {'rows that differ':>16s}  columns")
    for key in a.files:
        if key.startswith("__"):
            continue
        x, y = a[key], b[key]
        if x.shape[1] != y.shape[1]:   # B has the later penalty column: it must be 0
            assert not y[:, x.shape[1]:].any(), key
            y = y[:, :x.shape[1]]
        diff = x.view(np.uint32) != y.view(np.uint32)
        rows = int(diff.any(axis=1).sum())
        cols = [int(c) for c in np.flatnonzero(diff.any(axis=0))]
        print(f"{key:44s} {rows:16d}  {cols if rows else ''}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "capture":
        capture(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
