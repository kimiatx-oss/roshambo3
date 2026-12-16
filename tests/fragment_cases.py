"""A small query fragment against a larger library molecule, for pose recovery.

This is the case the Tversky was asked for: a ref-weighted similarity (X=1, so
the score is C/A, the fraction of the QUERY covered) with a small fragment, where
the shape landscape is flat -- the fragment fits equally well in several places
-- and only a pharmacophore can say which placement is right.

Query    one 6-atom ring at the origin with a color feature at +1.8 A along x.
Library  two 6-atom rings at x = -d and x = +d, planar and along x (the
         prepared-frame convention the canonical flip starts assume), with a
         color feature beyond the +x ring ONLY. The correct alignment is the
         fragment on the +x ring: the library translated by -d, feature on
         feature. `d` is therefore also how far the library has to travel.

Two arms, because the symmetric one alone cannot separate "color decides" from
"shape happened to be right":

  symmetric    both library rings identical, so shape is degenerate by
               construction.
  adversarial  the featureless ring is the one matching the query ring's size,
               so the shape cue points at the WRONG ring. Building this needs a
               query that differs from the library, which is why an earlier
               experiment using one molecule as both could not: any asymmetry
               that breaks the degeneracy there also fixes the correct pose.

Success is judged by APPLYING THE REPORTED POSE to the library coordinates and
measuring where the posed library feature lands, not by any score column, so it
does not depend on the arithmetic of the mode under test. The pose convention is
validated first, per pair: the reported overlap must equal the overlap of the
posed coordinates. (On the analytic CUDA path the query is the one on the 2^-8 A
wire grid, which moves that overlap by ~7e-4 relative; the check allows for it
and a convention error would be orders of magnitude larger.)

What is NOT claimed: that this is a real fragment. It is a planar two-ring toy
with one feature type, jittered by 0.04 A. It establishes that the mechanism
works and where it stops (see `separation`), not how often a real fragment is
placed correctly.
"""
from __future__ import annotations

import math

import numpy as np

#: A posed library feature within this distance of the query feature is a hit.
NEAR_A = 0.6

#: Relative disagreement allowed between the reported overlap and the overlap of
#: the posed coordinates. Observed: ~1e-6 on CPU and CUDA field, ~7e-4 on CUDA
#: analytic (wire-grid query). A pose convention error would be O(1).
CONVENTION_REL_TOL = 2e-3

QUERY_RING_RADIUS = 1.40
FEATURE_OFFSET = 1.8


def ring(center_x: float, radius: float) -> np.ndarray:
    a = np.arange(6) * (math.pi / 3.0)
    return np.stack([center_x + radius * np.cos(a), radius * np.sin(a),
                     np.zeros(6)], axis=1)


def build(arm: str, n: int = 32, seed: int = 11, separation: float = 2.5,
          jitter: float = 0.04):
    """One query and `n` jittered library variants.

    Returns ``(arrays, query_feature, library, query_ring_radius)`` where
    ``arrays`` are the keyword arguments every backend's ``score_pairs`` takes
    (the library untiled, as the CPU wants it; GPU backends tile it).
    """
    if arm not in ("symmetric", "adversarial"):
        raise ValueError(arm)
    rng = np.random.default_rng(seed)
    r_neg, r_pos = ((1.40, 1.40) if arm == "symmetric"
                    else (QUERY_RING_RADIUS, QUERY_RING_RADIUS - 0.25))
    q = np.zeros((1, 7, 4), np.float32)
    q[0, :6, :3] = ring(0.0, QUERY_RING_RADIUS)
    q[0, 6, :3] = [FEATURE_OFFSET, 0.0, 0.0]
    q[0, :, 3] = 1
    lib = np.zeros((n, 13, 4), np.float32)
    for i in range(n):
        atoms = np.vstack([ring(-separation, r_neg), ring(+separation, r_pos)])
        lib[i, :12, :3] = atoms + rng.normal(0, jitter, atoms.shape)
        lib[i, 12, :3] = (np.array([separation + FEATURE_OFFSET, 0.0, 0.0])
                          + rng.normal(0, jitter, 3))
        lib[i, :, 3] = 1
    r = np.array([[0, 0], [0, 1.0]], np.float32)   # canonical: diag r = diag p = 1
    arrays = dict(
        query_coords=q,
        query_types=np.array([[0] * 6 + [1]], np.int32),
        query_n_atoms=np.array([6], np.int32),
        library_coords=lib,
        library_counts=np.tile(np.array([12, 1], np.uint8), (n, 1)),
        pair_query_row=np.zeros(n, np.int32),
        pair_library_row=np.arange(n, dtype=np.int32),
        interaction_r=r, interaction_p=r.copy())
    return arrays, np.array([FEATURE_OFFSET, 0.0, 0.0]), lib, QUERY_RING_RADIUS


def feature_errors(rows, query_feature, library, query_ring_radius):
    """Per pair: distance from the query feature to the posed library feature,
    and the relative convention error that says whether that distance means
    anything."""
    from roshambo3.reference.color import apply_pose_elementwise
    from roshambo3.reference.overlap import pair_overlap
    query_atoms = ring(0.0, query_ring_radius)
    dist, conv = [], []
    for i, row in enumerate(rows):
        quat = row[9:13].astype(np.float64)
        trans = row[13:16].astype(np.float64)
        posed = apply_pose_elementwise(
            library[i, :13, :3].astype(np.float64), quat, trans)
        start = row[16:20].astype(np.float64)
        if not np.allclose(start, [1, 0, 0, 0], atol=1e-6):
            # CUDA analytic reports the start rotation separately from the pose.
            posed = apply_pose_elementwise(posed, start, np.zeros(3))
        dist.append(float(np.linalg.norm(posed[12] - query_feature)))
        overlap = float(row[3])
        conv.append(abs(pair_overlap(query_atoms, posed[:12]) - overlap)
                    / max(overlap, 1e-12))
    return np.array(dist), np.array(conv)


def recovered_fraction(dist) -> float:
    return float((np.asarray(dist) < NEAR_A).mean())
