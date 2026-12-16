"""The penalty field in float64: the oracle for every backend's penalty term.

``doc/PENALTY_FIELD.md`` says what a penalty *means*; this module is its
executable half. It is written to be read, not to be fast, and it shares no code
with any backend: a lattice is sampled here by the direct trilinear formula in
float64, the pose is applied by ``reference.color.apply_pose_elementwise``, and
the shape and color columns come from ``reference.color.score_columns``.

What is pinned here:

* **The penalty a pose receives is the trilinear interpolant of the lattice
  values**, summed over the library atoms at the posed coordinates. Outside the
  node box it is exactly zero. A producer's own formula never enters scoring:
  the lattice is the definition.
* **The gradient channels are interpolated independently of the values**, the
  same way the query shape field interpolates its stored gradient. They are
  therefore the derivative of the interpolated *value* only up to a grid error,
  which :func:`value_gradient_mismatch` measures rather than hides.
* **The penalized shape channel**::

      V'_AB = V_AB - mu * E,        E = sum_j W(x_j)
      T'    = V'_AB / (V_AA + V_BB - V'_AB)         (guarded like every Tanimoto)

  (Written for the Tanimoto, the default. ``penalized_columns`` takes
  ``similarity`` / ``tversky_weight`` and divides ``V'_AB`` as that similarity
  does; under a Tversky the denominator does not contain ``V'_AB`` and ``T'`` is
  not bounded below by -1.)

  ``V_AA`` and ``V_BB`` are untouched. Column 1 and column 3 report ``T'`` and
  ``V'_AB``; the subtracted volume ``mu * E`` is reported as ``penalty_overlap``.
  Column 0 stays ``(1 - mixing) * col1 + mixing * col2``, so a shape-only run
  keeps ``col0 == col1`` and at ``mixing = 1`` the penalty has no effect.
* ``mu = 0`` (or no lattice) is the baseline, exactly.
"""

from __future__ import annotations

import numpy as np

from ..penalty import PenaltyLattice
from .. import similarity as _sim
from .color import (apply_pose_elementwise, guarded_tanimoto,
                    pose_gradient_numerical, score_columns)
from .overlap import quaternion_matrix


def _cell(lattice: PenaltyLattice, points: np.ndarray):
    """Cell indices, fractions and an in-box mask for ``points`` ``[m, 3]``."""
    nx, ny, nz = lattice.shape_xyz
    u = (points - lattice.origin) / lattice.spacing
    n = np.array([nx, ny, nz], dtype=np.float64)
    # The box is half open: the last node plane is outside, as in every backend
    # (cell index >= cells), so the penalty there is zero.
    inside = ((u >= 0.0) & (u < n - 1.0)).all(axis=1)
    i = np.clip(np.floor(u).astype(np.int64), 0, (n - 2).astype(np.int64))
    f = np.clip(u - i, 0.0, 1.0)
    return i, f, inside


def _trilinear(field: np.ndarray, i: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Trilinear blend of ``field[iz, iy, ix, ...]`` at cells ``i`` ``[m, 3]``
    (x, y, z order) with fractions ``f``."""
    ix, iy, iz = i[:, 0], i[:, 1], i[:, 2]
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    extra = field.ndim - 3
    shape = (-1,) + (1,) * extra
    fx, fy, fz = (a.reshape(shape) for a in (fx, fy, fz))
    out = 0.0
    for dz, wz in ((0, 1.0 - fz), (1, fz)):
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                out = out + (wz * wy * wx
                             * field[iz + dz, iy + dy, ix + dx].astype(np.float64))
    return out


def sample_value(lattice: PenaltyLattice, points) -> np.ndarray:
    """Interpolated ``W`` at ``points`` ``[m, 3]``; zero outside the node box."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    i, f, inside = _cell(lattice, p)
    out = _trilinear(lattice.values, i, f)
    return np.where(inside, out, 0.0)


def sample_gradient(lattice: PenaltyLattice, points) -> np.ndarray:
    """Interpolated stored ``grad W`` at ``points`` ``[m, 3]``; zero outside."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    i, f, inside = _cell(lattice, p)
    out = _trilinear(lattice.gradients, i, f)
    return np.where(inside[:, None], out, 0.0)


def penalty_sum(lattice: PenaltyLattice, library_xyz, pose_quat,
                pose_translation) -> float:
    """``E = sum_j W(x_j)`` over the library atoms at the pose, in cubic
    Angstrom (the pose applies to the library molecule)."""
    posed = apply_pose_elementwise(library_xyz, pose_quat, pose_translation)
    if posed.size == 0:
        return 0.0
    return float(sample_value(lattice, posed).sum())


def penalty_pose_gradient(lattice: PenaltyLattice, library_xyz, pose_quat,
                          pose_translation, mu: float = 1.0) -> np.ndarray:
    """Analytic ascent gradient of ``mu * E`` in the pose, six components.

    Components 0..2 are the derivative along a space-frame axis-angle
    increment on top of the current rotation, 3..5 the derivative in the
    translation: the same coordinates as
    :func:`reference.color.pose_gradient_numerical`. Built from the lattice's
    stored gradient channel, so it equals the central difference of
    ``mu * E`` only up to :func:`value_gradient_mismatch`.

    With ``x_j = R b_j + t`` and ``g_j = grad W(x_j)``: ``dE/dt = sum g_j`` and
    ``dE/d omega = sum (R b_j) x g_j``.
    """
    b = np.asarray(library_xyz, dtype=np.float64).reshape(-1, 3)
    rotation = quaternion_matrix(np.asarray(pose_quat, dtype=np.float64))
    lever = b @ rotation.T
    posed = lever + np.asarray(pose_translation, dtype=np.float64)
    g = sample_gradient(lattice, posed)
    out = np.zeros(6)
    out[:3] = np.cross(lever, g).sum(0)
    out[3:] = g.sum(0)
    return float(mu) * out


def penalty_pose_gradient_numerical(lattice: PenaltyLattice, library_xyz,
                                    pose_quat, pose_translation,
                                    mu: float = 1.0, h: float = 1e-4) -> np.ndarray:
    """Central-difference pose gradient of ``mu * E`` (the interpolated value)."""
    def value(q, t):
        return float(mu) * penalty_sum(lattice, library_xyz, q, t)

    return pose_gradient_numerical(value, pose_quat, pose_translation, h)


def value_gradient_mismatch(lattice: PenaltyLattice, library_xyz, pose_quat,
                            pose_translation, h: float = 1e-4) -> float:
    """Relative gap between the stored-gradient pose gradient and the
    central difference of the interpolated value, at one pose.

    Zero would mean the stored gradient is exactly the derivative of the
    interpolant. It is not, and need not be: it is a grid error that shrinks
    with spacing, and this is how a test (or a user choosing a spacing) sees it.
    """
    analytic = penalty_pose_gradient(lattice, library_xyz, pose_quat,
                                     pose_translation)
    numeric = penalty_pose_gradient_numerical(lattice, library_xyz, pose_quat,
                                              pose_translation, h=h)
    scale = max(float(np.linalg.norm(numeric)), 1e-300)
    return float(np.linalg.norm(analytic - numeric) / scale)


def penalized_columns(query_shape, library_shape, lattice, mu: float,
                      pose_quat, pose_translation, *,
                      query_color=None, query_types=None,
                      library_color=None, library_types=None,
                      interaction_r=None, interaction_p=None,
                      mixing: float = 0.0, similarity: str = "tanimoto",
                      tversky_weight=None) -> dict:
    """The score columns with the shape channel penalized, at a fixed pose.

    Returns the dict :func:`reference.color.score_columns` returns, with
    ``tanimoto_shape`` and ``overlap_volume`` replaced by ``T'`` and ``V'_AB``,
    ``tanimoto_combination`` rebuilt from the penalized shape Tanimoto, and one
    extra key, ``penalty_overlap`` = ``mu * E``. Without color arguments this is
    the shape-only run. ``mu = 0`` or ``lattice is None`` returns the baseline
    with ``penalty_overlap = 0.0``.

    ``similarity`` / ``tversky_weight`` choose the reported ratio exactly as in
    :func:`reference.color.score_columns`. The penalty is a subtraction from the
    CROSS overlap, ``V'_AB = V_AB - mu*E``, and the self-overlaps are untouched,
    so the Tanimoto sees it twice (``V'/(A+B-V')``: smaller numerator, larger
    denominator) and a Tversky once (``V'/(X*A + (1-X)*B)``). ``mu`` therefore
    does not mean the same thing under the two; see doc/PENALTY_FIELD.md.
    """
    mu = float(mu)
    if not (np.isfinite(mu) and mu >= 0.0):
        raise ValueError(f"mu must be finite and non-negative, got {mu}")
    empty = np.zeros((0, 3))
    none = np.zeros(0, np.int64)
    one = np.zeros((1, 1))
    base = score_columns(
        query_shape, library_shape,
        empty if query_color is None else query_color,
        none if query_types is None else query_types,
        empty if library_color is None else library_color,
        none if library_types is None else library_types,
        one if interaction_r is None else interaction_r,
        one if interaction_p is None else interaction_p,
        float(mixing), pose_quat, pose_translation,
        similarity=similarity, tversky_weight=tversky_weight)
    if lattice is None or mu == 0.0:
        return {**base, "penalty_overlap": 0.0}
    volume = mu * penalty_sum(lattice, library_shape, pose_quat,
                              pose_translation)
    v_ab = base["overlap_volume"] - volume
    if similarity == _sim.TANIMOTO:
        t_shape = guarded_tanimoto(v_ab, base["self_overlap_query"],
                                   base["self_overlap_library"])
    else:
        t_shape = _sim.evaluate(
            v_ab, base["self_overlap_query"], base["self_overlap_library"],
            _sim.coefficients(similarity, tversky_weight))
    m = float(mixing)
    return {
        **base,
        "tanimoto_shape": t_shape,
        "tanimoto_combination": (1.0 - m) * t_shape + m * base["tanimoto_color"],
        "overlap_volume": v_ab,
        "penalty_overlap": volume,
    }
