"""Penalty fields: a repulsive term for the shape channel, carried on a lattice.

A penalty field is a non-negative function ``W(x)`` of position in the query's
prepared frame, in cubic Angstrom per library atom. Scoring subtracts
``mu * sum_j W(x_j)`` from the shape overlap of a pose, summed over the library
molecule's atoms ``x_j``::

    V'_AB = V_AB - mu * sum_j W(x_j)
    T'    = V'_AB / (V_AA + V_BB - V'_AB)

``doc/PENALTY_FIELD.md`` is the contract (sign, units, frame, boundary,
modes). This module holds the pieces a caller touches:

* :class:`PenaltyLattice` -- ``W`` and its gradient sampled on a regular
  lattice. **The lattice is the definition**: whatever function produced it,
  the penalty a pose receives is the trilinear interpolant of these nodes.
  That is what lets a producer be anything with an analytic gradient (a sum of
  Gaussians, a hinge on distance to a surface), not just a sum over atom pairs.
* :class:`PenaltyField` -- anything that can *render* a lattice for a region and
  spacing. Rendering is on demand because the screening engine uses a different
  field spacing per library bucket (``engine.config.FIELD_SPACING_BY_WIDTH``),
  so one pre-rendered lattice cannot serve a whole screen.
* :class:`GaussianWall` -- a producer: negatively weighted Gaussians centered on
  receptor atoms, with an analytic value and gradient.

Gradients are produced analytically and stored beside the values, never taken
by differencing the lattice, for the reason the query shape field stores its
gradient too (``backend/_cpu_src/field.hpp``).

Everything here is in Angstrom and in the query's prepared frame; the engine
converts to its reduced frame when it merges a lattice into the query field.
"""

from __future__ import annotations

import hashlib
import math
import threading
import warnings
from typing import Optional, Protocol, runtime_checkable

import numpy as np

#: Contributions below this (cubic Angstrom per atom) are dropped when a
#: Gaussian is scattered onto a lattice, which bounds each source's footprint.
DEFAULT_TRUNCATION = 1e-6


#: The native shape prefactor and coordinate scale (``score_layout``/``kernel.hpp``
#: and ``backend/metal.py`` use the same literals): a lattice node is stored as
#: ``W / SHAPE_PREFACTOR`` and ``grad W / (SHAPE_PREFACTOR * COORD_SCALE)``.
_SHAPE_PREFACTOR = 20.5795288
_COORD_SCALE = 0.77687365

#: Largest magnitude a merged half-precision search node may hold. A merge that
#: would pass it is refused rather than rounded to infinity (CUDA's field is
#: half precision; the CPU falls back to float32 instead).
HALF_FIELD_LIMIT = 32752.0

#: The same bound for the float32 field the CPU searches. Far looser: nothing
#: there overflows until ~3e38. What it protects is the meaning of a score. Past
#: this the penalty swamps the overlap by many orders of magnitude, every row is
#: a huge negative number whose digits say nothing, and a ratio can round to a
#: value a marker was once confused with. No wall anyone would calibrate is
#: within a factor of a thousand of it (a hinge-wall clash is a few hundred).
FLOAT_FIELD_LIMIT = 1.0e9

#: Field spacings the engine uses across library buckets
#: (``engine.config.FIELD_SPACING_BY_WIDTH``); sizes the lattice cache.
SPACINGS_IN_USE = 4

#: Margin around the query box assumed when checking that a lattice can be
#: merged (the engine's own field padding is of this order), and the node count
#: past which a merged field is refused.
REACH_PAD_A = 16.0
MAX_MERGED_NODES = 1 << 27


class PenaltyLattice:
    """``W`` and ``grad W`` at the nodes of a regular lattice.

    ``values`` is ``float32 [nz, ny, nx]`` in cubic Angstrom per library atom;
    ``gradients`` is ``float32 [nz, ny, nx, 3]`` holding ``dW/dx, dW/dy, dW/dz``
    in cubic Angstrom per Angstrom. Node ``(ix, iy, iz)`` sits at
    ``origin + spacing * (ix, iy, iz)``. Outside the node box the penalty is
    exactly zero on every backend, so a lattice meant to wall off protein must
    taper to zero at its edge (``GaussianWall`` does).

    Immutable by construction: the arrays are read-only and ``digest`` names the
    exact content, which is what caches and prepared handles key on.
    """

    __slots__ = ("origin", "spacing", "values", "gradients", "digest", "peak")

    def __init__(self, origin, spacing: float, values, gradients):
        origin = np.array(origin, dtype=np.float64).reshape(-1)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("origin must be three finite coordinates")
        spacing = float(spacing)
        if not (math.isfinite(spacing) and spacing > 0.0):
            raise ValueError(f"spacing must be positive and finite, got {spacing}")
        values = np.array(values, dtype=np.float32)
        gradients = np.array(gradients, dtype=np.float32)
        if values.ndim != 3 or min(values.shape) < 2:
            raise ValueError("values must be [nz, ny, nx] with at least two "
                             f"nodes per axis, got {values.shape}")
        if gradients.shape != values.shape + (3,):
            raise ValueError(f"gradients must be {values.shape + (3,)}, "
                             f"got {gradients.shape}")
        if not (np.isfinite(values).all() and np.isfinite(gradients).all()):
            raise ValueError("penalty lattice values and gradients must be finite")
        if (values < 0.0).any():
            raise ValueError(
                "penalty values must be non-negative: the sign lives in the "
                "subtraction (mu >= 0), so a negative node would be a reward")
        values.setflags(write=False)
        gradients.setflags(write=False)
        origin.setflags(write=False)
        digest = hashlib.sha256()
        digest.update(origin.tobytes())
        digest.update(np.float64(spacing).tobytes())
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
        digest.update(gradients.tobytes())
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "spacing", spacing)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "gradients", gradients)
        object.__setattr__(self, "digest", digest.hexdigest())
        # Largest stored node magnitude (value or gradient component) in the
        # reduced frame, before mu: what a half-precision merge must hold.
        object.__setattr__(self, "peak", float(max(
            float(values.max()) / _SHAPE_PREFACTOR,
            float(np.abs(gradients).max()) / (_SHAPE_PREFACTOR * _COORD_SCALE))))

    def __setattr__(self, name, value):
        raise AttributeError("PenaltyLattice is immutable")

    @property
    def shape_xyz(self) -> tuple[int, int, int]:
        """Node counts ``(nx, ny, nz)``."""
        nz, ny, nx = self.values.shape
        return nx, ny, nz

    @property
    def upper(self) -> np.ndarray:
        """Coordinates of the last node on each axis."""
        nx, ny, nz = self.shape_xyz
        return self.origin + self.spacing * np.array([nx - 1, ny - 1, nz - 1.0])

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Node coordinates along x, y, z."""
        nx, ny, nz = self.shape_xyz
        return tuple(self.origin[k] + self.spacing * np.arange(n)
                     for k, n in enumerate((nx, ny, nz)))

    def boundary_max(self) -> float:
        """Largest penalty value on the outermost nodes (zero when tapered)."""
        v = self.values
        faces = (v[0], v[-1], v[:, 0], v[:, -1], v[:, :, 0], v[:, :, -1])
        return float(max(float(f.max()) for f in faces))

    def __repr__(self) -> str:
        nx, ny, nz = self.shape_xyz
        return (f"PenaltyLattice({nx}x{ny}x{nz} nodes, spacing {self.spacing} A, "
                f"digest {self.digest[:12]})")


@runtime_checkable
class PenaltyField(Protocol):
    """Anything that renders a :class:`PenaltyLattice` on demand.

    ``identity`` names the field's content and placement (a hash), so a cache
    or prepared handle can tell two fields apart without rendering them.
    """

    @property
    def identity(self) -> str: ...

    def render(self, box_lo, box_hi, spacing_a: float) -> PenaltyLattice:
        """Render a lattice covering the query box ``[box_lo, box_hi]``
        (Angstrom, prepared frame) plus the field's own margin."""
        ...


def apply_rigid(xyz, rotation, translation) -> np.ndarray:
    """Place coordinates in another frame: ``xyz @ R.T + t``.

    The explicit way to carry a receptor into a query's prepared frame. Keep the
    ``(rotation, translation)`` you pass; a receptor placed by a transform that
    was not recorded cannot be returned to its own frame.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.allclose(
            rotation @ rotation.T, np.eye(3), atol=1e-9):
        raise ValueError("rotation must be a proper 3x3 orthogonal matrix")
    if np.linalg.det(rotation) < 0.0:
        raise ValueError("rotation must not be a reflection")
    return (np.asarray(xyz, dtype=np.float64) @ rotation.T
            + np.asarray(translation, dtype=np.float64))


def _smoothstep(u: np.ndarray) -> np.ndarray:
    return u * u * (3.0 - 2.0 * u)


def _smoothstep_slope(u: np.ndarray) -> np.ndarray:
    return 6.0 * u * (1.0 - u)


def _apply_taper(value, grad, axes, lo, hi, taper_a):
    """Multiply a rendered lattice by a window that is exactly zero on its edge
    nodes and 1 farther than ``taper_a`` from every edge, carrying the product
    rule into the gradient. ``value`` and ``grad`` are modified in place;
    ``axes`` are the node coordinates along x, y, z and ``lo``/``hi`` the box the
    window is measured from."""
    s, ds = [], []
    for k in range(3):
        from_lo = axes[k] - lo[k]
        from_hi = hi[k] - axes[k]
        d = np.minimum(from_lo, from_hi)
        u = np.clip(d / taper_a, 0.0, 1.0)
        slope = np.where((u > 0.0) & (u < 1.0),
                         _smoothstep_slope(u) / taper_a, 0.0)
        # d(distance to the nearer edge)/dx is +1 on the low side and -1 on the
        # high side.
        slope = np.where(from_lo <= from_hi, slope, -slope)
        s.append(_smoothstep(u))
        ds.append(slope)
    sx, sy, sz = s
    window3 = sz[:, None, None] * sy[None, :, None] * sx[None, None, :]
    grad *= window3[..., None]
    grad[..., 0] += value * (ds[0][None, None, :] * sy[None, :, None]
                             * sz[:, None, None])
    grad[..., 1] += value * (sx[None, None, :] * ds[1][None, :, None]
                             * sz[:, None, None])
    grad[..., 2] += value * (sx[None, None, :] * sy[None, :, None]
                             * ds[2][:, None, None])
    value *= window3


class _Sealed:
    """Producers are immutable once built: their ``identity`` is computed in
    ``__init__`` and is what lattice and prepared-field caches key on, so an
    attribute changed afterwards would leave a stale lattice in use under the
    old name. Arrays are copied and made read-only; assignment is refused."""

    def __setattr__(self, name, value):
        if self.__dict__.get("_sealed", False):
            raise AttributeError(
                f"{type(self).__name__} is immutable after construction "
                f"(cannot set {name!r}); build a new one")
        object.__setattr__(self, name, value)

    def _seal(self):
        for key, value in list(self.__dict__.items()):
            if isinstance(value, np.ndarray):
                value = np.array(value)
                value.flags.writeable = False
                object.__setattr__(self, key, value)
        frame = self.__dict__.get("frame")
        if frame is not None:
            sealed = []
            for part in frame:
                part = np.array(part)
                part.flags.writeable = False
                sealed.append(part)
            object.__setattr__(self, "frame", tuple(sealed))
        object.__setattr__(self, "_sealed", True)

    def __setstate__(self, state):
        # copy.deepcopy and pickle restore ``__dict__`` directly, and arrays come
        # back writable: seal again, or a copy could be edited under an unchanged
        # identity.
        self.__dict__.update(state)
        self._seal()


class GaussianWall(_Sealed):
    """``W(x) = sum_k w_k exp(-beta_k |x - c_k|^2)`` on receptor atoms ``c_k``.

    ``weights`` are in cubic Angstrom per library atom (scalar or per source),
    ``beta`` in inverse square Angstrom (scalar or per source). With
    ``beta = ALPHA / 2`` and ``w = PAIR_PREFACTOR`` (``reference.overlap``) a
    library atom's penalty is exactly its shape overlap with the receptor
    atoms, so ``mu = 1`` subtracts the receptor's overlap volume as if the
    receptor were a negative copy of the query density. A narrower ``beta``
    leaves ordinary contacts nearly alone and still repels clashes.

    ``render`` returns a lattice over the query box plus ``pad_a`` on every
    side (the wall exists only there: set ``pad_a`` for the largest library
    molecule you will screen, ``doc/PENALTY_FIELD.md`` section 8). A smooth window takes the field to exactly zero over the outer
    ``taper_a`` of that margin, so the edge nodes are zero: outside the lattice
    is zero on every backend, and a field that stopped abruptly inside protein
    would pull atoms through its edge. ``taper_a = 0`` disables the window.
    Sources farther than the truncation radius of a node contribute nothing to
    it (``truncation`` is the dropped magnitude).

    Placing the receptor in the query's frame is the caller's job
    (:func:`apply_rigid`); pass the transform as ``frame`` so it is part of
    ``identity``.
    """

    #: Largest lattice ``render`` will build, in nodes (16 bytes each on the host,
    #: and again in every merged query field). A box that would exceed it is
    #: almost always a spacing or margin in the wrong units.
    DEFAULT_MAX_NODES = 1 << 27

    def __init__(self, xyz, weights=1.0, beta=0.4, *, pad_a: float = 12.0,
                 taper_a: float = 4.0, truncation: float = DEFAULT_TRUNCATION,
                 frame: Optional[tuple] = None, max_nodes: Optional[int] = None):
        xyz = np.array(xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("xyz must be finite [n, 3] coordinates")
        n = xyz.shape[0]
        weights = np.broadcast_to(np.asarray(weights, dtype=np.float64), (n,)).copy()
        beta = np.broadcast_to(np.asarray(beta, dtype=np.float64), (n,)).copy()
        if not (np.isfinite(weights).all() and (weights >= 0.0).all()):
            raise ValueError("weights must be finite and non-negative")
        if not (np.isfinite(beta).all() and (beta > 0.0).all()):
            raise ValueError("beta must be finite and positive")
        pad_a, taper_a = float(pad_a), float(taper_a)
        if not (math.isfinite(pad_a) and pad_a > 0.0):
            raise ValueError("pad_a must be positive")
        if not (math.isfinite(taper_a) and 0.0 <= taper_a <= pad_a):
            raise ValueError("taper_a must lie in [0, pad_a]")
        if not (math.isfinite(truncation) and truncation > 0.0):
            raise ValueError("truncation must be positive")
        self.xyz, self.weights, self.beta = xyz, weights, beta
        self.pad_a, self.taper_a, self.truncation = pad_a, taper_a, float(truncation)
        self.max_nodes = int(self.DEFAULT_MAX_NODES if max_nodes is None
                             else max_nodes)
        if self.max_nodes < 8:
            raise ValueError("max_nodes must be at least 8")
        self.frame = None
        if frame is not None:
            rotation = np.asarray(frame[0], dtype=np.float64).reshape(3, 3)
            translation = np.asarray(frame[1], dtype=np.float64).reshape(3)
            self.frame = (rotation, translation)
        h = hashlib.sha256()
        for part in (xyz, weights, beta,
                     np.array([pad_a, taper_a, self.truncation])):
            h.update(np.ascontiguousarray(part).tobytes())
        if self.frame is not None:
            h.update(self.frame[0].tobytes())
            h.update(self.frame[1].tobytes())
        self._identity = h.hexdigest()
        self._seal()

    @classmethod
    def from_receptor(cls, receptor: "Receptor", frame, **kwargs) -> "GaussianWall":
        """The receptor's atoms carried into a frame ``(rotation, translation)``.
        Radii are not used: a Gaussian wall has one width, ``beta``."""
        rotation, translation = frame
        return cls(apply_rigid(receptor.xyz, rotation, translation),
                   frame=(rotation, translation), **kwargs)

    @property
    def identity(self) -> str:
        return self._identity

    # -- the exact function the lattice samples -----------------------------

    def value(self, points) -> np.ndarray:
        """``W`` at ``points`` ``[m, 3]``, summed over every source (no
        truncation, no taper): the analytic field a lattice approximates."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        d2 = ((p[:, None, :] - self.xyz[None, :, :]) ** 2).sum(-1)
        return (self.weights * np.exp(-self.beta * d2)).sum(-1)

    def gradient(self, points) -> np.ndarray:
        """``grad W`` at ``points`` ``[m, 3]``, analytic, no truncation or taper."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        delta = p[:, None, :] - self.xyz[None, :, :]
        e = self.weights * np.exp(-self.beta * (delta ** 2).sum(-1))
        return (-2.0 * (self.beta * e)[..., None] * delta).sum(1)

    # -- rendering ----------------------------------------------------------

    def render(self, box_lo, box_hi, spacing_a: float) -> PenaltyLattice:
        h = float(spacing_a)
        if not (math.isfinite(h) and h > 0.0):
            raise ValueError("spacing_a must be positive")
        box_lo = np.asarray(box_lo, dtype=np.float64).reshape(3)
        box_hi = np.asarray(box_hi, dtype=np.float64).reshape(3)
        if not (np.isfinite(box_lo).all() and np.isfinite(box_hi).all()
                and (box_hi >= box_lo).all()):
            raise ValueError("box_lo/box_hi must be finite with hi >= lo")
        lo = box_lo - self.pad_a
        hi = box_hi + self.pad_a
        counts = np.maximum(np.ceil((hi - lo) / h).astype(np.int64), 1) + 1
        nx, ny, nz = (int(c) for c in counts)
        if nx * ny * nz > self.max_nodes:
            raise MemoryError(
                f"a {nx} x {ny} x {nz} penalty lattice ({nx * ny * nz:,} nodes) "
                f"exceeds max_nodes={self.max_nodes:,}; check the spacing "
                f"({h} A) and the margin pad_a={self.pad_a} A, or raise max_nodes")
        axes = [lo[k] + h * np.arange(counts[k]) for k in range(3)]
        value = np.zeros((nz, ny, nx))
        grad = np.zeros((nz, ny, nx, 3))
        for c, w, b in zip(self.xyz, self.weights, self.beta):
            if w <= self.truncation:
                continue
            radius = math.sqrt(math.log(w / self.truncation) / b)
            window = []
            for k in range(3):
                i0 = max(int(math.floor((c[k] - radius - lo[k]) / h)), 0)
                i1 = min(int(math.ceil((c[k] + radius - lo[k]) / h)) + 1,
                         int(counts[k]))
                window.append((i0, i1))
            if any(i1 <= i0 for i0, i1 in window):
                continue
            dx = axes[0][window[0][0]:window[0][1]] - c[0]
            dy = axes[1][window[1][0]:window[1][1]] - c[1]
            dz = axes[2][window[2][0]:window[2][1]] - c[2]
            r2 = (dz[:, None, None] ** 2 + dy[None, :, None] ** 2
                  + dx[None, None, :] ** 2)
            e = np.where(r2 <= radius * radius, w * np.exp(-b * r2), 0.0)
            sl = (slice(*window[2]), slice(*window[1]), slice(*window[0]))
            value[sl] += e
            f = -2.0 * b * e
            grad[sl + (0,)] += f * dx[None, None, :]
            grad[sl + (1,)] += f * dy[None, :, None]
            grad[sl + (2,)] += f * dz[:, None, None]
        if self.taper_a > 0.0:
            _apply_taper(value, grad, axes, lo, hi, self.taper_a)
        return PenaltyLattice(lo, h, value, grad)


#: Bondi van der Waals radii in Angstrom by atomic number, for
#: :func:`load_receptor`. Elements not listed get ``DEFAULT_RADIUS``.
BONDI_RADII = {1: 1.10, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 11: 2.27, 12: 1.73,
               15: 1.80, 16: 1.80, 17: 1.75, 19: 2.75, 20: 2.31, 30: 1.39,
               34: 1.90, 35: 1.85, 53: 1.98}
DEFAULT_RADIUS = 1.70


class Receptor:
    """Receptor atoms and their van der Waals radii, in the frame they were given.

    The frame is the caller's: a docking or crystal frame, the one the query
    conformers were also in before they were prepared. A producer is built from a
    receptor *carried into a query's prepared frame*, one frame per query
    (:meth:`PenaltySpec.for_receptor`).
    """

    def __init__(self, xyz, radii=DEFAULT_RADIUS):
        xyz = np.array(xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("xyz must be finite [n, 3] coordinates")
        radii = np.broadcast_to(np.asarray(radii, dtype=np.float64),
                                (xyz.shape[0],)).copy()
        if not (np.isfinite(radii).all() and (radii > 0.0).all()):
            raise ValueError("radii must be finite and positive")
        self.xyz, self.radii = xyz, radii

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def __repr__(self) -> str:
        return f"Receptor({len(self)} atoms)"


def load_receptor(path, *, exclude_residues=("HOH", "WAT", "DOD"),
                  radii=None) -> Receptor:
    """Read heavy-atom coordinates and Bondi radii from a PDB (or SDF/MOL) file.

    Hydrogens are dropped, and so are residues named in ``exclude_residues``
    (waters by default; pass ``()`` to keep every heteroatom group). ``radii``
    overrides the table: a mapping from atomic number to Angstrom. Nothing is
    sanitized or bonded: only positions and elements are read, so a protein
    RDKit would refuse to sanitize still loads.
    """
    from rdkit import Chem

    path = str(path)
    if path.lower().endswith(".pdb"):
        mol = Chem.MolFromPDBFile(path, sanitize=False, removeHs=False,
                                  proximityBonding=False)
    elif path.lower().endswith((".sdf", ".mol")):
        mol = Chem.MolFromMolFile(path, sanitize=False, removeHs=False)
    else:
        raise ValueError(f"unrecognized receptor file type: {path}")
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"no 3D atoms could be read from {path}")
    table = dict(BONDI_RADII)
    if radii is not None:
        table.update({int(k): float(v) for k, v in dict(radii).items()})
    positions = mol.GetConformer().GetPositions()
    keep, rad = [], []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z <= 1:
            continue
        info = atom.GetPDBResidueInfo()
        if info is not None and info.GetResidueName().strip() in exclude_residues:
            continue
        keep.append(atom.GetIdx())
        rad.append(table.get(z, DEFAULT_RADIUS))
    if not keep:
        raise ValueError(f"{path} has no heavy atoms after exclusions")
    return Receptor(positions[keep], rad)


class HingeWall(_Sealed):
    """A hinge on the distance to the receptor's surface, squared.

    ``d(x)`` is the signed gap from ``x`` to the receptor's van der Waals
    surface, ``min_k(|x - c_k| - r_k)``: positive outside the atoms, negative
    inside. A library atom centered at gap ``probe_radius`` touches the receptor;
    the penetration is how far inside that it sits, less an allowed
    ``contact_tolerance``::

        p(x) = max(0, probe_radius - contact_tolerance - d(x))
        W(x) = weight * (p(x) / length)^2

    ``W`` is zero outside contact, so ordinary contacts and solvent exits cost
    nothing, and it grows without bound with penetration, so an atom buried deep
    in the receptor is still pushed out (a sum of Gaussians flattens there and
    does not). The gradient is analytic: ``-2 weight p / length^2 * grad d``,
    with ``grad d`` the unit vector from the nearest atom.

    ``smoothing`` > 0 replaces the minimum over atoms with a soft minimum of
    temperature ``smoothing`` Angstrom, ``-tau log sum_k exp(-d_k / tau)``, which
    removes the gradient kink where the nearest atom changes; it slightly
    over-counts penetration where atoms crowd. ``smoothing = 0`` is the hard
    minimum. Sources farther from a node than ``probe_radius - contact_tolerance +
    6 smoothing`` beyond their radius take no part in it. ``weight`` is in cubic
    Angstrom per library atom (``W`` is a volume penalty per atom), ``length`` in
    Angstrom.

    Rendering, the edge taper and ``identity`` behave as for
    :class:`GaussianWall`, including that the wall exists only within ``pad_a``
    of the query box: set it for the largest library molecule. A receptor in the query's frame is the caller's job
    (:meth:`from_receptor`, :meth:`PenaltySpec.for_receptor`).
    """

    DEFAULT_MAX_NODES = GaussianWall.DEFAULT_MAX_NODES

    def __init__(self, xyz, radii=DEFAULT_RADIUS, *, probe_radius: float = 1.7,
                 contact_tolerance: float = 0.5, length: float = 1.0,
                 weight: float = 1.0, smoothing: float = 0.0,
                 pad_a: float = 12.0, taper_a: float = 4.0,
                 frame: Optional[tuple] = None, max_nodes: Optional[int] = None):
        receptor = Receptor(xyz, radii)
        probe_radius, contact_tolerance = float(probe_radius), float(contact_tolerance)
        length, weight, smoothing = float(length), float(weight), float(smoothing)
        pad_a, taper_a = float(pad_a), float(taper_a)
        if not (math.isfinite(probe_radius) and probe_radius > 0.0):
            raise ValueError("probe_radius must be positive")
        if not (math.isfinite(contact_tolerance)
                and 0.0 <= contact_tolerance < probe_radius):
            raise ValueError("contact_tolerance must lie in [0, probe_radius)")
        if not (math.isfinite(length) and length > 0.0):
            raise ValueError("length must be positive")
        if not (math.isfinite(weight) and weight >= 0.0):
            raise ValueError("weight must be finite and non-negative")
        if not (math.isfinite(smoothing) and smoothing >= 0.0):
            raise ValueError("smoothing must be finite and non-negative")
        if not (math.isfinite(pad_a) and pad_a > 0.0):
            raise ValueError("pad_a must be positive")
        if not (math.isfinite(taper_a) and 0.0 <= taper_a <= pad_a):
            raise ValueError("taper_a must lie in [0, pad_a]")
        self.xyz, self.radii = receptor.xyz, receptor.radii
        self.probe_radius, self.contact_tolerance = probe_radius, contact_tolerance
        self.length, self.weight, self.smoothing = length, weight, smoothing
        self.pad_a, self.taper_a = pad_a, taper_a
        self.max_nodes = int(self.DEFAULT_MAX_NODES if max_nodes is None
                             else max_nodes)
        if self.max_nodes < 8:
            raise ValueError("max_nodes must be at least 8")
        self.frame = None
        if frame is not None:
            self.frame = (np.asarray(frame[0], dtype=np.float64).reshape(3, 3),
                          np.asarray(frame[1], dtype=np.float64).reshape(3))
        h = hashlib.sha256()
        h.update(b"hinge")
        for part in (self.xyz, self.radii, np.array(
                [probe_radius, contact_tolerance, length, weight, smoothing,
                 pad_a, taper_a])):
            h.update(np.ascontiguousarray(part).tobytes())
        if self.frame is not None:
            h.update(self.frame[0].tobytes())
            h.update(self.frame[1].tobytes())
        self._identity = h.hexdigest()
        self._seal()

    @classmethod
    def from_receptor(cls, receptor: "Receptor", frame, **kwargs) -> "HingeWall":
        """The receptor carried into a frame ``(rotation, translation)``."""
        rotation, translation = frame
        return cls(apply_rigid(receptor.xyz, rotation, translation),
                   receptor.radii, frame=(rotation, translation), **kwargs)

    @property
    def identity(self) -> str:
        return self._identity

    @property
    def _reach(self) -> float:
        """Distance beyond an atom's radius at which it still takes part."""
        return (self.probe_radius - self.contact_tolerance
                + 6.0 * self.smoothing)

    # -- the exact function the lattice samples -----------------------------

    def _evaluate(self, points: np.ndarray):
        """``(W, grad W)`` at ``points`` ``[m, 3]``, from every participating source."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        delta = p[:, None, :] - self.xyz[None, :, :]
        dist = np.sqrt((delta ** 2).sum(-1))
        gap = dist - self.radii[None, :]
        near = gap <= self._reach
        safe = np.where(dist > 1e-12, dist, 1.0)
        unit = np.where((dist > 1e-12)[..., None], delta / safe[..., None], 0.0)
        gap_masked = np.where(near, gap, np.inf)
        dmin = gap_masked.min(axis=1)
        any_near = np.isfinite(dmin)
        if self.smoothing > 0.0:
            e = np.where(near, np.exp(-(gap - np.where(any_near, dmin, 0.0)[:, None])
                                      / self.smoothing), 0.0)
            total = e.sum(axis=1)
            safe_total = np.where(total > 0.0, total, 1.0)
            d = np.where(any_near, dmin - self.smoothing * np.log(safe_total), np.inf)
            grad_d = (e[..., None] * unit).sum(axis=1) / safe_total[:, None]
        else:
            nearest = np.argmin(gap_masked, axis=1)
            d = dmin
            grad_d = unit[np.arange(len(p)), nearest]
        pen = np.where(any_near,
                       np.maximum(self.probe_radius - self.contact_tolerance - d,
                                  0.0), 0.0)
        w = self.weight * (pen / self.length) ** 2
        g = (-2.0 * self.weight * pen / self.length ** 2)[:, None] * grad_d
        return w, np.where((pen > 0.0)[:, None], g, 0.0)

    def value(self, points) -> np.ndarray:
        """``W`` at ``points`` ``[m, 3]`` (no edge taper)."""
        return self._evaluate(points)[0]

    def gradient(self, points) -> np.ndarray:
        """``grad W`` at ``points`` ``[m, 3]``, analytic (no edge taper)."""
        return self._evaluate(points)[1]

    # -- rendering ----------------------------------------------------------

    def render(self, box_lo, box_hi, spacing_a: float) -> PenaltyLattice:
        h = float(spacing_a)
        if not (math.isfinite(h) and h > 0.0):
            raise ValueError("spacing_a must be positive")
        box_lo = np.asarray(box_lo, dtype=np.float64).reshape(3)
        box_hi = np.asarray(box_hi, dtype=np.float64).reshape(3)
        if not (np.isfinite(box_lo).all() and np.isfinite(box_hi).all()
                and (box_hi >= box_lo).all()):
            raise ValueError("box_lo/box_hi must be finite with hi >= lo")
        lo = box_lo - self.pad_a
        hi = box_hi + self.pad_a
        counts = np.maximum(np.ceil((hi - lo) / h).astype(np.int64), 1) + 1
        nx, ny, nz = (int(c) for c in counts)
        if nx * ny * nz > self.max_nodes:
            raise MemoryError(
                f"a {nx} x {ny} x {nz} penalty lattice ({nx * ny * nz:,} nodes) "
                f"exceeds max_nodes={self.max_nodes:,}; check the spacing "
                f"({h} A) and the margin pad_a={self.pad_a} A, or raise max_nodes")
        axes = [lo[k] + h * np.arange(counts[k]) for k in range(3)]
        shape = (nz, ny, nx)

        def windows():
            """Per source: the node window it reaches, with gap and unit vector."""
            for c, r in zip(self.xyz, self.radii):
                radius = r + self._reach
                window = []
                for k in range(3):
                    i0 = max(int(math.floor((c[k] - radius - lo[k]) / h)), 0)
                    i1 = min(int(math.ceil((c[k] + radius - lo[k]) / h)) + 1,
                             int(counts[k]))
                    window.append((i0, i1))
                if any(i1 <= i0 for i0, i1 in window):
                    continue
                dx = axes[0][window[0][0]:window[0][1]] - c[0]
                dy = axes[1][window[1][0]:window[1][1]] - c[1]
                dz = axes[2][window[2][0]:window[2][1]] - c[2]
                dist = np.sqrt(dz[:, None, None] ** 2 + dy[None, :, None] ** 2
                               + dx[None, None, :] ** 2)
                near = dist <= radius
                safe = np.where(dist > 1e-12, dist, 1.0)
                live = dist > 1e-12
                unit = np.stack([np.where(live, dx[None, None, :] / safe, 0.0),
                                 np.where(live, dy[None, :, None] / safe, 0.0),
                                 np.where(live, dz[:, None, None] / safe, 0.0)],
                                axis=-1)
                yield (slice(*window[2]), slice(*window[1]), slice(*window[0])), \
                    near, dist - r, unit

        dmin = np.full(shape, np.inf)
        direction = np.zeros(shape + (3,))
        for sl, near, gap, unit in windows():
            better = near & (gap < dmin[sl])
            dmin[sl] = np.where(better, gap, dmin[sl])
            direction[sl] = np.where(better[..., None], unit, direction[sl])
        reached = np.isfinite(dmin)
        if self.smoothing > 0.0:
            total = np.zeros(shape)
            weighted = np.zeros(shape + (3,))
            for sl, near, gap, unit in windows():
                ref = np.where(reached[sl], dmin[sl], 0.0)
                e = np.where(near, np.exp(-(gap - ref) / self.smoothing), 0.0)
                total[sl] += e
                weighted[sl] += e[..., None] * unit
            safe_total = np.where(total > 0.0, total, 1.0)
            d = np.where(reached, dmin - self.smoothing * np.log(safe_total), np.inf)
            direction = weighted / safe_total[..., None]
        else:
            d = dmin
        pen = np.where(reached,
                       np.maximum(self.probe_radius - self.contact_tolerance - d, 0.0),
                       0.0)
        value = self.weight * (pen / self.length) ** 2
        grad = np.where((pen > 0.0)[..., None],
                        (-2.0 * self.weight * pen / self.length ** 2)[..., None]
                        * direction, 0.0)
        if self.taper_a > 0.0:
            _apply_taper(value, grad, axes, lo, hi, self.taper_a)
        return PenaltyLattice(lo, h, value, grad)



def _frames_digest(frames) -> Optional[str]:
    if frames is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(
        np.asarray(frames, dtype=np.float64)).tobytes()).hexdigest()


class PenaltySpec:
    """A penalty field and its weight, as a ``ScreenConfig`` carries them.

    ``mu`` is the dimensionless weight of ``V'_AB = V_AB - mu * E``
    (``doc/PENALTY_FIELD.md``); ``field`` renders the lattice. ``mu = 0``
    is the baseline exactly: no lattice is rendered or merged.

    The screening engine asks for one lattice per query and per field spacing
    (the spacing differs by library bucket), through :meth:`native_rows`, which
    renders on demand and remembers what it rendered. The spec is immutable in
    effect: ``identity`` names ``(field, mu)`` and is what caches and prepared
    handles key on.
    """

    #: Rendered lattices kept per spec by default (one per query and spacing in
    #: use). A per-query spec raises it to cover every query at two spacings,
    #: because the engine asks for each query's lattice again on every block and
    #: a cache smaller than the query list would re-render all of them each
    #: time. Each held lattice costs 16 bytes per node on the host.
    CACHE_LIMIT = 64

    def __init__(self, field, mu: float):
        # One field for every query, or a sequence with one field per query: the
        # engine prepares each query in its OWN frame (centered and principal-axis
        # aligned), so a receptor in a shared input frame is a different field in
        # every query's frame (see for_receptor).
        if isinstance(field, PenaltyField):
            fields = None
        elif (isinstance(field, (list, tuple)) and len(field) > 0
              and all(isinstance(f, PenaltyField) for f in field)):
            fields = tuple(field)
        else:
            raise TypeError("field must provide `identity` and "
                            "`render(box_lo, box_hi, spacing_a)`, or be a "
                            "non-empty sequence of such fields, one per query")
        mu = float(mu)
        if not (math.isfinite(mu) and mu >= 0.0):
            raise ValueError(f"mu must be finite and non-negative, got {mu}")
        self.field = field if fields is None else None
        self.fields = fields
        self.mu = mu
        self._cache: dict = {}
        self._lock = threading.Lock()
        self.cache_limit = max(self.CACHE_LIMIT,
                               2 * (0 if fields is None else len(fields)))
        # Set by per_query: names the frames the per-query fields were built in.
        self._frames_digest = None

    def __getstate__(self):
        # The lock and the rendered-lattice cache are per-process working state:
        # a ScreenConfig carrying a spec must stay copyable and picklable (it is
        # recorded with ``dataclasses.asdict``).
        state = dict(self.__dict__)
        state.pop("_lock", None)
        state["_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @property
    def identity(self) -> str:
        """Names the field(s) and the weight; ``mu = 0`` is its own identity."""
        names = (self.field.identity if self.fields is None
                 else "|".join(f.identity for f in self.fields))
        return f"{names}:mu={self.mu!r}"

    @property
    def active(self) -> bool:
        """False when this spec is the baseline (``mu == 0``)."""
        return self.mu > 0.0

    def lattice(self, coords, n_atoms: int, spacing_a: float,
                query_index: int = 0) -> PenaltyLattice:
        """The lattice for one query's real atoms at ``spacing_a``.
        ``query_index`` picks the field of a per-query spec."""
        if self.fields is None:
            field = self.field
        else:
            if not 0 <= int(query_index) < len(self.fields):
                raise ValueError(
                    f"query {query_index} has no field: this spec carries "
                    f"{len(self.fields)} (one per query)")
            field = self.fields[int(query_index)]
        xyz = np.asarray(coords, dtype=np.float64)[:int(n_atoms), :3]
        if xyz.shape[0]:
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        else:
            lo = hi = np.zeros(3)
        key = (field.identity, lo.tobytes(), hi.tobytes(), float(spacing_a))
        # One render per key even when workers ask together: the lock is held
        # across the render, which is the slow, once-per-query part.
        with self._lock:
            found = self._cache.pop(key, None)
            if found is not None:
                self._cache[key] = found  # most recently used goes last
            if found is None:
                found = field.render(lo, hi, float(spacing_a))
                if not isinstance(found, PenaltyLattice):
                    raise TypeError("PenaltyField.render must return a "
                                    "PenaltyLattice")
                if len(self._cache) >= self.cache_limit:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = found
        return found

    @staticmethod
    def _check_reach(coords, n_atoms, lat) -> None:
        """Refuse a lattice so far from its query that the merged field (the
        union of the query's padded box and the lattice) could not be built.

        ``PenaltyField.render`` is user code and may return a lattice anywhere;
        past this point the backends would fail with an out-of-memory error or an
        undefined integer conversion rather than a message about the lattice."""
        xyz = np.asarray(coords, dtype=np.float64)[:n_atoms, :3]
        if xyz.shape[0] == 0:
            return
        lo = np.minimum(xyz.min(axis=0) - REACH_PAD_A, lat.origin)
        hi = np.maximum(xyz.max(axis=0) + REACH_PAD_A, lat.upper)
        nodes = float(np.prod(np.ceil((hi - lo) / lat.spacing) + 1.0))
        if not math.isfinite(nodes) or nodes > MAX_MERGED_NODES:
            raise ValueError(
                f"the penalty lattice (origin {lat.origin.tolist()}, spacing "
                f"{lat.spacing:g} A) lies too far from the query for the merged "
                f"field to be built ({nodes:.3g} nodes, limit "
                f"{MAX_MERGED_NODES}); it should cover the query's box")

    def check_queries(self, queries) -> None:
        """Refuse a screen whose queries are not the ones a per-query spec was
        built for. A per-query field sits in its query's own prepared frame, so
        the same number of queries in a different order (or a different set)
        would put every wall in the wrong place with no other symptom. A spec
        built by :meth:`per_query` remembers the frames it was built from; one
        built from a bare list of fields can only be checked by count.

        A spec with ONE field serves every query as a statement about each
        query's PREPARED frame, which is right for a wall written in prepared
        coordinates (one query, or queries sharing a frame) and wrong for a
        receptor in the input frame, where it is a different wall in every
        query's frame and all but one are misplaced with no other symptom. That
        is a legitimate use in the first case, so it is not refused; when the
        queries record differing frames it is WARNED about, because that is
        exactly where the second mistake is made. Queries that record no frames
        cannot be judged."""
        if self.fields is None:
            frames = getattr(queries, "frames", None)
            if frames is not None and len(frames) > 1:
                first = np.asarray(frames[0])
                if any(not np.array_equal(np.asarray(f), first)
                       for f in frames[1:]):
                    warnings.warn(
                        "this penalty spec holds ONE field, but the queries "
                        "were prepared in different frames: unless that field "
                        "is written in prepared coordinates it is a different "
                        "wall in each of them and all but one are misplaced. "
                        "For a receptor in the input frame build the spec per "
                        "query with PenaltySpec.for_receptor",
                        UserWarning, stacklevel=2)
            return
        n = int(queries.coords.shape[0])
        if len(self.fields) != n:
            raise ValueError(
                f"this spec carries {len(self.fields)} per-query fields but "
                f"{n} queries are being scored")
        if self._frames_digest is not None:
            digest = _frames_digest(getattr(queries, "frames", None))
            if digest != self._frames_digest:
                raise ValueError(
                    "this per-query penalty spec was built for a different "
                    "QuerySet (its recorded query frames differ from the ones "
                    "being screened: a reordered or different set of queries?); "
                    "rebuild it with PenaltySpec.for_receptor for these queries")

    def native_rows(self, query_coords, query_n_atoms, spacing_a: float, *,
                    half_field: bool = False):
        """One native penalty tuple per query row, or ``None`` for the baseline.

        Each row is ``(origin, spacing, values, gradients, mu, digest)``, the
        form ``prepare_combo_shape_evaluators`` takes. The query coordinates
        are in the query's prepared frame, in Angstrom, as every score is.

        ``half_field`` is for a backend whose search field is half precision
        (CUDA): a weight whose merge would pass the half range is refused here
        rather than rounded to infinity inside the search.
        """
        if not self.active:
            return None
        coords = np.asarray(query_coords)
        counts = np.asarray(query_n_atoms)
        if self.fields is not None and len(self.fields) != coords.shape[0]:
            raise ValueError(
                f"this spec carries {len(self.fields)} per-query fields but "
                f"{coords.shape[0]} queries are being scored")
        # The engine asks for every query's lattice again on every block, so a
        # cache smaller than (queries x spacings in use) re-renders all of them
        # each time (a cyclic scan misses every time under LRU). It only grows.
        with self._lock:
            self.cache_limit = max(self.cache_limit,
                                   SPACINGS_IN_USE * int(coords.shape[0]))
        rows = []
        for q in range(coords.shape[0]):
            lat = self.lattice(coords[q], int(counts[q]), spacing_a, q)
            self._check_reach(coords[q], int(counts[q]), lat)
            if half_field and self.mu * lat.peak > HALF_FIELD_LIMIT:
                raise ValueError(
                    f"penalty weight too large for a half-precision search "
                    f"field: mu = {self.mu:g} times the lattice's largest node "
                    f"({lat.peak:.4g} reduced units) is {self.mu * lat.peak:.4g}"
                    f", beyond {HALF_FIELD_LIMIT:g}. Lower mu or the producer's "
                    f"weight")
            if self.mu * lat.peak > FLOAT_FIELD_LIMIT:
                raise ValueError(
                    f"penalty weight too large: mu = {self.mu:g} times the "
                    f"lattice's largest node ({lat.peak:.4g} reduced units) is "
                    f"{self.mu * lat.peak:.4g}, beyond {FLOAT_FIELD_LIMIT:g}, "
                    f"where the penalty swamps the overlap and scores stop "
                    f"meaning anything. Lower mu or the producer's weight")
            rows.append((lat.origin, lat.spacing, lat.values, lat.gradients,
                         self.mu, lat.digest))
        return rows

    # -- building a spec from a receptor ------------------------------------

    @classmethod
    def per_query(cls, make, queries, mu: float) -> "PenaltySpec":
        """One field per query, from ``make(rotation, translation)``.

        ``make`` is called once per query with the transform that carries INPUT
        coordinates to that query's prepared frame (``x_prepared = x @ R.T + t``,
        ``queries.frame(q)``), and returns the field in that frame. Needs a
        ``QuerySet`` that knows its frames (``load_queries``, ``from_rdkit``).
        """
        fields = [make(*queries.frame(q)) for q in range(queries.n_conformers)]
        spec = cls(fields, mu)
        spec._frames_digest = _frames_digest(queries.frames)
        return spec

    @classmethod
    def for_receptor(cls, producer, receptor: "Receptor", queries, mu: float,
                     **producer_kwargs) -> "PenaltySpec":
        """A spec from a receptor given in the queries' INPUT frame.

        The queries and the receptor must share a frame before preparation (for
        example the docking or crystal frame the ligands were posed in). The
        receptor is carried into every query's prepared frame, so each query gets
        its own field. ``producer`` is :class:`HingeWall` or :class:`GaussianWall`
        and ``producer_kwargs`` are its parameters::

            queries = load_queries("ligands.sdf")
            receptor = load_receptor("pocket.pdb")
            spec = PenaltySpec.for_receptor(HingeWall, receptor, queries, mu=4.0)
        """
        return cls.per_query(
            lambda rotation, translation: producer.from_receptor(
                receptor, (rotation, translation), **producer_kwargs),
            queries, mu)

    def __repr__(self) -> str:
        names = (self.field.identity[:12] if self.fields is None
                 else f"{len(self.fields)} per-query fields")
        return f"PenaltySpec(mu={self.mu}, field={names})"


def merged_lattice_geometry(box_origin, box_cells, pen_origin, pen_cells,
                            spacing):
    """The merged query-plus-penalty lattice, in one reduced-frame axis system.

    The penalty lattice is the master grid: the merged lattice has its node
    positions, extended by whole cells below and above to cover the query's own
    padded box, so the query field is never truncated and every penalty node
    lands on exactly one merged node. The same arithmetic as the CPU's
    ``build_penalized_shape_field_grid`` and CUDA's
    ``plan_field_lattice_penalized``: one definition of the merged geometry
    across backends.

    ``box_origin`` / ``box_cells`` are the query box's origin and CELL counts,
    ``pen_origin`` / ``pen_cells`` the penalty lattice's, ``spacing`` the shared
    node spacing, all in the same (reduced) units. Returns ``(origin, cells,
    offset)``: the merged origin (float64), cell counts, and the index of the
    penalty lattice's origin node inside the merged lattice.
    """
    box_origin = np.asarray(box_origin, dtype=np.float64).reshape(3)
    pen_origin = np.asarray(pen_origin, dtype=np.float64).reshape(3)
    box_cells = np.asarray(box_cells, dtype=np.int64).reshape(3)
    pen_cells = np.asarray(pen_cells, dtype=np.int64).reshape(3)
    hs = float(spacing)
    box_hi = box_origin + box_cells * hs
    pen_hi = pen_origin + pen_cells * hs
    below = (pen_origin - box_origin) / hs
    above = (box_hi - pen_hi) / hs
    # A 1e-6 cell slack keeps float rounding in the box edge from adding a
    # whole spurious cell.
    offset = np.where(below > 1e-6, np.ceil(below - 1e-6), 0).astype(np.int64)
    add_hi = np.where(above > 1e-6, np.ceil(above - 1e-6), 0).astype(np.int64)
    cells = offset + pen_cells + add_hi
    origin = pen_origin - offset * hs
    return origin, cells, offset
