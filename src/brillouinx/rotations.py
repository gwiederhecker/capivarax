r"""Crystal orientation relative to the solver frame.

Conventions (read these before writing an input file)
-----------------------------------------------------

Solver (lab) frame
    ``x`` and ``y`` are the mesh coordinates of the waveguide cross-section;
    ``z`` is the propagation direction.  By convention ``y`` is the wafer
    normal ("vertical") and ``x`` the in-plane transverse direction.

Crystal frame
    The axes ``X, Y, Z`` in which a material's tensors are tabulated in the
    library (for trigonal LiNbO3, ``Z`` is the optic c-axis).

Orientation matrix ``R``
    ``R`` is the *active* rotation that carries the crystal from its reference
    pose (crystal axes coincident with lab axes) into its actual pose.

    * column ``j`` of ``R`` is crystal axis ``j`` written in lab coordinates;
    * row ``i`` of ``R`` is lab axis ``i`` written in crystal coordinates;
    * rank-2 tensors transform as ``eps_lab = R @ eps_cryst @ R.T``;
    * rank-4 (Voigt) tensors transform with the Bond matrix ``M(R)``:
      ``c_lab = M @ c_cryst @ M.T`` (see :func:`bond_stress_matrix`).

Composition
    A ``sequence`` of steps is applied in the order written, each step being an
    active rotation about the *fixed lab* axes (extrinsic composition), so
    ``R = R_n @ ... @ R_2 @ R_1``.  This is the same convention NumBAT uses for
    repeated ``Material.rotate`` calls.

Euler angles
    ``{"euler": {"seq": "ZXZ", "angles_deg": [a, b, c]}}``.  Upper-case ``seq``
    means intrinsic (rotations about the moving body axes):
    ``R = R_Z(a) R_X(b) R_Z(c)``.  Lower-case means extrinsic (fixed lab
    axes): ``R = R_z(c) R_x(b) R_z(a)``.  This matches
    :class:`scipy.spatial.transform.Rotation` (``from_euler(seq, angles).as_matrix()``).

Axis-angle
    Right-hand rule: a positive angle about ``+z`` takes ``+x`` to ``+y``.
    ``R = cos t I + sin t [u]_x + (1 - cos t) u u^T``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "axis_angle",
    "basic",
    "euler",
    "from_lab_axes",
    "from_crystal_axes",
    "orientation_matrix",
    "rotate_rank2",
    "bond_stress_matrix",
    "bond_strain_matrix",
    "rotate_voigt_stiffness",
    "is_rotation",
]

_AXES = {"x": 0, "y": 1, "z": 2}
_ATOL = 1e-10


def is_rotation(R: np.ndarray, atol: float = 1e-9) -> bool:
    """Return True if ``R`` is a proper orthogonal 3x3 matrix."""
    R = np.asarray(R, dtype=float)
    return (
        R.shape == (3, 3)
        and np.allclose(R @ R.T, np.eye(3), atol=atol)
        and np.isclose(np.linalg.det(R), 1.0, atol=atol)
    )


def axis_angle(axis: Sequence[float] | str, angle_deg: float) -> np.ndarray:
    """Active rotation by ``angle_deg`` about ``axis`` (right-hand rule)."""
    if isinstance(axis, str):
        u = np.zeros(3)
        u[_AXES[axis.lower()]] = 1.0
    else:
        u = np.asarray(axis, dtype=float)
        nrm = np.linalg.norm(u)
        if nrm < _ATOL:
            raise ValueError("rotation axis must be non-zero")
        u = u / nrm
    t = np.deg2rad(angle_deg)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.cos(t) * np.eye(3) + np.sin(t) * K + (1.0 - np.cos(t)) * np.outer(u, u)


def basic(axis: str, angle_deg: float) -> np.ndarray:
    """Elementary active rotation about a coordinate axis ``'x'|'y'|'z'``."""
    return axis_angle(axis, angle_deg)


def euler(seq: str, angles_deg: Sequence[float]) -> np.ndarray:
    """Euler/Tait-Bryan angles; upper-case ``seq`` intrinsic, lower-case extrinsic."""
    if len(seq) != 3 or len(angles_deg) != 3:
        raise ValueError("Euler sequence and angles must both have length 3")
    if not (seq.isupper() or seq.islower()):
        raise ValueError("Euler sequence must be all upper-case (intrinsic) or all lower-case (extrinsic)")
    mats = [basic(a.lower(), ang) for a, ang in zip(seq, angles_deg)]
    if seq.isupper():  # intrinsic: R = R1 R2 R3
        return mats[0] @ mats[1] @ mats[2]
    return mats[2] @ mats[1] @ mats[0]  # extrinsic: R = R3 R2 R1


def _parse_direction(v: Any) -> np.ndarray:
    """Accept ``[h,k,l]``, ``"X"``, ``"-Z"`` etc. (crystal or lab axis labels)."""
    if isinstance(v, str):
        s = v.strip()
        sign = -1.0 if s.startswith("-") else 1.0
        s = s.lstrip("+-").lower()
        if s not in _AXES:
            raise ValueError(f"unknown axis label {v!r}")
        out = np.zeros(3)
        out[_AXES[s]] = sign
        return out
    out = np.asarray(v, dtype=float)
    if out.shape != (3,) or np.linalg.norm(out) < _ATOL:
        raise ValueError(f"direction must be a non-zero 3-vector, got {v!r}")
    return out / np.linalg.norm(out)


def _complete_frame(vecs: dict[int, np.ndarray], what: str) -> np.ndarray:
    """Build an orthonormal right-handed frame from 2 or 3 given unit vectors (as rows)."""
    if len(vecs) < 2:
        raise ValueError(f"{what}: give at least two of x, y, z")
    keys = sorted(vecs)
    for i in keys:
        for j in keys:
            if i < j and abs(vecs[i] @ vecs[j]) > 1e-8:
                raise ValueError(f"{what}: axes {'xyz'[i]} and {'xyz'[j]} are not orthogonal")
    F = np.zeros((3, 3))
    for k, v in vecs.items():
        F[k] = v
    if len(vecs) == 2:
        missing = ({0, 1, 2} - set(vecs)).pop()
        a, b = (missing + 1) % 3, (missing + 2) % 3
        F[missing] = np.cross(F[a], F[b])
    if not np.isclose(np.linalg.det(F), 1.0, atol=1e-8):
        raise ValueError(f"{what}: axes form a left-handed frame")
    return F


def from_lab_axes(spec: Mapping[str, Any]) -> np.ndarray:
    """Orientation from the crystal directions that lie along lab axes.

    Example (X-cut, Y-propagating LiNbO3; wafer normal is lab ``y``)::

        {"y": "X", "z": "Y"}       # lab x then follows as Z (the c-axis)

    Values are crystal directions: labels ``"X"``, ``"-Z"`` or vectors
    ``[h, k, l]`` in the crystal frame (normalised here).
    """
    vecs = {_AXES[k.lower()]: _parse_direction(v) for k, v in spec.items()}
    return _complete_frame(vecs, "lab_axes")  # rows = lab axes in crystal coords


def from_crystal_axes(spec: Mapping[str, Any]) -> np.ndarray:
    """Orientation from the lab directions of crystal axes ``X, Y, Z`` (columns of R)."""
    vecs = {_AXES[k.lower()]: _parse_direction(v) for k, v in spec.items()}
    return _complete_frame(vecs, "crystal_axes").T


def orientation_matrix(spec: Any, named: Mapping[str, Any] | None = None) -> np.ndarray:
    """Build ``R`` from a declarative specification.

    Accepted forms (dicts may come from YAML/JSON)::

        None | "identity"
        "x-cut-y-prop"                         # a named orientation of the material
        {"axis_angle": {"axis": [0,0,1], "angle_deg": 90}}
        {"euler": {"seq": "ZXZ", "angles_deg": [a, b, c]}}
        {"lab_axes": {"y": "X", "z": "Y"}}
        {"crystal_axes": {"X": [0,1,0], "Z": [1,0,0]}}
        {"matrix": [[...],[...],[...]]}
        {"numbat": "0,0,1,90"}                 # NumBAT orientation code
        {"sequence": [spec1, spec2, ...]}      # R = R_n ... R_1 (lab-fixed axes)
        [spec1, spec2, ...]                    # shorthand for sequence
    """
    named = named or {}
    if spec is None:
        return np.eye(3)
    if isinstance(spec, np.ndarray):
        R = np.asarray(spec, dtype=float)
    elif isinstance(spec, str):
        key = spec.strip()
        if key.lower() in ("identity", "ident", "none"):
            return np.eye(3)
        if key in named:
            return orientation_matrix(named[key], named=None)
        low = {k.lower(): v for k, v in named.items()}
        if key.lower() in low:
            return orientation_matrix(low[key.lower()], named=None)
        raise KeyError(f"unknown named orientation {spec!r}; known: {sorted(named)}")
    elif isinstance(spec, Sequence):
        R = np.eye(3)
        for step in spec:
            R = orientation_matrix(step, named) @ R
        return R
    elif isinstance(spec, Mapping):
        if len(spec) != 1:
            raise ValueError(f"orientation spec must have exactly one key, got {list(spec)}")
        (kind, val), = spec.items()
        kind = kind.lower()
        if kind == "sequence":
            return orientation_matrix(list(val), named)
        if kind == "axis_angle":
            return axis_angle(val["axis"], float(val["angle_deg"]))
        if kind == "euler":
            return euler(val["seq"], [float(a) for a in val["angles_deg"]])
        if kind == "lab_axes":
            return from_lab_axes(val)
        if kind == "crystal_axes":
            return from_crystal_axes(val)
        if kind == "named":
            return orientation_matrix(str(val), named)
        if kind == "numbat":
            if str(val).strip().lower() == "ident":
                return np.eye(3)
            ux, uy, uz, deg = map(float, str(val).split(","))
            return axis_angle([ux, uy, uz], deg)
        if kind == "matrix":
            R = np.asarray(val, dtype=float)
        else:
            raise ValueError(f"unknown orientation kind {kind!r}")
    else:
        raise TypeError(f"cannot interpret orientation spec {spec!r}")
    if not is_rotation(R, atol=1e-6):
        raise ValueError("orientation matrix is not a proper rotation")
    return R


def rotate_rank2(T: np.ndarray, R: np.ndarray) -> np.ndarray:
    """``R T R^T`` (crystal -> lab for an active rotation ``R``)."""
    return R @ np.asarray(T) @ R.T


_VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def bond_stress_matrix(R: np.ndarray) -> np.ndarray:
    """Bond matrix M with ``sigma'_V = M sigma_V`` for ``sigma' = R sigma R^T`` (Auld, Vol. I)."""
    M = np.zeros((6, 6))
    for I, (i, j) in enumerate(_VOIGT):
        for J, (k, l) in enumerate(_VOIGT):
            if k == l:
                M[I, J] = R[i, k] * R[j, l]
            else:
                M[I, J] = R[i, k] * R[j, l] + R[i, l] * R[j, k]
    return M


def bond_strain_matrix(R: np.ndarray) -> np.ndarray:
    """Bond matrix N with ``S'_V = N S_V`` for engineering Voigt strain; ``N = M^{-T}``."""
    return np.linalg.inv(bond_stress_matrix(R)).T


def rotate_voigt_stiffness(C: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a 6x6 Voigt stiffness (or any stress-strain tensor): ``M C M^T``."""
    M = bond_stress_matrix(R)
    return M @ np.asarray(C) @ M.T
