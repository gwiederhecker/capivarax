"""Names of vector and tensor components in output files: Cartesian or cylindrical.

The solvers always work in their own right-handed frame ``(x, y, z)``: ``x, y`` on the mesh and
``z`` along propagation.  In cylindrical coordinates (``geometry.coordinates: cylindrical``) that
frame is ``(r, z_axis, phi)`` at ``phi = 0``: mesh ``x`` is the radius, mesh ``y`` the rotation
axis and the solver's ``z`` the azimuthal direction.  As written this triple is left-handed with
respect to the usual right-handed cylindrical frame ``(r, phi, z)`` (``phi`` counter-clockwise seen
from ``+z``).  Outputs are therefore given for the mirror image ``phi -> -phi`` of the solved mode,
which is the mode ``exp(i(m phi - omega t))`` of the same (axisymmetric, mirror-symmetric)
structure travelling towards ``+phi``:

* polar vectors (E, displacement u): ``(V_r, V_phi, V_z) = (V_x, V_zsolver, V_y)``;
* axial vectors (H, B): ``(V_r, V_phi, V_z) = -(V_x, V_zsolver, V_y)``;
* rank-2 tensors (permittivity, permeability) and the 6x6 stiffness: the same index permutation,
  without signs, which also covers tensors given in the co-rotating (``local``) frame.

With these, ``S_phi = 0.5 Re(E_z H_r* - E_r H_z*)`` is the power flowing towards ``+phi``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

CARTESIAN = "cartesian"
CYLINDRICAL = "cylindrical"

#: solver component index of each cylindrical component (r, phi, z)
CYL_INDEX = (0, 2, 1)
CYL_LABELS = ("r", "phi", "z")
#: Voigt order (rr, phiphi, zz, phiz, rz, rphi) from the solver's (xx, yy, zz, yz, xz, xy)
CYL_VOIGT = (0, 2, 1, 3, 5, 4)
VOIGT_LABELS = {CARTESIAN: ("xx", "yy", "zz", "yz", "xz", "xy"),
                CYLINDRICAL: ("rr", "φφ", "zz", "φz", "rz", "rφ")}
AXIAL_FIELDS = ("H", "B")

__all__ = ["CARTESIAN", "CYLINDRICAL", "component_map", "component_names", "tensor_components",
           "voigt_components", "frame_of", "mesh_order"]


def component_map(name: str, frame: str = CARTESIAN) -> list[tuple[str, int, float]]:
    """``(suffix, solver index, sign)`` of each output component of the vector field ``name``."""
    if frame == CYLINDRICAL:
        s = -1.0 if name in AXIAL_FIELDS else 1.0
        return [(lab, j, s) for lab, j in zip(CYL_LABELS, CYL_INDEX)]
    return [(c, j, 1.0) for j, c in enumerate("xyz")]


def component_names(name: str, frame: str = CARTESIAN) -> list[str]:
    """Output component names of a vector field: ``Ex, Ey, Ez`` or ``Er, Ephi, Ez``."""
    return [name + lab for lab, _, _ in component_map(name, frame)]


def mesh_order(name: str, frame: str = CARTESIAN) -> tuple[str, str, str]:
    """Component names along mesh x, mesh y and the propagation direction (z or phi)."""
    if frame == CYLINDRICAL:
        return (name + "r", name + "z", name + "phi")
    return (name + "x", name + "y", name + "z")


def frame_of(fields: Any) -> str:
    """Frame of a field dict / npz file / FEM file: cylindrical when it has ``*phi`` components."""
    keys = getattr(fields, "files", None) or getattr(fields, "components", None) or list(fields)
    return CYLINDRICAL if any(str(k).endswith("phi") for k in keys) else CARTESIAN


def tensor_components(T: np.ndarray, frame: str = CARTESIAN) -> np.ndarray:
    """A 3x3 solver-frame tensor in the output frame (``(r, phi, z)`` order when cylindrical)."""
    T = np.asarray(T)
    if frame == CYLINDRICAL:
        ix = list(CYL_INDEX)
        return T[np.ix_(ix, ix)]
    return T


def voigt_components(C: np.ndarray, frame: str = CARTESIAN) -> np.ndarray:
    """A 6x6 solver-frame Voigt stiffness in the output frame (``rr, phiphi, zz, phiz, rz, rphi``)."""
    C = np.asarray(C)
    if frame == CYLINDRICAL:
        ix = list(CYL_VOIGT)
        return C[np.ix_(ix, ix)]
    return C
