r"""Coordinate transformations applied to the material tensors.

Every coordinate map ``x = x(xi)`` with Jacobian ``J = dx/dxi`` is absorbed
into equivalent material tensors on the computational coordinates ``xi``
(transformation optics, form invariance of Maxwell's equations):

.. math::

    \tilde\varepsilon = \det(J)\, J^{-1} \varepsilon J^{-T}, \qquad
    \tilde\mu = \det(J)\, J^{-1} \mu J^{-T}.

The straight-guide forms in :mod:`brillouinx.forms` take ``eps`` and
``mu_inv`` as UFL tensor expressions, so a twisted guide (helicoidal map,
``J`` with a ``z`` column ``(alpha*xi2, -alpha*xi1, 1)``) or a PML (complex
stretch ``J = diag(s_x, s_y, 1)``) only needs a new :class:`CoordinateTransform`
subclass; the solver and post-processing are unchanged.

Implemented now:

* :class:`Identity` (straight guide),
* :class:`DiagonalStretch` (real or complex constant/expression stretch), used
  in the tests to validate the transformation machinery on a straight guide
  and the building block for a Cartesian PML.

Planned (not implemented): ``Helicoidal(alpha)``, ``CartesianPML``,
``CylindricalPML`` and their composition (Fujisawa et al., JLT 35, 2894 (2017)).
"""

from __future__ import annotations

from typing import Any

import ufl

__all__ = ["CoordinateTransform", "Identity", "DiagonalStretch", "make_transform"]


class CoordinateTransform:
    """Base class: override :meth:`jacobian` to return a 3x3 UFL matrix ``J(xi)``."""

    name = "base"

    def jacobian(self, x: Any):  # pragma: no cover - interface
        raise NotImplementedError

    def is_identity(self) -> bool:
        return False

    def apply(self, eps, mu, x):
        """Return transformed ``(eps, mu)`` UFL tensors."""
        if self.is_identity():
            return eps, mu
        J = self.jacobian(x)
        Jinv = ufl.inv(J)
        dJ = ufl.det(J)
        return dJ * Jinv * eps * Jinv.T, dJ * Jinv * mu * Jinv.T


class Identity(CoordinateTransform):
    name = "identity"

    def is_identity(self) -> bool:
        return True


class DiagonalStretch(CoordinateTransform):
    """``x = s_x xi_1``, ``y = s_y xi_2`` (``s`` may be complex or UFL expressions of ``xi``)."""

    name = "stretch"

    def __init__(self, sx=1.0, sy=1.0):
        self.sx, self.sy = sx, sy

    def jacobian(self, x):
        return ufl.as_matrix(((self.sx, 0, 0), (0, self.sy, 0), (0, 0, 1)))


def make_transform(spec: dict | None) -> CoordinateTransform:
    if not spec or spec.get("type", "identity") == "identity":
        return Identity()
    if spec["type"] == "stretch":
        return DiagonalStretch(complex(spec.get("sx", 1.0)), complex(spec.get("sy", 1.0)))
    raise ValueError(f"unknown transform {spec['type']!r}")
