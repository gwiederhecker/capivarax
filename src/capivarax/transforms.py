r"""Coordinate transformations applied to the material tensors.

Every coordinate map ``x = x(xi)`` with Jacobian ``J = dx/dxi`` is absorbed
into equivalent material tensors on the computational coordinates ``xi``
(transformation optics, form invariance of Maxwell's equations):

.. math::

    \tilde\varepsilon = \det(J)\, J^{-1} \varepsilon J^{-T}, \qquad
    \tilde\mu = \det(J)\, J^{-1} \mu J^{-T}.

The straight-guide forms in :mod:`capivarax.forms` take ``eps`` and
``mu_inv`` as UFL tensor expressions, so a twisted guide (helicoidal map,
``J`` with a ``z`` column ``(alpha*xi2, -alpha*xi1, 1)``) or a PML (complex
stretch ``J = diag(s_x, s_y, 1)``) only needs a new :class:`CoordinateTransform`
subclass; the solver and post-processing are unchanged.

Implemented now:

* :class:`Identity` (straight guide),
* :class:`DiagonalStretch` (real or complex constant/expression stretch), used
  in the tests to validate the transformation machinery on a straight guide
  and the building block for a Cartesian PML,
* :class:`Helicoidal` (twisted guide, twist rate ``alpha`` about an axis
  ``(x_c, y_c)``),
* :class:`Composite` (chain rule ``J = J_1 J_2 ...``), e.g. a PML stretch
  inside a twisted guide (Fujisawa et al., JLT 35, 2894 (2017)).

Field components: the unknowns are the *covariant* components
``E~ = J^T E`` of the physical field.  :meth:`CoordinateTransform.physical`
returns ``J^{-T} E~``.

Helicoidal coordinates (Nicolet, Zolla, Guenneau, EPJ AP 28, 153 (2004);
Russell et al., Phil. Trans. R. Soc. A 375, 20150440 (2017), structure
``P(phi - alpha z)``)::

    x - x_c = xi1 cos(alpha xi3) - xi2 sin(alpha xi3)
    y - y_c = xi1 sin(alpha xi3) + xi2 cos(alpha xi3)
    z       = xi3

so ``alpha > 0`` turns the cross-section counter-clockwise (+phi) as z grows (a
right-handed helix).  Because the rotation drops out of
``J^{-1} eps J^{-T}`` for an isotropic (or co-rotating) medium, the
transformed tensors are those at ``xi3 = 0``, where::

    J = [[1, 0, -alpha xi2], [0, 1, alpha xi1], [0, 0, 1]],   det J = 1.

Modes are ``E~(xi1, xi2) exp(i beta xi3)``: ``beta`` is the propagation
constant in the twisted frame (helical Bloch wavenumber).  For a structure
with continuous rotational symmetry, a mode of total angular momentum ``j``
(orbital + spin, ``E ~ exp(i j phi)`` in the circular basis) has
``beta = beta_lab + j alpha`` exactly.
"""

from __future__ import annotations

import math
from typing import Any

import ufl

__all__ = ["CoordinateTransform", "Identity", "DiagonalStretch", "Helicoidal", "Composite",
           "make_transform", "make_twist", "twist_rate"]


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

    def map(self, x):
        """Transverse coordinates ``(x, y)`` of the point ``xi`` (at ``z = 0``), as a UFL vector.

        Only needed when this transform is the inner part of a :class:`Composite`; the default is
        the identity (exact for :class:`Helicoidal` at ``xi3 = 0``)."""
        return x

    def physical(self, v, x):
        """Physical (lab-frame, at ``z = 0``) components ``J^{-T} v`` of covariant components ``v``."""
        if self.is_identity():
            return v
        return ufl.inv(self.jacobian(x)).T * v

    @property
    def twist_rate(self) -> float:
        """Twist rate alpha (rad/um) contained in this transform (0 if none)."""
        return 0.0

    def describe(self) -> dict[str, Any]:
        return {"type": self.name}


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

    def map(self, x):
        if isinstance(self.sx, (int, float, complex)) and isinstance(self.sy, (int, float, complex)):
            return ufl.as_vector((self.sx * x[0], self.sy * x[1]))
        raise NotImplementedError("map() of a coordinate-dependent stretch: integrate s(x) in a subclass")


class Helicoidal(CoordinateTransform):
    """Twisted guide: twist rate ``alpha`` (rad/um, sign = handedness) about the axis ``center``."""

    name = "helicoidal"

    def __init__(self, alpha: float, center=(0.0, 0.0)):
        self.alpha = float(alpha)
        self.center = (float(center[0]), float(center[1]))

    def is_identity(self) -> bool:
        return self.alpha == 0.0

    def jacobian(self, x):
        a = self.alpha
        xi1, xi2 = x[0] - self.center[0], x[1] - self.center[1]
        return ufl.as_matrix(((1, 0, -a * xi2), (0, 1, a * xi1), (0, 0, 1)))

    @property
    def twist_rate(self) -> float:
        return self.alpha

    def describe(self) -> dict[str, Any]:
        out = {"type": self.name, "rate_rad_per_um": self.alpha, "center": list(self.center)}
        if self.alpha:
            out["period_um"] = 2 * math.pi / self.alpha
        return out


class Composite(CoordinateTransform):
    """``x = f_1(f_2(... f_n(xi)))``, Jacobian by the chain rule
    ``J = J_1(f_2(...)) J_2(f_3(...)) ... J_n(xi)``.

    Each part's :meth:`~CoordinateTransform.map` supplies the transverse coordinates fed to the
    outer parts.  For a twisted guide with a PML, the PML stretch is the *inner* map
    (``Composite(Helicoidal(a), pml)``): the absorber is defined in the twisted frame, as in
    Fujisawa et al. (2017), and the twist Jacobian is evaluated at the complex stretched
    coordinates."""

    name = "composite"

    def __init__(self, *parts: CoordinateTransform):
        self.parts = [p for p in parts if not p.is_identity()]

    def is_identity(self) -> bool:
        return not self.parts

    def jacobian(self, x):
        J = None
        for p in reversed(self.parts):  # innermost first
            Jp = p.jacobian(x)
            J = Jp if J is None else Jp * J
            x = p.map(x)
        return J

    def map(self, x):
        for p in reversed(self.parts):
            x = p.map(x)
        return x

    @property
    def twist_rate(self) -> float:
        return sum(p.twist_rate for p in self.parts)

    def describe(self) -> dict[str, Any]:
        return {"type": self.name, "parts": [p.describe() for p in self.parts]}


def twist_rate(spec: dict | None) -> float:
    """Twist rate alpha (rad/um) from ``{rate | rate_per_mm | period | period_mm}`` (0 if absent).

    ``period`` (um) and ``period_mm`` are signed like the rate: negative = left-handed.
    """
    if not spec:
        return 0.0
    given = [k for k in ("rate", "rate_per_mm", "period", "period_mm") if spec.get(k) not in (None, 0, 0.0)]
    if len(given) > 1:
        raise ValueError(f"twist: give only one of rate, rate_per_mm, period, period_mm (got {given})")
    if not given:
        return 0.0
    k = given[0]
    v = float(spec[k])
    if k == "rate":
        return v
    if k == "rate_per_mm":
        return v * 1e-3
    if k == "period":
        return 2 * math.pi / v
    return 2 * math.pi / (v * 1e3)


def make_twist(spec: dict | None) -> CoordinateTransform:
    """``geometry.twist`` -> :class:`Helicoidal` (or :class:`Identity` for no twist)."""
    a = twist_rate(spec)
    if a == 0.0:
        return Identity()
    return Helicoidal(a, (spec or {}).get("center", (0.0, 0.0)))


def make_transform(spec: dict | None) -> CoordinateTransform:
    if not spec or spec.get("type", "identity") == "identity":
        return Identity()
    if spec["type"] == "stretch":
        return DiagonalStretch(complex(spec.get("sx", 1.0)), complex(spec.get("sy", 1.0)))
    if spec["type"] == "helicoidal":
        return make_twist(spec)
    raise ValueError(f"unknown transform {spec['type']!r}")
