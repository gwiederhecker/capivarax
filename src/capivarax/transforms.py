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
  and the building block for a Cartesian PML.

* :class:`CartesianPML`: rectangular perfectly matched layer (complex coordinate
  stretch ``s_x(x)``, ``s_y(y)`` in an outer frame of the rectangular domain).

Planned (not implemented): ``Helicoidal(alpha)``, ``CylindricalPML`` and their
composition (Fujisawa et al., JLT 35, 2894 (2017)).

Transforms may define ``setup(mesh)`` (called once by the solver) and
``set_wavelength(wl)`` (called before every assembly), and
``physical_weight(x)``, a UFL indicator of the physical (non-PML) region used to
restrict power integrals in the post-processing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import ufl

__all__ = ["CoordinateTransform", "Identity", "DiagonalStretch", "CartesianPML", "make_transform", "make_pml", "PML_SIDES"]

PML_SIDES = ("left", "right", "bottom", "top")


class CoordinateTransform:
    """Base class: override :meth:`jacobian` to return a 3x3 UFL matrix ``J(xi)``."""

    name = "base"

    def jacobian(self, x: Any):  # pragma: no cover - interface
        raise NotImplementedError

    def is_identity(self) -> bool:
        return False

    def setup(self, mesh) -> None:
        """Called once by the solver with the DOLFINx mesh."""

    def set_wavelength(self, wl: float, **context) -> None:
        """Called before each assembly with the vacuum wavelength (um).

        ``context`` may hold ``n_domain`` (real index of the domain material) and ``n_target``
        (the eigenvalue shift as an effective index)."""

    def physical_weight(self, x):
        """UFL weight (1 in the physical region, 0 in absorbing layers) for post-processing integrals."""
        return 1.0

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


class CartesianPML(CoordinateTransform):
    r"""Rectangular PML: complex stretch in an outer frame of a rectangular domain.

    With fields ``~ exp(i(beta z - omega t))`` an outgoing wave ``exp(i k x)`` is damped by the map
    ``x = x_1 + int_{x_1}^{xi} s_x``, ``s_x = 1 + i sigma_0 ((xi - x_1)/d)^m`` beyond the inner
    edge ``x_1`` (``d`` the layer thickness, ``m`` the profile order); ``J = diag(s_x, s_y, 1)``.
    The strength follows from the target normal-incidence round-trip reflection ``R`` of a wave
    with transverse wavenumber ``k0 n_t`` (reflection off the PEC wall behind the layer):

    .. math:: R = \exp(-2 k_0 n_t \sigma_0 d / (m + 1)), \qquad
              \sigma_0 = (m + 1) \ln(1/R) / (2 k_0 n_t d),

    so ``sigma_0`` is recomputed at every wavelength.  Alternatively ``strength`` fixes
    ``sigma_0`` (the maximum of ``Im s``) directly.  Corners stretch in both directions.

    Leaky modes radiate at grazing incidence: the radiation reaching the layer has transverse
    wavenumber ``k_t = k0 sqrt(n_b^2 - n_eff^2)``, much smaller than ``k0 n_b`` when ``n_eff`` is
    close to ``n_b`` (anti-resonant fibres: ``k_t / k0 ~ 0.06``).  The attenuation in the layer
    scales with ``k_t``, so by default (``n_transverse: auto``) ``sigma_0`` uses
    ``n_t = sqrt(n_b^2 - n_target^2)`` (floored at ``0.05 n_b``) when the eigenvalue shift
    ``n_target`` is below ``n_b``, and ``n_t = n_b`` otherwise (guided modes, evanescent in the
    layer).  ``n_b`` defaults to the real index of the domain material.  Using ``k0 n_b`` instead
    leaves the layer ~17x too weak for an anti-resonant capillary and gives a 60% error in the
    leakage loss (see validation/capillary_pml.py).
    The PML is part of the computational domain: ``inner`` is the physical box, and the mesh is
    cut along its edges (see :mod:`capivarax.geometry`).
    """

    name = "pml"

    def __init__(self, outer, thickness: float, order: int = 2, reflection: float = 1e-8,
                 sides=PML_SIDES, n_background: float | None = None, strength: float | None = None,
                 quadrature_degree: int | None = None, n_transverse: float | str | None = "auto"):
        self.quadrature_degree = quadrature_degree
        self.outer = tuple(map(float, outer))  # x0, y0, x1, y1
        self.d = float(thickness)
        self.order = int(order)
        self.reflection = float(reflection)
        self.sides = tuple(sides)
        bad = set(self.sides) - set(PML_SIDES)
        if bad:
            raise ValueError(f"unknown PML sides {bad}; use {PML_SIDES}")
        self.n_b = None if n_background in (None, "auto") else float(n_background)
        self.n_transverse = None if n_transverse in (None, "auto") else float(n_transverse)
        self.n_t_used = None
        self.strength = None if strength is None else float(strength)
        x0, y0, x1, y1 = self.outer
        d = self.d
        self.inner = (x0 + d * ("left" in self.sides), y0 + d * ("bottom" in self.sides),
                      x1 - d * ("right" in self.sides), y1 - d * ("top" in self.sides))
        if not (self.inner[0] < self.inner[2] and self.inner[1] < self.inner[3]):
            raise ValueError("PML thicker than the domain")
        self._s0 = None
        self.sigma0 = self.strength

    def transverse_index(self, n_domain: float | None = None, n_target: float | None = None) -> float:
        if self.n_transverse is not None:
            return self.n_transverse
        nb = self.n_b if self.n_b is not None else (n_domain if n_domain is not None else 1.0)
        if n_target is not None and n_target < nb:
            return max(np.sqrt(nb**2 - n_target**2), 0.05 * nb)
        return nb

    def sigma_for(self, wl: float, n_domain: float | None = None, n_target: float | None = None) -> float:
        if self.strength is not None:
            return self.strength
        k0 = 2 * np.pi / wl
        self.n_t_used = self.transverse_index(n_domain, n_target)
        return (self.order + 1) * np.log(1 / self.reflection) / (2 * k0 * self.n_t_used * self.d)

    def setup(self, mesh) -> None:
        from dolfinx import fem
        from petsc4py import PETSc

        self._s0 = fem.Constant(mesh, PETSc.ScalarType(self.sigma0 or 0.0))

    def set_wavelength(self, wl: float, n_domain: float | None = None, n_target: float | None = None, **_) -> None:
        self.sigma0 = self.sigma_for(wl, n_domain, n_target)
        if self._s0 is not None:
            self._s0.value = self.sigma0

    def _profile(self, xi, lo, hi, lo_on, hi_on):
        p = 0
        if hi_on:
            p = p + (ufl.max_value(xi - hi, 0) / self.d) ** self.order
        if lo_on:
            p = p + (ufl.max_value(lo - xi, 0) / self.d) ** self.order
        return p

    def jacobian(self, x):
        if self._s0 is None:
            raise RuntimeError("CartesianPML.setup(mesh) must be called before use")
        xi0, eta0, xi1, eta1 = self.inner
        px = self._profile(x[0], xi0, xi1, "left" in self.sides, "right" in self.sides)
        py = self._profile(x[1], eta0, eta1, "bottom" in self.sides, "top" in self.sides)
        sx = 1 + 1j * self._s0 * px
        sy = 1 + 1j * self._s0 * py
        return ufl.as_matrix(((sx, 0, 0), (0, sy, 0), (0, 0, 1)))

    def physical_weight(self, x):
        xi0, eta0, xi1, eta1 = self.inner
        tol = 1e-9 * max(xi1 - xi0, eta1 - eta0)
        inside = ufl.And(ufl.And(ufl.ge(x[0], xi0 - tol), ufl.le(x[0], xi1 + tol)),
                         ufl.And(ufl.ge(x[1], eta0 - tol), ufl.le(x[1], eta1 + tol)))
        return ufl.conditional(inside, 1.0, 0.0)

    def describe(self) -> dict:
        return {"type": "cartesian_pml", "thickness_um": self.d, "order": self.order,
                "reflection": self.reflection, "sides": list(self.sides), "n_background": self.n_b,
                "n_transverse": self.n_transverse if self.n_transverse is not None else "auto",
                "n_transverse_used": self.n_t_used, "sigma0": self.sigma0, "inner_box_um": list(self.inner)}


def make_pml(spec: dict | None, outer) -> CartesianPML | None:
    """Build a :class:`CartesianPML` from a ``geometry.pml`` block and the domain bounding box."""
    if not spec:
        return None
    return CartesianPML(outer, float(spec["thickness"]), int(spec.get("order", 2)),
                        float(spec.get("reflection", 1e-8)), spec.get("sides", PML_SIDES),
                        spec.get("n_background"), spec.get("strength"), spec.get("quadrature_degree"),
                        spec.get("n_transverse", "auto"))


def make_transform(spec: dict | None) -> CoordinateTransform:
    if not spec or spec.get("type", "identity") == "identity":
        return Identity()
    if spec["type"] == "stretch":
        return DiagonalStretch(complex(spec.get("sx", 1.0)), complex(spec.get("sy", 1.0)))
    raise ValueError(f"unknown transform {spec['type']!r}")
