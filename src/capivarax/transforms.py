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

* :class:`CartesianPML`: rectangular perfectly matched layer (complex coordinate
  stretch ``s_x(x)``, ``s_y(y)`` in an outer frame of the rectangular domain).
* :class:`CylindricalPML`: circular (radial) perfectly matched layer, an annulus
  ``r > r_0`` with complex radial stretch (circular or rectangular domain).

Both define ``map(x)`` (the complex-stretched transverse coordinates), so they can be
the inner part of a composite with a twist.

Transforms may define ``setup(mesh)`` (called once by the solver) and
``set_wavelength(wl)`` (called before every assembly), and
``physical_weight(x)``, a UFL indicator of the physical (non-PML) region used to
restrict power integrals in the post-processing.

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

import numpy as np
import ufl

__all__ = ["CoordinateTransform", "Identity", "DiagonalStretch", "CartesianPML", "CylindricalPML", "Helicoidal",
           "Composite", "Cylindrical", "cylindrical_part", "axisymmetric_tensor_error", "make_transform", "make_pml", "make_twist", "twist_rate", "PML_SIDES"]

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

    def pml_part(self):
        """The perfectly matched layer in this transform (itself, a part of a composite, or None)."""
        return self if self.name == "pml" else None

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

    def setup(self, mesh) -> None:
        for p in self.parts:
            p.setup(mesh)

    def set_wavelength(self, wl: float, **context) -> None:
        for p in self.parts:
            p.set_wavelength(wl, **context)

    def physical_weight(self, x):
        w = 1.0
        for p in self.parts:
            pw = p.physical_weight(x)
            w = pw if isinstance(w, float) and w == 1.0 else (w if isinstance(pw, float) and pw == 1.0 else w * pw)
        return w

    def pml_part(self):
        return next((p for p in self.parts if p.pml_part() is not None), None)

    @property
    def quadrature_degree(self):
        degs = [getattr(p, "quadrature_degree", None) for p in self.parts]
        degs = [d for d in degs if d]
        return max(degs) if degs else None

    @property
    def twist_rate(self) -> float:
        return sum(p.twist_rate for p in self.parts)

    def describe(self) -> dict[str, Any]:
        return {"type": self.name, "parts": [p.describe() for p in self.parts]}


class Cylindrical(CoordinateTransform):
    r"""Axisymmetric (body-of-revolution) resonator: the cross-section is a meridional half-plane.

    Mesh coordinates ``(xi1, xi2) = (r + x_a, y)``: ``r = xi1 - x_a`` the distance from the
    rotation axis (parallel to ``y``, through ``x = x_a``), ``y`` the axial coordinate; the third
    coordinate is the arc length at the reference radius, ``xi3 = R phi``.  The lab point is

    .. math:: X = r\cos\phi,\quad Y = y,\quad Z = r\sin\phi ,

    so at ``phi = 0`` the local frame ``(r^, y^, phi^)`` is the lab ``(x, y, z)`` and the
    cross-section looks exactly like a straight guide propagating along ``z``.  In the local
    orthonormal frame ``J = diag(1, 1, r/R)`` (scale factors ``h_r = h_y = 1``, ``h_phi = r`` per
    unit ``phi``), so with transformation optics

    .. math:: \tilde\varepsilon = \frac{r}{R}\,\mathrm{diag}(1, 1, R/r)\,\varepsilon_{loc}\,
              \mathrm{diag}(1, 1, R/r),

    ``eps_loc = Q(phi)^T eps Q(phi)`` the tensor in the local frame.  It must not depend on
    ``phi`` (axisymmetry): either the lab tensor is invariant under rotations about ``y``
    (isotropic, or uniaxial with the optic axis along the rotation axis) or the crystal axes
    co-rotate (``tensor_frame: local``).  Fields ``~ exp(i beta xi3) = exp(i m phi)``: the solver's
    ``beta`` is ``m / R``, the azimuthal order is ``m = beta R`` and ``n_eff = m / (k0 R)``.

    Composed with a PML (``Composite(Cylindrical, pml)``, PML inner), ``r`` in ``J`` becomes the
    complex-stretched radius ``r~ = map(xi)_1 - x_a``: a radial layer stretches both the radial
    derivative (``s_r``) and the hoop factor (``r~/r``), an axial layer only ``s_y``.
    """

    name = "cylindrical"

    def __init__(self, axis: float = 0.0, reference_radius: float = 1.0, tensor_frame: str = "lab"):
        self.axis = float(axis)
        self.R = float(reference_radius)
        self.tensor_frame = tensor_frame
        if self.R <= 0:
            raise ValueError("reference_radius must be > 0")

    @classmethod
    def from_spec(cls, spec: dict) -> "Cylindrical":
        return cls(spec.get("axis", 0.0), spec["reference_radius"], spec.get("tensor_frame", "lab"))

    def radius(self, x):
        return x[0] - self.axis

    def jacobian(self, x):
        return ufl.as_matrix(((1, 0, 0), (0, 1, 0), (0, 0, self.radius(x) / self.R)))

    def describe(self) -> dict[str, Any]:
        return {"type": self.name, "axis_x_um": self.axis, "reference_radius_um": self.R,
                "tensor_frame": self.tensor_frame,
                "eigenvalue": "beta = m / reference_radius (m the azimuthal order); n_eff = m / (k0 R)"}


def cylindrical_part(t: CoordinateTransform) -> "Cylindrical | None":
    """The :class:`Cylindrical` map in ``t`` (itself or a part of a composite), or ``None``."""
    if isinstance(t, Cylindrical):
        return t
    for p in getattr(t, "parts", []):
        if isinstance(p, Cylindrical):
            return p
    return None


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def axisymmetric_tensor_error(T: np.ndarray) -> float:
    """Relative change of a 3x3 (rank 2) or 6x6 (Voigt stiffness) tensor under rotations about ``y``.

    Zero for a tensor that an axisymmetric structure (axis ``y``) can carry in the lab frame."""
    from .rotations import rotate_voigt_stiffness

    T = np.asarray(T)
    scale = max(float(np.abs(T).max()), 1e-300)
    err = 0.0
    for th in (0.3, 0.9, 1.7, 2.6):
        R = _rot_y(th)
        Tr = R @ T @ R.T if T.shape == (3, 3) else rotate_voigt_stiffness(T, R)
        err = max(err, float(np.abs(Tr - T).max()) / scale)
    return err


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

    def _integral(self, xi, lo, hi, lo_on, hi_on):
        """int_0^xi of the profile, so that the stretched coordinate is xi + i sigma0 * this."""
        q, m1 = 0, self.order + 1
        if hi_on:
            q = q + self.d / m1 * (ufl.max_value(xi - hi, 0) / self.d) ** m1
        if lo_on:
            q = q - self.d / m1 * (ufl.max_value(lo - xi, 0) / self.d) ** m1
        return q

    def map(self, x):
        """Complex-stretched transverse coordinates ``x~(xi)`` (for a composite with a twist)."""
        xi0, eta0, xi1, eta1 = self.inner
        qx = self._integral(x[0], xi0, xi1, "left" in self.sides, "right" in self.sides)
        qy = self._integral(x[1], eta0, eta1, "bottom" in self.sides, "top" in self.sides)
        return ufl.as_vector((x[0] + 1j * self._s0 * qx, x[1] + 1j * self._s0 * qy))

    def physical_weight(self, x):
        xi0, eta0, xi1, eta1 = self.inner
        tol = 1e-9 * max(xi1 - xi0, eta1 - eta0)
        inside = ufl.And(ufl.And(ufl.ge(x[0], xi0 - tol), ufl.le(x[0], xi1 + tol)),
                         ufl.And(ufl.ge(x[1], eta0 - tol), ufl.le(x[1], eta1 + tol)))
        return ufl.conditional(inside, 1.0, 0.0)

    def describe(self) -> dict:
        return {"type": "cartesian_pml", "shape": "rectangular", "thickness_um": self.d, "order": self.order,
                "reflection": self.reflection, "sides": list(self.sides), "n_background": self.n_b,
                "n_transverse": self.n_transverse if self.n_transverse is not None else "auto",
                "n_transverse_used": self.n_t_used, "sigma0": self.sigma0, "inner_box_um": list(self.inner)}


class CylindricalPML(CartesianPML):
    r"""Circular PML: complex radial stretch in the annulus ``r_0 < r`` about ``center``.

    ``r~ = r + i sigma_0 int_{r_0}^{r} ((r' - r_0)/d)^m dr'``, ``x~ = c + (x - c) r~/r``, so

    .. math:: J = s_r\, \hat r \hat r^T + (\tilde r / r)\, \hat\phi \hat\phi^T + \hat z \hat z^T,
              \qquad s_r = 1 + i \sigma_0 ((r - r_0)/d)^m.

    The radiation of a round structure meets the layer at normal incidence in the transverse
    plane everywhere, unlike the rectangular frame (oblique at the corners), and a circular domain
    wastes no area in the corners.  ``sigma_0`` follows the same rule as :class:`CartesianPML`
    (target reflection, ``n_transverse: auto`` for grazing leaky radiation).  With a circular
    domain of radius ``R`` the layer is ``R - d < r < R``; with a rectangular domain
    ``r_0 = min(w, h)/2 - d`` by default and the corners beyond ``r_0 + d`` keep a growing
    profile (stronger absorption, still reflectionless in the continuum).
    """

    def __init__(self, center, inner_radius: float, thickness: float, order: int = 2, reflection: float = 1e-8,
                 n_background: float | None = None, strength: float | None = None,
                 quadrature_degree: int | None = None, n_transverse: float | str | None = "auto"):
        self.quadrature_degree = quadrature_degree
        self.center = tuple(map(float, center))
        self.r0 = float(inner_radius)
        self.d = float(thickness)
        if self.r0 <= 0:
            raise ValueError("PML thicker than the domain (inner radius <= 0)")
        self.order = int(order)
        self.reflection = float(reflection)
        self.sides = ()
        self.n_b = None if n_background in (None, "auto") else float(n_background)
        self.n_transverse = None if n_transverse in (None, "auto") else float(n_transverse)
        self.n_t_used = None
        self.strength = None if strength is None else float(strength)
        self._s0 = None
        self.sigma0 = self.strength

    def _polar(self, x):
        dx, dy = x[0] - self.center[0], x[1] - self.center[1]
        r = ufl.real(ufl.sqrt(dx * dx + dy * dy))  # real: UFL treats sqrt as complex in complex mode
        rs = ufl.max_value(r, 1e-12 * self.r0)  # the centre lies inside r0, where J = I anyway
        rho = ufl.max_value(r - self.r0, 0) / self.d
        return dx, dy, rs, rho

    def _ratio(self, rs, rho):
        """r~/r."""
        return 1 + 1j * self._s0 * self.d / (self.order + 1) * rho ** (self.order + 1) / rs

    def jacobian(self, x):
        if self._s0 is None:
            raise RuntimeError("CylindricalPML.setup(mesh) must be called before use")
        dx, dy, rs, rho = self._polar(x)
        sr = 1 + 1j * self._s0 * rho**self.order
        t = self._ratio(rs, rho)
        nx, ny = dx / rs, dy / rs
        return ufl.as_matrix(((sr * nx * nx + t * ny * ny, (sr - t) * nx * ny, 0),
                              ((sr - t) * nx * ny, sr * ny * ny + t * nx * nx, 0),
                              (0, 0, 1)))

    def map(self, x):
        dx, dy, rs, rho = self._polar(x)
        t = self._ratio(rs, rho)
        return ufl.as_vector((self.center[0] + dx * t, self.center[1] + dy * t))

    def physical_weight(self, x):
        dx, dy = x[0] - self.center[0], x[1] - self.center[1]
        return ufl.conditional(ufl.le(dx * dx + dy * dy, (self.r0 * (1 + 1e-9)) ** 2), 1.0, 0.0)

    def describe(self) -> dict:
        return {"type": "cylindrical_pml", "shape": "circular", "thickness_um": self.d, "order": self.order,
                "reflection": self.reflection, "center_um": list(self.center), "inner_radius_um": self.r0,
                "n_background": self.n_b,
                "n_transverse": self.n_transverse if self.n_transverse is not None else "auto",
                "n_transverse_used": self.n_t_used, "sigma0": self.sigma0}


def make_pml(spec: dict | None, outer, domain_shape: dict | None = None) -> CartesianPML | None:
    """Build the PML of a ``geometry.pml`` block.

    ``outer`` is the domain bounding box ``(x0, y0, x1, y1)``; ``domain_shape`` the domain's shape
    dict (needed for a circular PML in a circular domain).
    """
    if not spec:
        return None
    common = dict(order=int(spec.get("order", 2)), reflection=float(spec.get("reflection", 1e-8)),
                  n_background=spec.get("n_background"), strength=spec.get("strength"),
                  quadrature_degree=spec.get("quadrature_degree"), n_transverse=spec.get("n_transverse", "auto"))
    d = float(spec["thickness"])
    shape = str(spec.get("shape", "rectangular")).lower()
    if shape == "rectangular":
        return CartesianPML(outer, d, sides=spec.get("sides", PML_SIDES), **common)
    if shape != "circular":
        raise ValueError(f"geometry.pml.shape must be rectangular or circular, got {shape!r}")
    x0, y0, x1, y1 = map(float, outer)
    ds = domain_shape or {}
    center = spec.get("center") or ds.get("center") or [(x0 + x1) / 2, (y0 + y1) / 2]
    r0 = spec.get("inner_radius")
    if r0 is None:
        if ds.get("shape") == "circle":
            r0 = float(ds["radius"]) - d
        else:
            r0 = min(x1 - x0, y1 - y0) / 2 - d
    return CylindricalPML(center, float(r0), d, **common)


def make_transform(spec: dict | None) -> CoordinateTransform:
    if not spec or spec.get("type", "identity") == "identity":
        return Identity()
    if spec["type"] == "stretch":
        return DiagonalStretch(complex(spec.get("sx", 1.0)), complex(spec.get("sy", 1.0)))
    if spec["type"] == "helicoidal":
        return make_twist(spec)
    raise ValueError(f"unknown transform {spec['type']!r}")
