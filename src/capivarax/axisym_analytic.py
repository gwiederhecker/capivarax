r"""Exact modes of an infinite circular cylinder with no axial variation (``k_axis = 0``): the
benchmarks of the cylindrical (axisymmetric) coordinate system.

A cylinder whose axis is the rotation axis and which is infinite (and uniform) along it has
modes ``f(r) exp(i m phi)`` that do not depend on the axial coordinate.  In the meridional
cross-section of the cylindrical solvers (mesh ``x = r``, ``y`` = axial) such a cylinder is a strip
``r < a`` of any height; the right conditions on the top and bottom planes ``y = const`` select the
fields that are uniform in ``y``:

Optics (``E, H ~ exp(i(m phi - omega t))``, layers of index ``n_j``):

* ``TM`` (``E`` along the axis, ``E = E_y y^``, ``H`` in the ``r-phi`` plane): ``psi = E_y`` solves
  Bessel's equation of order ``m`` with ``k_j = n_j k0``; ``psi`` and ``psi'`` continuous; a PEC
  wall has ``psi = 0``.  ``E`` is normal to the planes ``y = const``: **PEC top and bottom**.
* ``TE`` (``H = H_y y^``, ``E`` in the ``r-phi`` plane): ``psi = H_y``; ``psi`` and ``psi'/n^2``
  continuous; a PEC wall has ``psi' = 0`` (``E_phi = 0``).  ``E`` is tangential to the planes,
  ``H`` normal: **PMC top and bottom**.

At a fixed wavelength the eigenvalue is the (in general non-integer) order ``nu = m``; with an
open (radiating) exterior ``nu`` is complex (``Im nu > 0``, outgoing ``H^(1)_nu``) and needs
Bessel functions of complex order (``mpmath``).

Elasticity (isotropic, ``u ~ exp(i(m phi - Omega t))``, ``Omega`` sought for integer ``m``):

* plane strain (``u_y = 0``, ``u_r, u_phi`` uniform in ``y``): Pochhammer-Chree at ``q = 0`` restricted
  to the potentials ``phi, psi`` and the tractions ``sigma_rr, sigma_rphi``; **symmetric** top and
  bottom (``u_y = 0``, roller).
* anti-plane shear (``u = u_y(r) y^``): ``J_m'(Omega a / c_T) = 0`` for a free rod;
  **antisymmetric** top and bottom (``u_r = u_phi = 0``).  A rod (``c_T1``, ``mu_1``) in an unbounded
  matrix (``c_T2``, ``mu_2``) radiates: ``mu_1 k_1 J_m'(k_1 a) H_m(k_2 a) = mu_2 k_2 H_m'(k_2 a)
  J_m(k_1 a)`` with complex ``Omega`` (``Im Omega < 0``).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import h1vp, hankel1, jn_zeros, jnp_zeros, jv, jvp, yv, yvp

from .elastic_analytic import IsotropicElastic, _matrix

__all__ = ["cylinder_optical_det", "cylinder_orders", "cylinder_order_complex", "cylinder_resonance_k0",
           "rod_plane_strain_char", "rod_plane_strain_frequencies", "rod_antiplane_frequencies",
           "rod_antiplane_leaky"]


# ----------------------------------------------------------------------------------------- optics
def _bessel(kind: str, nu, z, deriv: bool):
    """J/Y/H1 of (real or complex) order ``nu``; mpmath for complex order."""
    if np.iscomplexobj(nu) and abs(np.imag(nu)) > 0:
        import mpmath as mp

        nu_m, z_m = mp.mpc(nu), mp.mpc(z)
        f = {"J": mp.besselj, "Y": mp.bessely, "H": mp.hankel1}[kind]
        if deriv:
            return complex(0.5 * (f(nu_m - 1, z_m) - f(nu_m + 1, z_m)))
        return complex(f(nu_m, z_m))
    nu = float(np.real(nu))
    if kind == "J":
        return jvp(nu, z) if deriv else jv(nu, z)
    if kind == "Y":
        return yvp(nu, z) if deriv else yv(nu, z)
    return h1vp(nu, z) if deriv else hankel1(nu, z)


def cylinder_optical_det(nu, k0: float, radii: Sequence[float], indices: Sequence[float], pol: str,
                         r_inner: float | None = None, r_outer: float | None = None) -> complex:
    """Characteristic determinant in the order ``nu`` of concentric layers.

    ``radii`` are the interfaces (``a_1 < a_2 < ...``), ``indices`` the ``len(radii) + 1`` layer
    indices (innermost first); an entry may be a triple ``(n_r, n_y, n_phi)`` for a layer whose
    permittivity is diagonal in the local frame (uniaxial with the optic axis along the rotation
    axis ``y``, or along ``r``/``phi`` with co-rotating crystal axes).  TM then sees ``n_y``; TE
    solves ``H'' + H'/r + (n_phi^2 k0^2 - nu^2 n_phi^2 / (n_r^2 r^2)) H = 0`` (order
    ``nu n_phi / n_r``, wavenumber ``n_phi k0``) with ``H'/n_phi^2`` continuous.  ``r_inner``: PEC wall closing the innermost layer (``None``: the
    layer contains the axis, regular ``J`` only); ``r_outer``: PEC wall closing the outermost layer
    (``None``: outgoing ``H^(1)``, open resonator).  ``pol``: ``TM`` (``E_y``) or ``TE`` (``H_y``).
    """
    pol = pol.upper()
    nl = len(indices)
    assert nl == len(radii) + 1
    kinds = []
    for j in range(nl):
        if j == 0 and r_inner is None:
            kinds.append(["J"])
        elif j == nl - 1 and r_outer is None:
            kinds.append(["H"])
        else:
            kinds.append(["J", "Y"])
    cols = [(j, k) for j in range(nl) for k in kinds[j]]
    ncol = len(cols)
    rows = []

    trip = [tuple(n) if np.ndim(n) else (n, n, n) for n in indices]

    def layer(j):
        nr, ny, nphi = trip[j]
        if pol == "TM":
            return ny * k0, nu, 1.0
        return nphi * k0, nu * nphi / nr, 1.0 / nphi**2

    def val(j, k, r, d):
        kk, order, _ = layer(j)
        return _bessel(k, order, kk * r, d) * (kk if d else 1.0)

    def wall(j, r):
        row = np.zeros(ncol, complex)
        for c, (jj, k) in enumerate(cols):
            if jj == j:
                row[c] = val(j, k, r, pol == "TE")
        return row

    if r_inner is not None:
        rows.append(wall(0, r_inner))
    for i, a in enumerate(radii):
        r1 = np.zeros(ncol, complex)
        r2 = np.zeros(ncol, complex)
        for c, (j, k) in enumerate(cols):
            if j not in (i, i + 1):
                continue
            sgn = 1.0 if j == i else -1.0
            w = layer(j)[2]
            r1[c] = sgn * val(j, k, a, False)
            r2[c] = sgn * w * val(j, k, a, True) / k0
        rows += [r1, r2]
    if r_outer is not None:
        rows.append(wall(nl - 1, r_outer))
    M = np.array(rows)
    M = M / np.maximum(np.abs(M).max(axis=0), 1e-300)[None, :]
    return complex(np.linalg.det(M))


def cylinder_orders(k0: float, radii, indices, pol: str, r_inner: float, r_outer: float,
                    nu_min: float, nu_max: float, samples: int = 4000) -> np.ndarray:
    """All real orders ``nu`` in ``[nu_min, nu_max]`` of a cylinder closed by PEC walls (descending)."""
    def f(nu):
        return cylinder_optical_det(nu, k0, radii, indices, pol, r_inner, r_outer).real

    grid = np.linspace(nu_min, nu_max, samples)
    vals = np.array([f(v) for v in grid])
    roots = []
    for i in range(len(grid) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
            x = brentq(f, grid[i], grid[i + 1], xtol=1e-13, rtol=1e-15)
            # reject poles (sign change through infinity): |f| small at a true root
            if abs(f(x)) < 1e-6 * max(abs(vals[i]), abs(vals[i + 1]), 1e-300) or abs(f(x)) < 1e-8:
                roots.append(x)
    return np.array(sorted(roots, reverse=True))


def cylinder_order_complex(nu_guess: complex, k0: float, radii, indices, pol: str,
                           r_inner: float | None = None, tol: float = 1e-12, max_it: int = 60) -> complex:
    """Complex order of an open (radiating) cylinder by a complex secant from ``nu_guess``."""
    def f(nu):
        return cylinder_optical_det(complex(nu) + 1e-300j, k0, radii, indices, pol, r_inner, None)

    x0 = complex(nu_guess) + 1e-9j
    x1 = x0 + 1e-4
    f0, f1 = f(x0), f(x1)
    for _ in range(max_it):
        if f1 == f0:
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
        if abs(x1 - x0) < tol * abs(x1):
            return x1
    raise RuntimeError(f"no convergence near {nu_guess}")


def cylinder_resonance_k0(m: int, radii, indices, pol: str, r_inner: float | None, r_outer: float,
                          k0_min: float, k0_max: float, samples: int = 4000) -> np.ndarray:
    """Resonant ``k0`` (1/um) of integer order ``m`` in ``[k0_min, k0_max]`` (PEC-closed cylinder)."""
    def f(k0):
        return cylinder_optical_det(float(m), k0, radii, indices, pol, r_inner, r_outer).real

    grid = np.linspace(k0_min, k0_max, samples)
    vals = np.array([f(v) for v in grid])
    out = []
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] < 0:
            x = brentq(f, grid[i], grid[i + 1], xtol=1e-14, rtol=1e-15)
            if abs(f(x)) < 1e-8:
                out.append(x)
    return np.array(out)


# --------------------------------------------------------------------------------------- elastic
def rod_plane_strain_char(omega: float, n: int, a: float, mat: IsotropicElastic, family: str = "auto") -> float:
    """Free rod, ``q = 0``, in-plane (``u_y = 0``) family of order ``n`` (SI units).

    ``n = 0`` splits into ``family='radial'`` (breathing, ``phi`` only) and ``'torsional'``
    (``psi`` only); ``n >= 1`` is the 2x2 determinant of the tractions ``sigma_rr, sigma_rphi``."""
    A = _matrix(omega, 0.0, n, a, mat)
    s = mat.mu / a**2
    if n == 0:
        if family == "radial":
            return float(A[0, 0] / s)
        if family == "torsional":
            return float(A[1, 1] / s)
        raise ValueError("n = 0: family must be 'radial' or 'torsional'")
    return float(np.linalg.det(A[:2, :2]) / s**2)


def rod_plane_strain_frequencies(n: int, a: float, mat: IsotropicElastic, f_max_hz: float,
                                 samples: int = 6000) -> np.ndarray:
    """Plane-strain eigenfrequencies (Hz, ascending, excluding 0) of a free rod of radius ``a`` (m)."""
    om_max = 2 * np.pi * f_max_hz
    fams = ("radial", "torsional") if n == 0 else ("auto",)
    roots = []
    for fam in fams:
        om = np.linspace(om_max * 1e-4, om_max, samples)
        v = np.array([rod_plane_strain_char(w, n, a, mat, fam) for w in om])
        for i in range(len(om) - 1):
            if v[i] * v[i + 1] < 0:
                roots.append(brentq(lambda x: rod_plane_strain_char(x, n, a, mat, fam), om[i], om[i + 1],
                                    xtol=1e-14 * om_max, rtol=1e-15))
    return np.array(sorted(roots)) / (2 * np.pi)


def rod_antiplane_frequencies(n: int, a: float, mat: IsotropicElastic, count: int) -> np.ndarray:
    """Anti-plane (``u_y``) eigenfrequencies (Hz) of a free rod: ``J_n'(Omega a / c_T) = 0``
    (``n = 0``: the zero frequency rigid translation is left out)."""
    z = jnp_zeros(n, count) if n > 0 else jn_zeros(1, count)  # J_0' = -J_1
    return z * mat.c_shear / a / (2 * np.pi)


def rod_antiplane_leaky(n: int, a: float, core: IsotropicElastic, matrix: IsotropicElastic,
                        omega_guess: complex, tol: float = 1e-13, max_it: int = 80) -> complex:
    """Complex ``Omega`` (rad/s, ``Im < 0``) of an anti-plane mode of a rod (radius ``a``, m) in an
    unbounded matrix (outgoing ``H^(1)_n``)."""
    def f(w):
        k1, k2 = w / core.c_shear, w / matrix.c_shear
        return (core.mu * k1 * jvp(n, k1 * a) * hankel1(n, k2 * a)
                - matrix.mu * k2 * h1vp(n, k2 * a) * jv(n, k1 * a)) / (core.mu / a)

    x0 = complex(omega_guess)
    x1 = x0 * (1 + 1e-5)
    f0, f1 = f(x0), f(x1)
    for _ in range(max_it):
        if f1 == f0:
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
        if abs(x1 - x0) < tol * abs(x1):
            return x1
    raise RuntimeError(f"no convergence near {omega_guess}")
