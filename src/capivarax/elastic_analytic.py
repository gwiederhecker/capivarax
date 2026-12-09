r"""Exact elastic modes of a free isotropic circular rod (Pochhammer-Chree), the acoustic benchmark.

A rod of radius ``a`` (Lame constants ``lambda, mu``, density ``rho``) in vacuum, displacement
``u exp(i(q z - Omega t))``.  The displacement is built from three Helmholtz potentials,

.. math::

    \mathbf u = \nabla\phi + \nabla\times(\psi\hat z) + \nabla\times\nabla\times(\chi\hat z),

    \phi = f(r)\cos n\theta,\quad \psi = g(r)\sin n\theta,\quad \chi = -i\,h(r)\cos n\theta
    \quad(\times e^{iqz}),

with ``f`` a Bessel function of transverse wavenumber ``p^2 = Omega^2/c_L^2 - q^2`` and ``g, h``
of ``s^2 = Omega^2/c_T^2 - q^2`` (``J_n`` when the square is positive, ``I_n`` when it is
negative).  Free surface: ``sigma_rr = sigma_rtheta = sigma_rz = 0`` at ``r = a``.  With the
``cos/sin`` choice above every entry of the 3x3 traction matrix is real (derived symbolically,
``f'' `` eliminated with Bessel's equation):

==============  =============================================  ===============================  ==========================
row \\ column    phi (f, p)                                     psi (g, s)                        chi (h, s)
==============  =============================================  ===============================  ==========================
sigma_rr        ``-(lam (p2+q2) + 2 mu p2) f + 2mu n2 f/a2       ``2 mu n (g'/a - g/a2)``          ``2 mu q (n2 h/a2 - s2 h
                - 2 mu f'/a``                                                                     - h'/a)``
sigma_rtheta    ``2 mu n (f/a2 - f'/a)``                         ``mu (s2 g - 2 n2 g/a2 + 2g'/a)`` ``2 mu n q (h/a2 - h'/a)``
sigma_rz / i    ``2 mu q f'``                                    ``mu n q g / a``                  ``mu (q2 - s2) h'``
==============  =============================================  ===============================  ==========================

For ``n = 0`` the torsional family (``psi`` alone: ``s a J_0(s a) = 2 J_1(s a)`` plus the
non-dispersive ``T(0,1)``, ``Omega = c_T q``) decouples from the longitudinal one (rows rr, rz and
columns phi, chi).  ``n = 1`` is the flexural family (each root a degenerate pair in the full
cross-section), ``n >= 2`` higher-order families.

Radial functions are scaled as ``J_n(k r)/k^n`` (``I_n(kappa r)/kappa^n``), which is analytic in
``k^2`` and nonzero at ``k = 0``, so the characteristic function is continuous across the bulk
lines ``Omega = c_T q`` and ``Omega = c_L q``.  The remaining trivial zero on ``Omega = c_T q``
(two columns become parallel there for ``n = 1``) is excluded from the root list.
"""

from __future__ import annotations

from math import factorial

import numpy as np
from scipy.optimize import brentq
from scipy.special import iv, jv

__all__ = ["IsotropicElastic", "rod_char", "rod_frequencies", "rod_dispersion"]


class IsotropicElastic:
    """Isotropic solid from Voigt ``c11, c44`` (or ``c12``) in Pa and density in kg/m^3."""

    def __init__(self, c11: float, c44: float, rho: float):
        self.c11, self.c44, self.rho = float(c11), float(c44), float(rho)
        self.mu = self.c44
        self.lam = self.c11 - 2 * self.c44

    @classmethod
    def from_voigt(cls, C: np.ndarray, rho: float) -> "IsotropicElastic":
        C = np.asarray(C, float)
        return cls(C[0, 0], C[3, 3], rho)

    @property
    def c_long(self) -> float:  # m/s
        return float(np.sqrt(self.c11 / self.rho))

    @property
    def c_shear(self) -> float:
        return float(np.sqrt(self.c44 / self.rho))

    @property
    def young(self) -> float:
        lam, mu = self.lam, self.mu
        return mu * (3 * lam + 2 * mu) / (lam + mu)

    @property
    def c_bar(self) -> float:
        """Thin-rod extensional velocity sqrt(E/rho)."""
        return float(np.sqrt(self.young / self.rho))


def _bscaled(nu: int, k2: float, r: float) -> float:
    """``J_nu(k r)/k^nu`` for ``k^2 >= 0``, ``I_nu(kappa r)/kappa^nu`` for ``k^2 = -kappa^2 < 0``."""
    if abs(k2) * r * r < 1e-12:
        return r**nu / (2**nu * factorial(nu))
    if k2 > 0:
        k = np.sqrt(k2)
        return float(jv(nu, k * r) / k**nu)
    k = np.sqrt(-k2)
    return float(iv(nu, k * r) / k**nu)


def _radial(n: int, k2: float, a: float) -> tuple[float, float]:
    """``(f(a), f'(a))`` of the scaled radial function of order ``n``."""
    f = _bscaled(n, k2, a)
    if n == 0:
        return f, -k2 * _bscaled(1, k2, a)
    return f, _bscaled(n - 1, k2, a) - n * f / a


def _matrix(omega: float, q: float, n: int, a: float, m: IsotropicElastic) -> np.ndarray:
    """Traction matrix (rows rr, r-theta, rz; columns phi, psi, chi). Units: SI with a in m."""
    lam, mu = m.lam, m.mu
    p2 = omega**2 / m.c_long**2 - q**2
    s2 = omega**2 / m.c_shear**2 - q**2
    f, f1 = _radial(n, p2, a)
    g, g1 = _radial(n, s2, a)
    h, h1 = _radial(n, s2, a)
    a2, n2, q2 = a * a, n * n, q * q
    A = np.empty((3, 3))
    A[0, 0] = -(lam * (p2 + q2) + 2 * mu * p2) * f + 2 * mu * n2 * f / a2 - 2 * mu * f1 / a
    A[1, 0] = 2 * mu * n * (f / a2 - f1 / a)
    A[2, 0] = 2 * mu * q * f1
    A[0, 1] = 2 * mu * n * (g1 / a - g / a2)
    A[1, 1] = mu * (s2 * g - 2 * n2 * g / a2 + 2 * g1 / a)
    A[2, 1] = mu * n * q * g / a
    A[0, 2] = 2 * mu * q * (n2 * h / a2 - s2 * h - h1 / a)
    A[1, 2] = 2 * mu * n * q * (h / a2 - h1 / a)
    A[2, 2] = mu * (q2 - s2) * h1
    return A


def rod_char(omega: float, q: float, n: int, a: float, m: IsotropicElastic, family: str = "auto") -> float:
    """Real characteristic function whose zeros in ``omega`` (rad/s) are the rod modes.

    ``q`` in 1/m, ``a`` in m.  ``family``: ``'L'`` (longitudinal, n = 0), ``'T'`` (torsional,
    n = 0) or ``'auto'`` (3x3 determinant, n >= 1).  Columns are normalised so the function is
    O(1) and dimensionless.
    """
    A = _matrix(omega, q, n, a, m)
    if n == 0:
        if family == "T":
            return A[1, 1] / (m.mu / a**2)
        if family != "L":
            raise ValueError("n = 0: family must be 'L' or 'T'")
        s2 = omega**2 / m.c_shear**2 - q**2
        B = A[np.ix_([0, 2], [0, 2])].copy()
        # chi column is proportional to s^2 for n = 0 (trivial zero at s = 0): divide it out
        B[:, 1] /= s2 if abs(s2) * a * a > 1e-10 else np.nan
        if not np.isfinite(B).all():
            B = A[np.ix_([0, 2], [0, 2])].copy()
            B[:, 1] /= 1e-10 / a**2
        return float(np.linalg.det(B) / (m.mu**2 / a**4 * max(1.0, (q * a) ** 2)))
    return float(np.linalg.det(A) / (m.mu**3 / a**6 * max(1.0, (q * a) ** 4)))


def rod_frequencies(q: float, n: int, a: float, m: IsotropicElastic, omega_max: float,
                    family: str = "auto", samples: int = 4000) -> np.ndarray:
    """All roots ``omega`` (rad/s) in ``(0, omega_max]`` at axial wavenumber ``q`` (1/m)."""
    # The determinant has a degenerate zero at Omega = 0 (p = s, the potentials collapse), whose
    # round-off sign changes are not modes: start the scan at 1e-3 c_T q.
    om = np.linspace(max(omega_max * 1e-6, 1e-3 * m.c_shear * q), omega_max, samples)
    vals = np.array([rod_char(w, q, n, a, m, family) for w in om])
    roots = []
    bulk = [m.c_shear * q, m.c_long * q]
    for i in range(len(om) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if not (np.isfinite(v0) and np.isfinite(v1)) or np.sign(v0) * np.sign(v1) >= 0:
            continue
        w = brentq(lambda x: rod_char(x, q, n, a, m, family), om[i], om[i + 1], xtol=1e-14 * omega_max, rtol=1e-14)
        if any(abs(w - b) < 1e-7 * omega_max for b in bulk):
            continue  # trivial zero on a bulk line (not a mode)
        roots.append(w)
    if n == 0 and family == "T" and q * m.c_shear <= omega_max:
        roots.append(q * m.c_shear)  # T(0,1): u_theta = r, non-dispersive
    return np.array(sorted(roots))


def rod_dispersion(q_values, n: int, a: float, m: IsotropicElastic, f_max_hz: float, family: str = "auto"):
    """Frequencies (Hz) of every branch below ``f_max_hz`` for each ``q`` (1/m): list of arrays."""
    return [rod_frequencies(q, n, a, m, 2 * np.pi * f_max_hz, family) / (2 * np.pi) for q in q_values]
