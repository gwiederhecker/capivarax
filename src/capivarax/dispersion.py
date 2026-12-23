r"""Waveguide dispersion (beta_k) and microresonator integrated dispersion (D_int).

Input: a tracked mode sampled on a wavelength grid, each sample carrying ``beta`` and the
Hellmann-Feynman group index ``n_g`` (material dispersion included, see
:meth:`capivarax.solver.OpticalModeSolver.group_index`).

* ``beta_1 = n_g / c`` exactly at every sample; ``beta_2, beta_3, beta_4`` are derivatives of
  the interpolating polynomial of ``beta_1(omega)`` through the 7 nearest samples (centred in
  the interior, one-sided near the ends, where accuracy is lower).
* ``D = -(2 pi c / lambda^2) beta_2`` (ps/(nm km)).

Ring/microresonator of round-trip length ``L`` (``L = 2 pi R``, or from the FSR at the pump):
resonances satisfy ``beta(omega_mu) L = 2 pi (m0 + mu)``.  With the pump on resonance,

    D_1 = 2 pi / (L beta_1),            D_2 = -(2 pi / L)^2 beta_2 / beta_1^3,
    D_3 = (2 pi / L)^3 (3 beta_2^2 - beta_1 beta_3) / beta_1^5,
    D_int(mu) = omega_mu - omega_0 - D_1 mu  (= D_2 mu^2/2 + D_3 mu^3/6 + ...).

``D_int`` is also computed *exactly* (no Taylor truncation) by solving
``beta(omega_mu) = beta(omega_0) + 2 pi mu / L`` on a cubic spline of the sampled ``beta(omega)``;
``mu`` whose resonance falls outside the swept band are reported as NaN.

Kerr coupling rate of the Lugiato-Lefever equation (photon-number units, ``|A|^2`` = intracavity
photons, ``dA/dt = ... + i g |A|^2 A``): for a ring treated as a straight guide,

    g(omega) = hbar omega gamma(omega) v_g(omega)^2 / L,

exact for the vector (Afshar-Monro) ``gamma`` and equal to ``hbar omega^2 c n2 / (n0^2 V_eff)`` in the
scalar limit; ``v_g`` comes from the Hellmann-Feynman group index, so material dispersion is included.
The comb's per-mode couplings follow the factorised (rank-1) rule
``g_{mu nu eta rho} ~ g0 w_mu w_nu w_eta w_rho`` with ``w_mu = (g(omega_mu) / g0)^(1/4)``
(the photon-number-conserving form; exact quartets: :meth:`capivarax.api.OpticalSimulation.kerr_overlaps`).

Approximation: the ring is treated as a straight guide of length ``L`` (no bend-induced
change of the mode); a bent-guide solver (conformal map, again a coordinate transform) is
the natural refinement.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

C0 = 299_792_458.0  # m/s
HBAR = 1.054571817e-34  # J s

__all__ = ["C0", "HBAR", "wavelength_grid", "dispersion_table", "resonator_dispersion", "kerr_coupling_rate"]


def wavelength_grid(spec: Any) -> list[float]:
    """``1.55`` | ``[1.5, 1.55]`` | ``{start: 1.4, stop: 1.7, step: 0.01}`` (um, inclusive stop)."""
    if isinstance(spec, dict):
        a, b, h = float(spec["start"]), float(spec["stop"]), float(spec["step"])
        if h <= 0 or b < a:
            raise ValueError("wavelength sweep needs start <= stop and step > 0")
        n = int(np.floor((b - a) / h + 1e-9)) + 1
        return [a + i * h for i in range(n)]
    if isinstance(spec, (list, tuple)):
        return [float(w) for w in spec]
    return [float(spec)]


def _local_poly_derivatives(x, y, window: int = 7):
    """1st-3rd derivatives of y(x) from the interpolating polynomial through the ``window``
    nearest samples (degree window-1; centred where possible, one-sided at the ends).
    For smooth beta_1(omega) this is far more accurate than nested 3-point differences."""
    n = len(x)
    d = np.full((3, n), np.nan)
    w = min(window, n)
    if w < 3:
        return d
    for i in range(n):
        lo = min(max(i - w // 2, 0), n - w)
        xs = x[lo : lo + w]
        scale = (xs[-1] - xs[0]) / 2 or 1.0
        t = (xs - x[i]) / scale
        p = np.polynomial.polynomial.Polynomial.fit(t, y[lo : lo + w], w - 1, domain=[-1, 1], window=[-1, 1])
        for k in range(1, 4):
            if k < w:
                d[k - 1, i] = p.deriv(k)(0.0) / scale**k
    return d[0], d[1], d[2]


def dispersion_table(wl_um, beta_per_um, ng, window: int = 7) -> dict[str, np.ndarray]:
    """beta_k in SI from samples of beta(lambda) and group index; returns arrays sorted by omega.

    beta_2..beta_4 come from local interpolating polynomials of beta_1(omega) through ``window``
    samples (see :func:`_local_poly_derivatives`)."""
    wl = np.asarray(wl_um, float) * 1e-6
    beta = np.real(np.asarray(beta_per_um, complex)) * 1e6
    ng = np.asarray(ng, float)
    omega = 2 * np.pi * C0 / wl
    o = np.argsort(omega)
    omega, wl, beta, ng = omega[o], wl[o], beta[o], ng[o]
    beta1 = ng / C0
    beta2, beta3, beta4 = _local_poly_derivatives(omega, beta1, window)
    D = -2 * np.pi * C0 / wl**2 * beta2
    return {
        "wavelength_um": wl * 1e6,
        "omega_rad_per_s": omega,
        "frequency_THz": omega / (2 * np.pi) / 1e12,
        "beta_per_m": beta,
        "neff": beta / (omega / C0),
        "group_index": ng,
        "beta1_s_per_m": beta1,
        "beta2_ps2_per_km": beta2 * 1e27,
        "beta3_ps3_per_km": beta3 * 1e39,
        "beta4_ps4_per_km": beta4 * 1e51,
        "D_ps_per_nm_km": D * 1e6,
    }


def kerr_coupling_rate(omega_rad_per_s, gamma_per_W_per_m, group_index, length_m):
    """LLE Kerr coupling ``g = hbar omega gamma v_g^2 / L`` (rad/s per photon) of a ring of round-trip
    length ``L`` treated as a straight guide; ``gamma`` in 1/(W m), ``v_g = c / n_g``."""
    om = np.asarray(omega_rad_per_s, float)
    vg = C0 / np.asarray(group_index, float)
    return HBAR * om * np.asarray(gamma_per_W_per_m, float) * vg**2 / float(length_m)


def resonator_dispersion(table: dict[str, np.ndarray], pump_wavelength_um: float,
                         radius_um: float | None = None, fsr_GHz: float | None = None,
                         length_um: float | None = None, mu_max: int = 100) -> dict[str, Any]:
    """D_1, D_2, D_3 at the pump and D_int(mu), Taylor and exact, from a :func:`dispersion_table`.

    When the table has ``gamma_per_W_per_m`` (a material with ``n2``), also the Kerr coupling rate:
    ``g0_over_2pi_Hz`` at the pump, ``g_over_2pi_Hz`` and the rank-1 weights ``kerr_weight``
    ``w_mu = (g(omega_mu)/g0)^(1/4)`` per mode number (``omega_mu`` from the exact D_int; NaN outside
    the band), see :func:`kerr_coupling_rate`."""
    omega = table["omega_rad_per_s"]
    beta = table["beta_per_m"]
    if len(omega) < 4:
        raise ValueError("need at least 4 wavelength samples for resonator dispersion")
    bspl = CubicSpline(omega, beta)
    wp = 2 * np.pi * C0 / (pump_wavelength_um * 1e-6)
    if not (omega[0] <= wp <= omega[-1]):
        raise ValueError("pump wavelength outside the swept band")

    def at(key, scale):
        arr = table[key] / scale
        ok = np.isfinite(arr)
        return float(CubicSpline(omega[ok], arr[ok])(wp))

    b1 = at("beta1_s_per_m", 1.0)
    b2 = at("beta2_ps2_per_km", 1e27)
    b3 = at("beta3_ps3_per_km", 1e39)
    if length_um is not None:
        L = length_um * 1e-6
    elif radius_um is not None:
        L = 2 * np.pi * radius_um * 1e-6
    elif fsr_GHz is not None:
        L = 1.0 / (b1 * fsr_GHz * 1e9)
    else:
        raise ValueError("resonator needs radius_um, length_um or fsr_GHz")
    k = 2 * np.pi / L
    D1 = k / b1
    D2 = -(k**2) * b2 / b1**3
    D3 = k**3 * (3 * b2**2 - b1 * b3) / b1**5
    bp = float(bspl(wp))
    mus = np.arange(-mu_max, mu_max + 1)
    exact = np.full(mus.shape, np.nan)
    for i, mu in enumerate(mus):
        target = bp + k * mu
        f = lambda w: float(bspl(w)) - target  # noqa: E731
        if f(omega[0]) * f(omega[-1]) < 0:
            exact[i] = brentq(f, omega[0], omega[-1], xtol=1e-6) - wp - D1 * mu
    taylor = D2 * mus**2 / 2 + D3 * mus**3 / 6
    two_pi = 2 * np.pi
    omega_mu = wp + D1 * mus + exact
    kerr: dict[str, Any] = {}
    gam = np.asarray(table.get("gamma_per_W_per_m", []), float)
    if gam.size == omega.size and np.isfinite(gam).sum() >= 4:
        ok = np.isfinite(gam)
        g = kerr_coupling_rate(omega[ok], gam[ok], table["group_index"][ok], L)
        gspl = CubicSpline(omega[ok], g)
        lo, hi = omega[ok][0], omega[ok][-1]
        if lo <= wp <= hi:
            g0 = float(gspl(wp))
            inside = np.isfinite(omega_mu) & (omega_mu >= lo) & (omega_mu <= hi)
            g_mu = np.full(mus.shape, np.nan)
            g_mu[inside] = gspl(omega_mu[inside])
            kerr = {
                "g0_over_2pi_Hz": g0 / two_pi,
                "g_over_2pi_Hz": (g_mu / two_pi).tolist(),
                "kerr_weight": (np.abs(g_mu / g0) ** 0.25).tolist(),
            }
    return {
        "pump_wavelength_um": pump_wavelength_um,
        "round_trip_length_um": L * 1e6,
        "FSR_GHz": D1 / two_pi / 1e9,
        "D1_over_2pi_Hz": D1 / two_pi,
        "D2_over_2pi_Hz": D2 / two_pi,
        "D3_over_2pi_Hz": D3 / two_pi,
        "mu": mus.tolist(),
        "Dint_over_2pi_GHz_exact": (exact / two_pi / 1e9).tolist(),
        "Dint_over_2pi_GHz_taylor": (taylor / two_pi / 1e9).tolist(),
        "frequency_THz": (omega_mu / two_pi / 1e12).tolist(),
        **kerr,
        "note": "straight-guide approximation of the ring (no bend correction)",
    }
