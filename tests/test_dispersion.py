"""GVD, resonator D_int and nonlinear gamma."""

import numpy as np
import pytest

from capivarax.dispersion import C0, dispersion_table, resonator_dispersion, wavelength_grid
from capivarax.materials import Material, MaterialLibrary, OpticalModel, builtin_library, make_model

from conftest import make_solver


def test_wavelength_grid():
    g = wavelength_grid({"start": 1.5, "stop": 1.6, "step": 0.02})
    assert len(g) == 6 and np.isclose(g[-1], 1.6)
    assert wavelength_grid(1.55) == [1.55]


def _poly_beta(omega, w0, b0, b1, b2, b3):
    x = omega - w0
    return b0 + b1 * x + b2 * x**2 / 2 + b3 * x**3 / 6, b1 + b2 * x + b3 * x**2 / 2


def test_dispersion_table_and_dint_on_cubic_beta():
    """beta(omega) a cubic polynomial: beta2, beta3 and the D_k are exact; D_int exact vs Taylor."""
    w0 = 2 * np.pi * C0 / 1.55e-6
    b0, b1, b2, b3 = 7.4e6, 2.1 / C0, -100e-27, 0.5e-39  # SI: 1/m, s/m, s^2/m, s^3/m
    wl = np.linspace(1.40, 1.72, 81)
    om = 2 * np.pi * C0 / (wl * 1e-6)
    beta, beta1 = _poly_beta(om, w0, b0, b1, b2, b3)
    tab = dispersion_table(wl, beta * 1e-6, beta1 * C0)
    mid = slice(3, -3)
    x = tab["omega_rad_per_s"][mid] - w0
    assert np.allclose(tab["beta2_ps2_per_km"][mid], (b2 + b3 * x) * 1e27, rtol=1e-5)
    assert np.allclose(tab["beta3_ps3_per_km"][mid], b3 * 1e39, rtol=1e-3)
    R = 100.0
    res = resonator_dispersion(tab, 1.55, radius_um=R, mu_max=50)
    k = 1 / (R * 1e-6)
    D1 = k / b1
    D2 = -(k**2) * b2 / b1**3
    D3 = k**3 * (3 * b2**2 - b1 * b3) / b1**5
    assert np.isclose(res["D1_over_2pi_Hz"] * 2 * np.pi, D1, rtol=1e-8)
    assert np.isclose(res["D2_over_2pi_Hz"] * 2 * np.pi, D2, rtol=1e-4)
    assert np.isclose(res["D3_over_2pi_Hz"] * 2 * np.pi, D3, rtol=1e-2)
    # exact D_int: invert beta(omega) = beta0 + k mu directly
    from scipy.optimize import brentq

    for mu in (-40, -10, 10, 40):
        wm = brentq(lambda w: _poly_beta(w, w0, b0, b1, b2, b3)[0] - (b0 + k * mu), om.min(), om.max())
        dint = (wm - w0 - D1 * mu) / (2 * np.pi * 1e9)
        j = res["mu"].index(mu)
        assert abs(res["Dint_over_2pi_GHz_exact"][j] - dint) < 1e-4 * max(1.0, abs(dint))
    # FSR route gives the same length
    res2 = resonator_dispersion(tab, 1.55, fsr_GHz=res["FSR_GHz"], mu_max=5)
    assert np.isclose(res2["round_trip_length_um"], 2 * np.pi * R, rtol=1e-8)


def test_sellmeier_three_terms():
    m1 = make_model({"model": "formula", "formula": 1,
                     "coefficients": [0, 0.6961663, 0.0684043, 0.4079426, 0.1162414, 0.8974794, 9.896161]})
    m2 = make_model({"model": "sellmeier", "B": [0.6961663, 0.4079426, 0.8974794],
                     "C": [0.0684043**2, 0.1162414**2, 9.896161**2]})
    for wl in (0.6, 1.0, 1.55, 2.5):
        assert np.isclose(m1.n(wl), m2.n(wl))


def test_n2_from_library():
    lib = builtin_library()
    assert np.isclose(lib["Si3N4"].n2_at(1.55), 2.4e-19)
    assert np.isclose(lib["Si"].n2_at(1.55), 4.84e-18)
    with pytest.warns(UserWarning):
        assert np.isclose(lib["SiO2"].n2_at(1.55), 2.74e-20)  # held at the last tabulated value
    assert lib["Air"].n2_at(1.55) == 0.0


SELL = {"model": "sellmeier", "B": [0.6961663, 0.4079426, 0.8974794],
        "C": [0.0684043**2, 0.1162414**2, 9.896161**2]}


def _filled_box_lib(n2=2.0e-20):
    return MaterialLibrary([Material("glass", OpticalModel.from_dict({"type": "isotropic", "n": SELL}), n2=n2)])


@pytest.mark.slow
def test_gamma_te10_filled_box():
    """PEC box filled with a Kerr medium: TE10 (E = Ey sin(pi x/a)) has
    gamma = 1.5 k0^3 n2 n^2 / (beta^2 a b) exactly (scalar, Ez = 0)."""
    a, b, wl = 2.0, 1.0, 1.55
    s = make_solver({"domain": {"shape": "rectangle", "center": [a / 2, b / 2], "width": a, "height": b,
                                "material": "glass"}, "mesh": {"size": 0.08}}, _filled_box_lib())
    md = s.solve_wavelength(wl, 1)[0]
    g = s.nonlinear_gamma(md)["gamma_per_W_per_m"]
    k0, beta = 2 * np.pi / wl * 1e6, md.beta.real * 1e6
    n_sq = make_model(SELL).eps(wl).real
    exact = 1.5 * k0**3 * 2.0e-20 * n_sq / (beta**2 * a * b * 1e-12)
    assert abs(g / exact - 1) < 1e-4


@pytest.mark.slow
def test_gvd_filled_box_matches_analytic():
    """Sellmeier-filled PEC box: beta(omega) = sqrt(eps(omega) omega^2/c^2 - (pi/a)^2) analytically.
    The FEM sweep (tracking + Hellmann-Feynman n_g + finite differences) reproduces beta2, beta3."""
    a, b = 2.0, 1.0
    s = make_solver({"domain": {"shape": "rectangle", "center": [a / 2, b / 2], "width": a, "height": b,
                                "material": "glass"}, "mesh": {"size": 0.1}}, _filled_box_lib())
    wls = wavelength_grid({"start": 1.45, "stop": 1.65, "step": 0.01})
    track = s.track(wls, start_mode=0, num_modes=2)
    assert min(m.data["overlap"] for m in track[1:]) > 0.999
    tab = dispersion_table(wls, [m.beta for m in track], [m.data["group_index"] for m in track])
    m = make_model(SELL)
    kc = np.pi / (a * 1e-6)

    def beta_exact(om):
        lam = 2 * np.pi * C0 / om * 1e6
        eps = np.array([m.eps(x).real for x in np.atleast_1d(lam)])
        return np.sqrt(eps * om**2 / C0**2 - kc**2)

    om = tab["omega_rad_per_s"]
    h = 1e-3 * om
    b1 = (beta_exact(om + h) - beta_exact(om - h)) / (2 * h)
    b2 = (beta_exact(om + h) - 2 * beta_exact(om) + beta_exact(om - h)) / h**2
    mid = slice(2, -2)
    assert np.allclose(tab["beta1_s_per_m"][mid], b1[mid], rtol=2e-5)
    assert np.allclose(tab["beta2_ps2_per_km"][mid], b2[mid] * 1e27, rtol=2e-2)


@pytest.mark.slow
def test_silica_nanowire_against_exact_he11():
    """Air-clad pure-silica nanowire (Malitson Sellmeier, radius 0.5 um, contrast ~0.44):
    tracked FEM sweep vs the exact vector HE11 eigenvalue equation (validation/silica_nanowire.py)."""
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
    from silica_nanowire import exact_table, fem_track

    wls = wavelength_grid({"start": 1.45, "stop": 1.65, "step": 0.025})
    tab, track, _ = fem_track(wls, 0.5, degree=3)
    ex = exact_table(tab["wavelength_um"], 0.5)
    assert np.max(np.abs(tab["neff"] - ex["neff"])) < 1e-6
    assert np.max(np.abs(tab["group_index"] - ex["ng"])) < 1e-5
    mid = slice(3, -3)
    assert np.max(np.abs(tab["beta2_ps2_per_km"][mid] - ex["beta2"][mid])) < 0.5
    assert np.max(np.abs(tab["beta3_ps3_per_km"][mid] / ex["beta3"][mid] - 1)) < 2e-3


def test_kerr_coupling_rate_in_resonator_block():
    """g = hbar omega gamma v_g^2 / L at the pump and per mode number; rank-1 weights (g_mu/g0)^(1/4)."""
    from capivarax.dispersion import HBAR, kerr_coupling_rate

    w0 = 2 * np.pi * C0 / 1.55e-6
    wl = np.linspace(1.40, 1.72, 81)
    om = 2 * np.pi * C0 / (wl * 1e-6)
    beta, beta1 = _poly_beta(om, w0, 7.4e6, 2.1 / C0, -100e-27, 0.5e-39)
    tab = dispersion_table(wl, beta * 1e-6, beta1 * C0)
    tab["gamma_per_W_per_m"] = 1.0 + 0.5 * (tab["omega_rad_per_s"] - w0) / w0  # 1/(W m), smooth
    R = 100.0
    L = 2 * np.pi * R * 1e-6
    res = resonator_dispersion(tab, 1.55, radius_um=R, mu_max=40)
    vg = C0 / 2.1  # n_g = C0 * beta1 = 2.1 at the pump
    assert np.isclose(res["g0_over_2pi_Hz"] * 2 * np.pi, HBAR * w0 * 1.0 * vg**2 / L, rtol=1e-6)
    om_mu = np.asarray(res["frequency_THz"]) * 2 * np.pi * 1e12
    ok = np.isfinite(om_mu)
    x = (om_mu[ok] - w0)
    ng_mu = C0 * (2.1 / C0 - 100e-27 * x + 0.5e-39 * x**2 / 2)
    g_mu = kerr_coupling_rate(om_mu[ok], 1.0 + 0.5 * x / w0, ng_mu, L)
    assert np.allclose(np.asarray(res["g_over_2pi_Hz"])[ok] * 2 * np.pi, g_mu, rtol=1e-4)
    g0 = res["g0_over_2pi_Hz"] * 2 * np.pi
    assert np.allclose(np.asarray(res["kerr_weight"])[ok], (g_mu / g0) ** 0.25, rtol=1e-4)
    del tab["gamma_per_W_per_m"]
    assert "g0_over_2pi_Hz" not in resonator_dispersion(tab, 1.55, radius_um=R, mu_max=5)


@pytest.mark.slow
def test_kerr_overlaps_te10_filled_box():
    """PEC box filled with a Kerr medium: TE10 has one profile at every frequency, so with unit-power
    fields K_{mu nu eta rho} = 1.5 n^2 n2 sqrt(prod k_i / beta_i) / (a b) exactly (complex phase
    removed by the gauge), and the four-mode coupling is exactly rank-1."""
    a, b = 2.0, 1.0
    s = make_solver({"domain": {"shape": "rectangle", "center": [a / 2, b / 2], "width": a, "height": b,
                                "material": "glass"}, "mesh": {"size": 0.08}}, _filled_box_lib())
    wls = [1.30, 1.55, 1.80, 1.45]
    mds = [s.solve_wavelength(wl, 1)[0] for wl in wls]
    for md in mds:
        md.u.x.array[:] *= np.exp(1j * 0.7 * md.wavelength)  # arbitrary phases: the gauge must undo them
    quartets = [(0, 1, 1, 2), (3, 0, 2, 1), (0, 0, 1, 1), (2, 2, 2, 2)]
    K, _ = s.kerr_overlap_integrals(mds, quartets, chi3_wavelength=1.55, reference=1)
    n_sq = make_model(SELL).eps(1.55).real
    kb = np.array([(2 * np.pi / md.wavelength) / md.beta.real for md in mds])
    for q, k in zip(quartets, K):
        exact = 1.5 * n_sq * 2.0e-20 * np.sqrt(np.prod(kb[list(q)])) / (a * b * 1e-12)
        assert abs(k / exact - 1) < 2e-4, (q, k, exact)


@pytest.mark.slow
def test_kerr_overlaps_api_diagonal_and_rank1(tmp_path):
    """api: the diagonal coupling equals hbar omega gamma v_g^2 / L with the mode's own gamma, and in
    the filled box the rank-1 rule is exact."""
    from capivarax import api
    from capivarax.dispersion import HBAR

    a, b = 2.0, 1.0
    cfg = {"geometry": {"domain": {"shape": "rectangle", "center": [a / 2, b / 2], "width": a, "height": b,
                                   "material": "glass"}, "mesh": {"size": 0.1}},
           "materials": {"define": {"glass": {"optical": {"type": "isotropic", "n": 1.45},
                                              "nonlinear": {"n2": 2.0e-20}}}},
           "wavelength": 1.55, "solver": {"num_modes": 1, "boundary": "pec"}}
    sim = api.optical(cfg, base_dir=str(tmp_path))
    modes = [sim.solve(wl, 1)[0] for wl in (1.40, 1.55, 1.70)]
    r = sim.kerr_overlaps(modes, [(0, 1, 1, 2), (1, 1, 1, 1), (0, 0, 2, 2)], reference=1, radius_um=50)
    L = 2 * np.pi * 50e-6
    p = modes[1].properties
    vg = C0 / p["group_index"]
    om = 2 * np.pi * C0 / 1.55e-6
    assert np.isclose(r["g_over_2pi_Hz"][1].real * 2 * np.pi, HBAR * om * p["gamma_per_W_per_m"] * vg**2 / L,
                      rtol=1e-6)
    assert np.isclose(r["gamma_per_W_per_m"][1], p["gamma_per_W_per_m"], rtol=1e-9)
    assert np.max(np.abs(r["rank1_error"])) < 1e-4
    assert np.max(np.abs(np.asarray(r["g_over_2pi_Hz"]).imag)) < 1e-6 * np.max(np.abs(r["g_over_2pi_Hz"]))
