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
