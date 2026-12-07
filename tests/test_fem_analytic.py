"""FEM validation against closed-form or transcendental-equation results."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import iv, jv, jvp, kv, kvp

from brillouinx import rotations as rot
from brillouinx.materials import MaterialLibrary, builtin_library

from conftest import const_material, make_solver

pytestmark = pytest.mark.slow


def test_pec_box_diagonal_anisotropy():
    """Homogeneous biaxial filling of a PEC box: Ey(x)-only modes beta^2 = eps_y k0^2 - (m pi/a)^2."""
    lib = MaterialLibrary([const_material("bi", principal=(1.5, 1.7, 1.6))])
    a, b, wl = 2.0, 1.0, 1.0
    s = make_solver({"domain": {"shape": "rectangle", "width": a, "height": b, "material": "bi"},
                     "mesh": {"size": 0.1}}, lib)
    modes = s.solve_wavelength(wl, 6)
    k0 = 2 * np.pi / wl
    neff = np.array([m.neff.real for m in modes])
    for m in (1, 2, 3):
        exact = np.sqrt(1.7**2 - (m * np.pi / a / k0) ** 2)
        assert np.min(np.abs(neff - exact)) < 1e-5
    # group index of the Ey m=1 mode: n_g = eps_y / n_eff (no material dispersion)
    md = modes[int(np.argmin(np.abs(neff - np.sqrt(1.7**2 - (np.pi / a / k0) ** 2))))]
    assert abs(s.group_index(md) - 1.7**2 / md.neff.real) < 1e-5


@pytest.mark.parametrize("theta", [0.0, 25.0, 60.0])
def test_tilted_uniaxial_parallel_plate(theta):
    """c-axis tilted by theta in the x-z plane (eps_xz != 0): PEC walls at x = 0, a; PMC at top/bottom.

    Hy(x)-polarised modes: beta^2 = (eta_zz k0^2 - eta_zz^2 (m pi/a)^2) / (eta_xx eta_zz - eta_xz^2),
    eta = eps^-1.  Exercises the transverse-longitudinal tensor coupling exactly.
    """
    no, ne = 2.2, 2.0
    R = rot.axis_angle("y", theta)
    eps = R @ np.diag([no**2, no**2, ne**2]) @ R.T
    lib = MaterialLibrary([const_material("tilt", eps=eps)])
    a, b, wl = 1.5, 0.2, 1.55
    s = make_solver({"domain": {"shape": "rectangle", "center": [a / 2, b / 2], "width": a, "height": b,
                                "material": "tilt"}, "mesh": {"size": 0.05}}, lib,
                    boundary={"default": "pec", "top": "pmc", "bottom": "pmc"})
    modes = s.solve_wavelength(wl, 3)
    k0 = 2 * np.pi / wl
    eta = np.linalg.inv(eps)
    for m in range(3):
        b2 = (eta[2, 2] * k0**2 - eta[2, 2] ** 2 * (m * np.pi / a) ** 2) / (eta[0, 0] * eta[2, 2] - eta[0, 2] ** 2)
        exact = np.sqrt(b2) / k0
        assert abs(modes[m].neff.real - exact) < 2e-6, (m, modes[m].neff, exact)


def _slab_te(eps_yy, nc, h, k0):
    f = lambda n: np.sqrt(eps_yy - n**2) * k0 * np.tan(np.sqrt(eps_yy - n**2) * k0 * h) - np.sqrt(n**2 - nc**2) * k0
    lo, hi = nc + 1e-9, min(np.sqrt(eps_yy), nc + (np.sqrt(eps_yy) - nc)) - 1e-9
    grid = np.linspace(lo, hi, 4000)
    vals = f(grid)
    roots = [brentq(f, grid[i], grid[i + 1]) for i in range(len(grid) - 1)
             if np.sign(vals[i]) != np.sign(vals[i + 1]) and abs(vals[i]) < 50 and abs(vals[i + 1]) < 50]
    return max(roots)


def _slab_tm(exx, ezz, nc, h, k0):
    def f(n):
        kx = np.sqrt(ezz * (1 - n**2 / exx)) * k0
        g = np.sqrt(n**2 - nc**2) * k0
        return kx / ezz * np.tan(kx * h) - g / nc**2
    lo, hi = nc + 1e-9, np.sqrt(exx) - 1e-9
    grid = np.linspace(lo, hi, 4000)
    vals = f(grid)
    roots = [brentq(f, grid[i], grid[i + 1]) for i in range(len(grid) - 1)
             if np.sign(vals[i]) != np.sign(vals[i + 1]) and abs(vals[i]) < 50 and abs(vals[i + 1]) < 50]
    return max(roots)


@pytest.mark.parametrize("orientation", ["x-cut-y-prop", "z-cut-x-prop", "y-cut-z-prop"])
def test_linbo3_slab_te_tm(orientation):
    """Symmetric LiNbO3 slab (|x| < h) in SiO2 with a named crystal cut: TE sees eps_yy, TM sees eps_xx, eps_zz."""
    lib = builtin_library()
    wl, h, W, H = 1.55, 0.35, 5.0, 0.2
    k0 = 2 * np.pi / wl
    geom = {"domain": {"shape": "rectangle", "width": W, "height": H, "material": "SiO2"},
            "regions": [{"name": "slab", "shape": "rectangle", "width": 2 * h, "height": H,
                         "material": "LiNbO3", "orientation": orientation, "mesh_size": 0.025}],
            "mesh": {"size": 0.08}}
    e = lib["LiNbO3"].eps_lab(wl, orientation).real
    nc = lib["SiO2"].eps_crystal(wl)[0, 0].real ** 0.5
    # TE: PEC everywhere (fields independent of y, Ex = Ez = 0)
    s = make_solver(geom, lib)
    te = s.solve_wavelength(wl, 1)[0]
    assert abs(te.neff.real - _slab_te(e[1, 1], nc, h, k0)) < 2e-6
    # TM: PMC on top/bottom
    s = make_solver(geom, lib, boundary={"default": "pec", "top": "pmc", "bottom": "pmc"})
    tm = s.solve_wavelength(wl, 1)[0]
    assert abs(tm.neff.real - _slab_tm(e[0, 0], e[2, 2], nc, h, k0)) < 2e-6


def _fiber_modes(n1, n2, a, wl, R=None):
    """Exact HE11, TE01, TM01 effective indices of a step-index fibre (Snyder & Love, ch. 12).

    With ``R`` given, TE01/TM01 include a PEC wall at r = R (cladding field K + c I with
    E_phi(R) = 0 for TE, E_z(R) = 0 for TM); HE11 is for the unbounded fibre.
    """
    k0 = 2 * np.pi / wl
    V = k0 * a * np.sqrt(n1**2 - n2**2)

    def uw(n):
        b = n * k0
        return a * np.sqrt(k0**2 * n1**2 - b**2), a * np.sqrt(b**2 - k0**2 * n2**2)

    Rp = (R / a) if R else None

    def te(n):
        u, w = uw(n)
        c = -kv(1, w * Rp) / iv(1, w * Rp) if Rp else 0.0
        return u * jv(0, u) * (kv(1, w) + c * iv(1, w)) - w * jv(1, u) * (-kv(0, w) + c * iv(0, w))

    def tm(n):
        u, w = uw(n)
        c = kv(0, w * Rp) / iv(0, w * Rp) if Rp else 0.0
        return n2**2 * u * jv(0, u) * (kv(1, w) + c * iv(1, w)) - n1**2 * w * jv(1, u) * (-kv(0, w) + c * iv(0, w))

    def hybrid(n, nu=1):
        u, w = uw(n)
        Jt = jvp(nu, u) / (u * jv(nu, u))
        Kt = kvp(nu, w) / (w * kv(nu, w))
        return (Jt + Kt) * (n1**2 * Jt + n2**2 * Kt) - nu**2 * n**2 * (1 / u**2 + 1 / w**2) ** 2

    def top_root(f):
        grid = np.linspace(n2 + 1e-7, n1 - 1e-7, 20000)
        vals = np.array([f(x) for x in grid])
        roots = [brentq(f, grid[i], grid[i + 1]) for i in range(len(grid) - 1)
                 if np.sign(vals[i]) != np.sign(vals[i + 1])
                 and abs(f(0.5 * (grid[i] + grid[i + 1]))) < abs(vals[i]) + abs(vals[i + 1])]
        return max(roots)

    return V, {"HE11": top_root(hybrid), "TE01": top_root(te), "TM01": top_root(tm)}


def test_step_index_fibre_vector_modes():
    n1, n2, a, wl, R = 2.0, 1.45, 0.5, 1.55, 2.5
    V, exact = _fiber_modes(n1, n2, a, wl, R)
    assert 2.405 < V < 3.83
    lib = MaterialLibrary([const_material("core", n=n1), const_material("clad", n=n2)])
    s = make_solver({"domain": {"shape": "circle", "radius": R, "material": "clad"},
                     "regions": [{"name": "core", "shape": "circle", "radius": a, "material": "core",
                                  "mesh_size": 0.04}],
                     "mesh": {"size": 0.2, "order": 2}}, lib, degree=2)
    modes = s.solve_wavelength(wl, 6)
    neff = sorted([m.neff.real for m in modes], reverse=True)
    # HE11 (x2 degenerate), then TE01, HE21 (x2), TM01 in some order
    assert abs(neff[0] - exact["HE11"]) < 1e-5 and abs(neff[1] - exact["HE11"]) < 1e-5
    assert np.min(np.abs(np.array(neff[2:]) - exact["TE01"])) < 1e-5
    assert np.min(np.abs(np.array(neff[2:]) - exact["TM01"])) < 1e-5
