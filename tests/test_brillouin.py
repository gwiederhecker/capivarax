"""Brillouin gain: tensor rotation, phase matching, static-deformation check of the overlap formula,
silica rod backward SBS (paper values), map files adding up to the reported components."""

import json
import os

import numpy as np
import pytest
import ufl
from dolfinx import fem

from capivarax.brillouin import (COMPONENTS, MB_COMPONENTS, BrillouinCoupling, gain_spectrum, lorentzian,
                                 phase_matching_wavenumber, photoelastic_lab)
from capivarax.elastic import ElasticMode, ElasticModeSolver, ElasticSettings
from capivarax.forms import build_forms
from capivarax.rotations import euler
from capivarax.runner import build_problem, run

SILICA = {"crystal_class": "isotropic", "optical": {"type": "isotropic", "n": 1.45},
          "acoustic": {"density": 2203, "stiffness_voigt": {"c11": 78.57e9, "c12": 16.09e9},
                       "photoelastic_voigt": {"p11": 0.121, "p12": 0.27, "p44": -0.0745}}}


def test_photoelastic_rotation():
    p = np.zeros((6, 6))
    p[:3, :3] = 0.27
    np.fill_diagonal(p[:3, :3], 0.121)
    p[3, 3] = p[4, 4] = p[5, 5] = -0.0745
    P0 = photoelastic_lab(p, np.eye(3))
    R = euler("ZXZ", [10, 40, 70])
    np.testing.assert_allclose(photoelastic_lab(p, R), P0, atol=1e-14)  # isotropic: invariant
    assert P0[0, 0, 1, 2] == 0 and P0[1, 2, 1, 2] == pytest.approx(-0.0745)
    # anisotropic: rotating the strain with R gives the rotated response
    pa = np.arange(36.0).reshape(6, 6) / 100
    S = np.array([[0.1, 0.02, -0.03], [0.02, -0.05, 0.04], [-0.03, 0.04, 0.07]])
    Pc, Pl = photoelastic_lab(pa, np.eye(3)), photoelastic_lab(pa, R)
    lab = np.einsum("ijkl,kl->ij", Pl, R @ S @ R.T)
    np.testing.assert_allclose(lab, R @ np.einsum("ijkl,kl->ij", Pc, S) @ R.T, atol=1e-13)


def test_phase_matching_and_lineshape():
    assert phase_matching_wavenumber(5.0, -4.0, "backward") == pytest.approx(9.0)
    assert phase_matching_wavenumber(5.0, 4.0, "backward") == pytest.approx(9.0)
    assert phase_matching_wavenumber(5.0, 4.5, "forward") == pytest.approx(0.5)
    assert lorentzian(10.0, 10.0, 1000) == 1.0
    assert lorentzian(10.005, 10.0, 1000) == pytest.approx(0.5)  # half width = f / (2 Q)
    c = [{"frequency_GHz": 10.0, "gain_over_Qm_per_W_per_m": 0.01, "mechanical_q": 500}]
    assert gain_spectrum([10.0], c)[0] == pytest.approx(5.0)


def _problem(region, core=SILICA, h=0.08):
    region = {**region, "material": "Core", "mesh_size": h}
    cfg = {"materials": {"library": ["builtin"], "define": {"Core": core, "Clad": {"optical": {"type": "isotropic", "n": 1.3}}}},
           "geometry": {"domain": {"shape": "rectangle", "center": [0, 0], "width": 4, "height": 4, "material": "Clad"},
                        "regions": [region], "mesh": {"size": 0.3, "order": 2}},
           "solver": {"element": {"family": "N1curl", "degree": 2}}}
    opt = build_problem(cfg)
    ela = ElasticModeSolver(opt.bundle, opt.lib, ElasticSettings(degree=2))
    return opt, ela


def _ufun(x):
    g = np.exp(-(x[0] ** 2 + x[1] ** 2) / 0.8)
    return np.vstack([(0.3 + 0.5 * x[0] + 0.2 * x[1] ** 2) * g, (-0.2 + 0.4 * x[0] * x[1] + 0.3 * x[1]) * g,
                      (0.25 + 0.3 * x[0] - 0.4 * x[1]) * g])


@pytest.mark.parametrize("case", ["isotropic", "rotated_biaxial"])
def test_static_deformation_matches_overlap(case):
    """q = 0, real displacement xi*u: d beta/d xi from moving the mesh and perturbing eps in the material
    equals (k0/4) times the (photoelastic + roto-optic + moving-boundary) overlap of the mode with itself."""
    if case == "isotropic":
        opt, ela = _problem({"name": "core", "shape": "ellipse", "center": [0, 0], "rx": 0.6, "ry": 0.4})
    else:
        pv = np.array([[-0.021, 0.06, 0.172, -0.052, 0, 0], [0.06, -0.021, 0.172, 0.052, 0, 0],
                       [0.141, 0.141, 0.118, 0, 0, 0], [-0.109, 0.109, 0, 0.121, 0, 0],
                       [0, 0, 0, 0, 0.121, -0.109], [0, 0, 0, 0, -0.052, -0.0405]])
        core = {"optical": {"type": "biaxial", "X": 2.4, "Y": 2.0, "Z": 1.7},
                "acoustic": {"density": 4650, "stiffness_voigt": (np.eye(6) * 60e9 + 20e9).tolist(),
                             "photoelastic_voigt": pv.tolist()}}
        opt, ela = _problem({"name": "core", "shape": "ellipse", "center": [0, 0], "rx": 0.6, "ry": 0.35,
                             "orientation": {"euler": {"seq": "ZXZ", "angles_deg": [23, 37, 51]}}}, core)
    wl = 1.55
    k0 = 2 * np.pi / wl
    p = opt.solve_wavelength(wl, 1)[0]
    uS = fem.Function(ela.V)
    uS.interpolate(_ufun)
    bc = BrillouinCoupling(opt, ela)
    bc.coupling(p, p, ElasticMode(0, 0.0, 1.0, 0.0, uS))
    I = bc.last_integrals
    pred = k0 / 4 * sum(I.values())
    ro = k0 / 4 * sum(v for k, v in I.items() if k.startswith("ro_"))
    if case == "isotropic":
        assert abs(ro) == 0
    else:
        assert abs(ro) > 5e-3 * abs(pred)  # the roto-optic term is exercised
    # finite difference on the deformed structure
    msh = opt.mesh
    ug = fem.Function(fem.functionspace(msh, ("Lagrange", 2, (3,))))
    ug.interpolate(_ufun)
    xi = fem.Constant(msh, np.complex128(0.0))
    eps, P = bc._mats.eps, bc._mats.p
    G = ufl.as_matrix([[ug[i].dx(0), ug[i].dx(1), 0] for i in range(3)])
    Sm, Wm = 0.5 * (G + G.T), 0.5 * (G - G.T)
    deta = P * ufl.as_vector([Sm[k, l] for k in range(3) for l in range(3)])
    Deta = ufl.as_matrix([[deta[3 * i + j] for j in range(3)] for i in range(3)])
    opt.eps_expr = opt.eps_expr + xi * (-eps * Deta * eps + (Wm * eps - eps * Wm)) * bc._mats.solid
    f = build_forms(opt.V, opt.eps_expr, opt.nu_expr, opt.dx)
    opt._forms = {k: fem.form(getattr(f, k)) for k in ("K0", "K1", "K2", "M")}
    x0 = msh.geometry.x.copy()
    disp = _ufun(x0.T).T
    h = 1e-4
    b = []
    for s in (1, -1):
        msh.geometry.x[:] = x0 + s * h * disp
        xi.value = s * h
        b.append(opt.solve_wavelength(wl, 1, n_target=p.neff.real)[0].beta)
    msh.geometry.x[:] = x0
    fd = (b[0] - b[1]) / (2 * h)
    assert abs(fd - pred) < 6e-3 * abs(pred), (fd, pred)


ROD_YAML = os.path.join(os.path.dirname(__file__), "..", "examples", "silica_rod_brillouin.yaml")


@pytest.fixture(scope="module")
def rod_run(tmp_path_factory):
    import yaml

    cfg = yaml.safe_load(open(ROD_YAML))
    cfg["geometry"]["regions"][0]["mesh_size"] = 0.07
    cfg["geometry"]["domain"].update(width=5, height=5)
    cfg["acoustic_solver"]["num_modes"] = 30
    out = tmp_path_factory.mktemp("rod")
    cfg["output"]["directory"] = str(out)
    return run(cfg), str(out), cfg


def test_silica_rod_backward(rod_run):
    r, out, _ = rod_run
    b = r["brillouin"]
    assert b["scattering"] == "backward"
    pump, st = r["optical"]["pump"], r["optical"]["stokes"]
    assert st["beta_per_um"] == pytest.approx(-pump["beta_per_um"])
    assert b["wavenumber_per_um"] == pytest.approx(2 * pump["beta_per_um"])
    assert b["wavenumber_per_um"] == pytest.approx(9.54, abs=0.01)  # paper: beta_m = 9.5 /um at d = 1 um
    modes = b["modes"]
    for c in modes:  # the two forms of the gain agree
        assert c["gain_over_Qm_per_W_per_m"] == pytest.approx(c["gain_check_wolff_over_Qm"], rel=1e-9)
        o = c["overlap_N_per_W_per_m"]
        tot = complex(*o["photoelastic"]) + complex(*o["roto_optic"]) + complex(*o["moving_boundary"])
        assert tot == pytest.approx(complex(*o["total"]))
        pe = sum(complex(*c["photoelastic_components_N_per_W_per_m"][k]) for k in COMPONENTS)
        mb = sum(complex(*c["moving_boundary_components_N_per_W_per_m"][k]) for k in MB_COMPONENTS)
        assert pe == pytest.approx(complex(*o["photoelastic"]))
        assert mb == pytest.approx(complex(*o["moving_boundary"]))
    best = max(modes, key=lambda c: c["gain_over_Qm_per_W_per_m"])
    # AR03 near the bulk longitudinal line (paper Fig. 9d): ~9.2 GHz, G/Qm ~ 3e-2 1/(W m), photoelastic
    assert best["family"] == "L" and best["frequency_GHz"] == pytest.approx(9.22, abs=0.03)
    assert best["gain_over_Qm_per_W_per_m"] == pytest.approx(2.93e-2, rel=0.03)
    ar01 = min((c for c in modes if c["family"] == "L"), key=lambda c: c["frequency_GHz"])
    o = ar01["overlap_N_per_W_per_m"]  # AR01 at d = 1 um: boundary and volume terms nearly cancel
    assert o["moving_boundary"][0] > 0 > o["photoelastic"][0]
    assert abs(o["total"][0]) < 0.25 * o["moving_boundary"][0]
    # files
    sp = np.loadtxt(os.path.join(out, "brillouin_spectrum.csv"), delimiter=",", skiprows=1)
    k = np.argmax(sp[:, 1])
    assert sp[k, 0] == pytest.approx(best["frequency_GHz"], abs=0.01)
    assert sp[k, 1] == pytest.approx(best["gain_peak_per_W_per_m"], rel=0.02)
    assert os.path.exists(os.path.join(out, "fem_pump.npz")) and os.path.exists(os.path.join(out, "fem_stokes.npz"))
    saved = json.load(open(os.path.join(out, "results.json")))
    assert saved["physics"] == "brillouin"


def test_overlap_maps_add_up(rod_run):
    from capivarax.femfield import load

    r, out, _ = rod_run
    best = max(r["brillouin"]["modes"], key=lambda c: c["gain_over_Qm_per_W_per_m"])
    fn = os.path.join(out, best["overlap_file"])
    f = load(fn)
    pe = sum(f.integrate("f_pe_" + c, order=10) for c in COMPONENTS)
    assert pe == pytest.approx(complex(*best["overlap_N_per_W_per_m"]["photoelastic"]), rel=1e-6)
    d = np.load(fn)
    mb = sum(d["mb_" + c].sum() for c in MB_COMPONENTS)
    assert mb == pytest.approx(complex(*best["overlap_N_per_W_per_m"]["moving_boundary"]), rel=1e-9)


def test_backward_stokes_solve_equals_mirror(rod_run):
    """The Stokes field from the backward eigenproblem gives the same gains as the mirrored forward mode."""
    _, _, cfg = rod_run
    tot = {}
    for how in ("mirror", "solve"):
        c = json.loads(json.dumps(cfg))
        # an elliptical rod: no degenerate pair, so both routes pick the same polarisation
        c["geometry"]["regions"][0].update(shape="ellipse", rx=0.5, ry=0.42)
        c["geometry"]["regions"][0].pop("radius")
        c["brillouin"]["stokes_field"] = how
        c["acoustic_solver"]["num_modes"] = 12
        c["output"] = {"directory": "unused"}
        res = run(c, write=False)
        tot[how] = np.array([m["gain_over_Qm_per_W_per_m"] for m in res["brillouin"]["modes"]])
    assert np.allclose(tot["solve"], tot["mirror"], rtol=1e-6, atol=1e-9 * tot["mirror"].max())


def test_ui_helpers(rod_run):
    import yaml

    from capivarax.ui import model as M

    r, out, cfg = rod_run
    br = M.BrillouinResults(os.path.join(out, "results.json"))
    assert M.BrillouinResults.is_brillouin(br.path) and not M.AcousticResults.is_acoustic(br.path)
    rows = br.rows()
    assert len(rows) == len(r["brillouin"]["modes"]) and br.optical_rows()[0]["role"] == "pump + Stokes"
    f, G = br.spectrum(q_m=500)
    best = max(rows, key=lambda x: x["G_over_Qm_per_W_per_m"])
    assert G.max() == pytest.approx(best["G_over_Qm_per_W_per_m"] * 500, rel=0.05)
    i = rows.index(best)
    v = M.fem_view(br.overlap_file(i))
    assert M.overlap_quantity(v, "f_pe (sum)").shape == v["x"].shape
    # an optical input becomes a valid Brillouin input that keeps its optical solver settings
    opt = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "examples", "si_wire.yaml")))
    b = M.brillouin_input(opt, None, scattering="forward", pump_mode=0, stokes_mode=1, acoustic_modes=10)
    assert M.validate_input(b) == [] and b["solver"]["num_modes"] >= 2 and b["brillouin"]["scattering"] == "forward"


def test_optical_preview_matches_brillouin_order(rod_run, tmp_path):
    """The UI's first step (optical modes alone) numbers the modes as the Brillouin run does."""
    import copy

    from capivarax.ui import model as M

    r, _, cfg = rod_run
    pv = M.brillouin_preview_input(cfg)
    assert pv["physics"] == "optical" and "brillouin" not in pv and "acoustic_solver" not in pv
    assert pv["geometry"] == cfg["geometry"] and pv["solver"] == cfg["solver"] and M.validate_input(pv) == []
    pv["output"]["directory"] = str(tmp_path)
    res = run(pv)
    neff = [m["neff"][0] for m in res["solves"][0]["modes"]]
    brn = [m["neff"][0] for m in r["optical"]["modes"]]
    assert neff == pytest.approx(brn, abs=1e-9)
    # the preview goes out of date when an optical setting changes, not when a Brillouin one does
    other = copy.deepcopy(cfg)
    other["brillouin"]["scattering"] = "forward"
    other["acoustic_solver"]["num_modes"] = 3
    assert M.preview_key(other) == M.preview_key(cfg)
    other["wavelength"] = 1.3
    assert M.preview_key(other) != M.preview_key(cfg)
