"""chi2 overlaps: tensor symmetry and rotation, closed-form guides, energy conservation between processes,
phase matching on synthetic branches, and a full run with dispersion and integrand maps."""

import json
import os

import numpy as np
import pytest

from capivarax import api
from capivarax.chi2 import (C0, D_LABELS, Z0, d_contracted, d_full, d_lab, dispersion_wavelengths, kappa_scale, process_waves, qpm_factor,
                            tuning_curve)
from capivarax.femfield import FEMField
from capivarax.materials import Material, builtin_library
from capivarax.materials.material import d_from_components
from capivarax.rotations import axis_angle, euler
from capivarax.runner import run


def _glass(n, d=None):
    return {"optical": {"type": "isotropic", "n": n}, **({"nonlinear": {"d_pm_per_V": d}} if d else {})}


# ------------------------------------------------------------------------------------ tensors
def test_point_groups():
    d = d_from_components({"d22": 2.2, "d31": -4.6, "d33": -25.0}, "3m")
    np.testing.assert_allclose(d, [[0, 0, 0, 0, -4.6, -2.2], [-2.2, 2.2, 0, -4.6, 0, 0], [-4.6, -4.6, -25, 0, 0, 0]])
    for R in (axis_angle("z", 120), np.diag([-1.0, 1, 1])):  # three-fold axis; mirror normal to X
        np.testing.assert_allclose(d_lab(d, R), d, atol=1e-13)
    zb = d_from_components({"d14": 100.0}, "-43m")
    for R in (axis_angle([1, 1, 1], 120), axis_angle("x", 180)):
        np.testing.assert_allclose(d_lab(zb, R), zb, atol=1e-12)
    q = d_from_components({"d11": 0.3, "d14": 0.01}, "32")
    for R in (axis_angle("z", 120), axis_angle("x", 180)):
        np.testing.assert_allclose(d_lab(q, R), q, atol=1e-14)
    np.testing.assert_allclose(d_contracted(d_full(d)), d)
    with pytest.raises(ValueError, match="contradicts"):
        d_from_components({"d22": 2, "d16": 2}, "3m")
    with pytest.raises(ValueError, match="bad d component"):
        d_from_components({"d47": 1})


def test_library_tensors_and_round_trip():
    lib = builtin_library()
    assert lib["Si"].d_voigt is None and lib["SiO2"].d_voigt is None
    for name in ("LiNbO3", "KTP"):
        m = lib[name]
        again = Material.from_dict(name, m.to_dict())
        np.testing.assert_allclose(again.d_voigt, m.d_voigt)
        assert again.n2 == m.n2 and again.d_info == m.d_info and again.n2_info == m.n2_info
    # x-cut, y-propagating: the c axis is horizontal, so d33 becomes d11 of the lab
    m = lib["LiNbO3"]
    dl = d_lab(m.d_voigt, m.rotation("x-cut-y-prop"))
    assert dl[0, 0] == pytest.approx(-25) and dl[0, 1] == pytest.approx(-4.6)


def test_waves():
    assert process_waves("shg", 1.55) == (1.55, 1.55, 0.775)
    for p, a, b in (("sfg", 1.55, 1.3), ("dfg", 0.775, 1.5), ("spdc", 0.775, None)):
        w = process_waves(p, a, b)
        assert 1 / w[0] + 1 / w[1] == pytest.approx(1 / w[2])
    assert process_waves("spdc", 0.775)[:2] == pytest.approx((1.55, 1.55))
    with pytest.raises(ValueError):
        process_waves("dfg", 1.55, 1.5)
    g = dispersion_wavelengths({"points": 11}, (1.55, 1.55, 0.775))
    assert g[0] == pytest.approx(0.775 / 1.1) and g[-1] == pytest.approx(1.55 * 1.1) and {1.55, 0.775} <= set(g)
    assert min(np.diff(g)) > 0.01
    assert set(dispersion_wavelengths({"points": 5, "start_um": 0.775, "stop_um": 1.55}, (1.55, 0.775))) >= {1.55, 0.775}
    with pytest.raises(ValueError, match="does not contain"):
        dispersion_wavelengths({"start_um": 1.0}, (1.55, 0.775))
    assert qpm_factor() == pytest.approx(2 / np.pi) and qpm_factor(2, 0.5) == pytest.approx(0, abs=1e-15)


# ------------------------------------------------------------------------------------ closed form
@pytest.fixture(scope="module")
def pec_box():
    """A 1.0 x 0.4 um metallic guide filled with a medium with d22 and d21 (lab = crystal axes)."""
    cfg = {"materials": {"define": {"M": _glass(2.0, {"d22": 10.0, "d21": 4.0})}},
           "geometry": {"domain": {"shape": "rectangle", "center": [0, 0], "width": 1.0, "height": 0.4, "material": "M"},
                        "regions": [], "mesh": {"size": 0.06}}, "wavelength": 1.55, "solver": {"num_modes": 3}}
    return api.chi2(cfg)


def _te(m, x, wl, a=1.0, b=0.4, n=2.0):
    """E_y profile of TE_m0 at unit power (0.5 n_eff int |E|^2 = 1)."""
    neff = np.sqrt(n**2 - (m * wl / (2 * a)) ** 2)
    return np.sqrt(4 / (neff * a * b)) * np.sin(m * np.pi * x / a), neff


def test_pec_box_closed_form(pec_box):
    x, w = np.polynomial.legendre.leggauss(40)
    x, w = (x + 1) / 2, w / 2 * 0.4
    # SHG TE10 + TE10 -> TE10 and TE30; SFG TE10 + TE20 -> TE20
    for process, sig, ms in (("shg", None, (1, 1, 1)), ("shg", None, (1, 1, 3)), ("shg", None, (1, 2, 2)),
                             ("sfg", 1.2, (1, 2, 2))):
        waves = process_waves(process, 1.55, sig)
        E, n = zip(*(_te(m, x, wl) for m, wl in zip(ms, waves)))
        I = 10.0 * np.sum(w * E[0] * E[1] * E[2])
        one = process == "shg" and ms[0] == ms[1]
        lists = [pec_box.optical.solve(wl, 6) for wl in waves]
        pick = [min(l, key=lambda m: abs(m.neff.real - k)) for l, k in zip(lists, n)]
        rec = pec_box.coupling(*pick, process=process)
        assert rec["neff"] == pytest.approx(n, abs=1e-5)
        w3 = 2 * np.pi * C0 / (waves[2] * 1e-6)
        kap = w3 * (0.5 if one else 1) * np.sqrt(Z0) / (2 * C0) * abs(I) * 1e-12 * 1e6 / 100
        assert rec["kappa_per_sqrtW_cm"] == pytest.approx(kap, rel=1e-4)
        assert rec["crystal_components"]["d22"] == pytest.approx(kap, rel=1e-4)
        assert abs(rec["crystal_components"]["d21"]) < 1e-6 * kap  # no E_x in these modes
        assert rec["delta_beta_per_um"] == pytest.approx(
            2 * np.pi * (n[2] / waves[2] - n[0] / waves[0] - n[1] / waves[1]), abs=1e-4)


def test_plane_wave_limit():
    """kappa^2 = 2 omega^2 d^2 / (n^3 c^3 eps0 A): the textbook SHG efficiency, for uniform fields."""
    n, A, d, wl = 2.0, 3.0, 5.0, 1.0
    E = np.sqrt(2 / (n * A))
    kap = kappa_scale("shg", process_waves("shg", wl), True) * d * E**3 * A  # 1/(sqrt(W) cm)
    w = 2 * np.pi * C0 / (wl * 1e-6)
    eta = 2 * w**2 * (d * 1e-12) ** 2 / (n**3 * C0**3 * 8.8541878128e-12 * A * 1e-12)
    assert (kap * 100) ** 2 == pytest.approx(eta, rel=1e-9)


# ------------------------------------------------------------------------------------ general tensors
@pytest.fixture(scope="module")
def rotated():
    """A full d tensor in an arbitrarily turned biaxial crystal: hybrid modes with all field components."""
    rng = np.random.default_rng(1)
    cfg = {"materials": {"define": {"X": {"optical": {"type": "biaxial", "X": 2.3, "Y": 2.1, "Z": 1.9},
                                          "nonlinear": {"d_pm_per_V": rng.uniform(-10, 10, (3, 6)).tolist()}},
                                    "C": _glass(1.45)}},
           "geometry": {"domain": {"shape": "rectangle", "center": [0, 0], "width": 3.0, "height": 2.6, "material": "C"},
                        "regions": [{"name": n, "shape": "rectangle", "center": [x, 0], "width": 0.5, "height": 0.6,
                                     "material": "X", "mesh_size": 0.12, "orientation": {"euler": {"seq": "ZXZ", "angles_deg": a}}}
                                    for n, x, a in (("a", -0.25, [23, 37, 51]), ("b", 0.25, [-40, 80, 10]))],
                        "mesh": {"size": 0.3}}, "wavelength": 1.2, "solver": {"num_modes": 2}}
    return api.chi2(cfg)


def test_frames_regions_and_direct_quadrature(rotated):
    r = rotated.run("sfg", 1.2, 1.4)
    rec = r["couplings"][0]
    k = rec["kappa_per_sqrtW_cm"]
    for part in (rec["crystal_components"], rec["lab_components"]):
        assert sum(part.values()) == pytest.approx(k, rel=1e-10)
    assert sum(sum(v.values()) for v in rec["region_components"].values()) == pytest.approx(k, rel=1e-10)
    # the same number from the saved fields and d_ijk written out in the lab frame
    f = [l[m].field() for l, m in zip(r["modes"], rec["modes"])]
    I = 0
    for name in ("a", "b"):
        reg = rotated.optical.region(name)
        R = rotated.optical.solver.region_rotation(reg)
        D = np.einsum("ia,jb,kc,abc->ijk", R, R, R, d_full(rotated.optical.solver.lib["X"].d_voigt))
        cells, xi, eta, _, _, w = f[0].quadrature(8)
        on = f[0].cell_tag[cells] == reg.tag
        E = []
        for q in f:
            v = q.eval_ref(["Ex", "Ey", "Ez"], cells[on], xi[on], eta[on])
            E.append(np.stack([v[c] for c in ("Ex", "Ey", "Ez")]))
        I += np.einsum("ijk,in,jn,kn,n->", D, E[2].conj(), E[0], E[1], w[on])
    assert kappa_scale("sfg", r["wavelengths_um"]) * abs(I) == pytest.approx(k, rel=1e-8)
    maps = rotated.maps(*(l[m] for l, m in zip(r["modes"], rec["modes"])), process="sfg")
    for lb in D_LABELS:
        assert maps.integrate(f"f_{lb}") == pytest.approx(rec["crystal_components"][lb], abs=2e-4 * k)
        assert maps.integrate(f"fl_{lb}") == pytest.approx(rec["lab_components"][lb], abs=2e-4 * k)


def test_one_gamma_for_all_processes(rotated):
    """Manley-Rowe: SFG, DFG and SPDC between the same three modes share Gamma."""
    s = rotated.optical
    waves = process_waves("sfg", 1.2, 1.4)
    m = [s.solve(w, 1)[0] for w in waves]
    k = {p: rotated.coupling(*m, process=p)["kappa_per_sqrtW_cm"] for p in ("sfg", "dfg", "spdc")}
    w = [1 / x for x in waves]
    assert k["dfg"] / k["sfg"] == pytest.approx(w[1] / w[2])
    assert k["spdc"] / k["sfg"] == pytest.approx(np.sqrt(w[0] * w[1]) / w[2])
    with pytest.raises(ValueError, match="conserve energy"):
        rotated.coupling(m[0], m[0], m[2])


# ------------------------------------------------------------------------------------ phase matching
def _table(f_lo, f_hi, w0, b0, b1, b2, n=15):
    w = np.linspace(f_lo, f_hi, n) * 2e12 * np.pi
    x = w - w0
    return {"wavelength_um": (2 * np.pi * C0 / w * 1e6).tolist(), "omega_rad_per_s": w.tolist(),
            "beta_per_m": (b0 + b1 * x + b2 * x**2 / 2).tolist(), "beta1_s_per_m": (b1 + b2 * x).tolist()}


def test_tuning_curves_closed_form():
    wp = 2 * np.pi * C0 / 0.775e-6
    w0 = wp / 2
    b2, ngs, ngp, L, kap = 2e-25, 2.2, 2.4, 0.01, 5.0
    sig = _table(140, 247, w0, 1.0e7, ngs / C0, b2)
    pump = _table(350, 420, wp, 2.15e7, ngp / C0, 0.0)
    # SHG: Dbeta(w) - Dbeta(w0) = 2 (ngp - ngs)/c dw - b2 dw^2
    t = tuning_curve("shg", [sig, sig, pump], 1.55, kappa=kap, length_mm=10)
    assert t["grating_period_um"] == pytest.approx(2 * np.pi / 1.5e6 * 1e6)
    x = 2 * np.pi * C0 / (np.asarray(t["axis_um"]) * 1e-6) - w0
    np.testing.assert_allclose(t["response"], np.sinc((2 * (ngp - ngs) / C0 * x - b2 * x**2) * L / 2 / np.pi) ** 2, atol=1e-5)
    assert max(t["conversion_percent_per_W"]) == pytest.approx(100 * kap**2, rel=1e-2)  # L = 1 cm
    # degenerate SPDC: Dbeta = -b2 W^2; int sinc^2(b2 L W^2 / 2) dW = (4/3) sqrt(2 pi / (b2 L)) over the real line
    s = tuning_curve("spdc", [sig, sig, pump], 0.775, 1.55, kappa=kap, length_mm=10, points=4001)
    # (omega_s omega_i) / w0^2 = 1 - (W/w0)^2 lowers the density away from degeneracy: compare numerically
    W = np.linspace(-(247 - C0 / 1.55e-6 / 1e12) * 2e12 * np.pi, (247 - C0 / 1.55e-6 / 1e12) * 2e12 * np.pi, 400001)
    full = np.trapezoid((1 - (W / w0) ** 2) * np.sinc(b2 * L * W**2 / 2 / np.pi) ** 2, W) / (2 * np.pi)
    assert s["pairs_per_s_mW"] == pytest.approx(0.5 * (kap * 100 * L) ** 2 * full * 1e-3, rel=1e-3)
    Wl = np.linspace(-1e16, 1e16, 2_000_001)
    assert np.trapezoid(np.sinc(b2 * L * Wl**2 / 2 / np.pi) ** 2, Wl) == pytest.approx(4 / 3 * np.sqrt(2 * np.pi / (b2 * L)), rel=1e-3)
    with pytest.raises(ValueError, match="do not cover"):
        tuning_curve("shg", [sig, sig, sig], 1.55)


# ------------------------------------------------------------------------------------ run
CFG = {
    "physics": "chi2",
    "materials": {"define": {"Ox": _glass(1.45)}},
    "geometry": {"domain": {"shape": "rectangle", "center": [0, 0], "width": 4.0, "height": 3.0, "material": "Ox"},
                 "regions": [{"name": "core", "shape": "rectangle", "center": [0, 0], "width": 1.0, "height": 0.6,
                              "material": "LiNbO3", "orientation": "x-cut-y-prop", "mesh_size": 0.12}], "mesh": {"size": 0.4}},
    "wavelength": 1.55, "solver": {"num_modes": 3},
    "chi2": {"process": "shg", "dispersion": {"points": 6}, "length_mm": 5}, "output": {"fields": {"grid": None}}}


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("chi2")
    cfg = json.loads(json.dumps(CFG))
    cfg["output"]["directory"] = str(d)
    return str(d), run(cfg)


def test_run_outputs(full_run):
    d, r = full_run
    c = r["chi2"]
    cur = c["selected_coupling"]
    assert len(c["couplings"]) == 6 * 3 and cur["modes"][0] == cur["modes"][1]  # a <= b of 3 modes, times 3
    comp = {k: complex(*v) for k, v in cur["crystal_components"].items()}
    assert max(comp, key=lambda k: abs(comp[k])) == "d33"  # quasi-TE along the c axis
    assert cur["kappa_per_sqrtW_cm"] == max(x["kappa_per_sqrtW_cm"] for x in c["couplings"] if x["modes"][0] == x["modes"][1])
    f = FEMField.load(os.path.join(d, cur["overlap_file"]))
    assert f.integrate("f_d33") == pytest.approx(comp["d33"], rel=1e-3)
    pm = c["phase_matching"]
    assert pm["grating_period_um"] == pytest.approx(cur["qpm_period_um"], rel=1e-6)
    assert max(pm["conversion_percent_per_W"]) == pytest.approx(cur["conversion_percent_per_W"], rel=2e-2)
    main = c["branches"][c["waves"][0]["modes"][cur["modes"][0]]["branch"]]["table"]
    assert len(main["neff"]) in (6, 7, 8) and 1.55 in main["wavelength_um"] and all(os.path.exists(os.path.join(d, x)) for x in main["fem_file"])
    # the exact slope agrees with the sampled beta
    w, b, b1 = (np.asarray(main[k]) for k in ("omega_rad_per_s", "beta_per_m", "beta1_s_per_m"))
    np.testing.assert_allclose(np.diff(b) / np.diff(w), (b1[1:] + b1[:-1]) / 2, rtol=2e-3)
    assert os.path.exists(os.path.join(d, "chi2_couplings.csv")) and os.path.exists(os.path.join(d, "chi2_dispersion.csv"))


def test_run_selection_and_errors():
    cfg = json.loads(json.dumps(CFG))
    cfg["chi2"] = {"process": "dfg", "signal_wavelength_um": 1.5, "modes": {"signal": 1, "idler": 1}, "couplings": "selected"}
    cfg["wavelength"] = 0.775
    c = run(cfg, write=False)["chi2"]
    assert len(c["couplings"]) == 1 and c["selected"][:2] == [1, 1]
    bad = json.loads(json.dumps(cfg))
    bad["chi2"]["modes"] = {"second_harmonic": 0}
    with pytest.raises(ValueError, match="not waves of dfg"):
        run(bad, write=False)
    bad = json.loads(json.dumps(CFG))
    bad["geometry"]["regions"][0]["material"] = "Si3N4"
    bad["geometry"]["regions"][0].pop("orientation")
    with pytest.raises(ValueError, match="second-order tensor"):
        run(bad, write=False)
    bad = json.loads(json.dumps(CFG))
    bad["geometry"]["symmetry"] = {"x": "pec"}
    with pytest.raises(ValueError, match="symmetry"):
        run(bad, write=False)


def test_schema():
    jsonschema = pytest.importorskip("jsonschema")
    import capivarax

    with open(os.path.join(os.path.dirname(capivarax.__file__), "schema", "input.schema.json"), encoding="utf-8") as fh:
        schema = json.load(fh)
    jsonschema.validate(CFG, schema)
    bad = json.loads(json.dumps(CFG))
    bad["chi2"]["process"] = "thg"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)


# ------------------------------------------------------------------------------------ UI data
def test_ui_view(full_run):
    pytest.importorskip("plotly")
    from capivarax.ui import chi2_view as V
    from capivarax.ui import model as M

    d, r = full_run
    res = V.Chi2Results(os.path.join(d, "results.json"))
    assert V.Chi2Results.is_chi2(res.path) and not M.BrillouinResults.is_brillouin(res.path)
    i = res.default()
    cur = res.couplings[i]
    assert res.find([cur["modes"][1], cur["modes"][0], cur["modes"][2]]) == i
    assert len(res.rows()) == len(res.couplings)
    maps = FEMField(res.maps(i))
    assert maps.integrate("f_d33") == pytest.approx(complex(*cur["crystal_components"]["d33"]), rel=1e-3)
    # every point of the curves can be drawn: the files of the sweep hold E only
    from capivarax.ui.expr import evaluate

    for fn in {f for b in res.branches for f in b["table"]["fem_file"]}:
        v = res.view(fn)
        assert evaluate("E2", v).max() > 0
    assert V.thumbnail(v, np.real(evaluate("E2", v)))[:4] == b"\x89PNG"
    # an overlap run without dispersion finds its branches in the first one
    cfg = V.chi2_input(r["input"], None, process="shg", wavelength=1.5, num_modes=3)
    assert "dispersion" not in cfg["chi2"] and not M.validate_input(cfg)
    second = run(cfg, write=False)
    p = os.path.join(d, "second.json")
    with open(p, "w") as fh:
        json.dump(second, fh)
    s = V.Chi2Results(p)
    assert s.key == res.key
    t, ids, msg = V.tuning(s, res, s.default(), 5.0, None, 1, 0.5)
    assert msg == "" and t["grating_period_um"] == pytest.approx(s.couplings[s.default()]["qpm_period_um"], rel=1e-3)
    V.tuning_figure(t), V.branch_figure(res, waves=[("F", 1.55)], picked=ids)
    V.components_figure(res.components(i, "lab"), frame="lab")
    assert V.tuning(s, None, 0, 5.0, None, 1, 0.5)[0] is None
    # from an ordinary optical input: settings tuned to one wavelength are dropped, chi2 keys leave with the physics switch
    o = V.chi2_input({"geometry": CFG["geometry"], "wavelength": 1.55, "solver": {"n_target": 1.8, "num_modes": 2}}, None,
                     process="spdc", wavelength=0.775, dispersion={"points": 5})
    assert "n_target" not in o["solver"] and o["chi2"]["dispersion"] == {"points": 5}
    assert "chi2" not in M.convert_physics(o, "acoustic")
