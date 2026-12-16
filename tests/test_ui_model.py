"""UI data layer (no Panel, no FEM): inputs, sweeps, results parsing, field quantities."""

import json

import numpy as np
import pytest

from capivarax.ui import model as M


def test_default_input_is_valid():
    cfg = M.parse_input(M.DEFAULT_INPUT)
    assert M.validate_input(cfg) == []
    names = [r["name"] for r in M.region_list(cfg)]
    assert names == ["domain", "box", "slab", "ridge"]


def test_set_region_copies_and_edits():
    cfg = M.parse_input(M.DEFAULT_INPUT)
    new = M.set_region(cfg, "ridge", orientation={"euler": {"seq": "ZXZ", "angles_deg": [0, 30, 0]}}, mesh_size=None)
    ridge = M.region_list(new)[-1]
    assert ridge["orientation"]["euler"]["angles_deg"] == [0, 30, 0]
    assert "mesh_size" not in ridge
    assert M.region_list(cfg)[-1]["orientation"] == "x-cut-y-prop"  # original untouched
    with pytest.raises(KeyError):
        M.set_region(cfg, "nope", material="Si")


def test_sweeps():
    wl = M.sweep_wavelengths(1.5, 1.6, 5, "wavelength")
    assert np.allclose(np.diff(wl), 0.025)
    wf = M.sweep_wavelengths(1.5, 1.6, 5, "frequency")
    assert np.allclose(np.diff(M.C_UM_THZ / np.array(wf)), np.diff(M.C_UM_THZ / np.array(wf))[0])
    assert wf[0] == 1.5 and abs(wf[-1] - 1.6) < 1e-9
    assert M.wavelengths_of({"wavelength": {"start": 1.5, "stop": 1.6, "step": 0.05}}) == [1.5, 1.55, 1.6]
    assert M.wavelengths_of({"wavelength": 1.55}) == [1.55]


def _mode(i, wl, neff, ng):
    return {"index": i, "wavelength_um": wl, "neff": [neff, 1e-9], "group_index": ng, "te_fraction": 0.9,
            "power_fraction": {"core": 0.8}, "beta_per_um": [2 * np.pi / wl * neff, 0]}


def test_results_plain_sweep(tmp_path):
    solves = [{"driver": "fixed_wavelength", "wavelength_um": wl, "modes": [_mode(0, wl, 2.5 - wl / 10, 4.2),
                                                                           _mode(1, wl, 1.8 - wl / 10, 3.9)]}
              for wl in (1.6, 1.5, 1.55)]
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"name": "t", "solves": solves, "mesh": {"num_cells": 10}}))
    r = M.Results(str(p))
    s = r.series()
    assert list(s) == ["0", "1"]
    assert np.all(np.diff(s["0"]["wavelength_um"]) > 0)  # sorted
    assert np.allclose(s["0"]["frequency_THz"], M.C_UM_THZ / s["0"]["wavelength_um"])
    assert r.quantities()[:2] == ["neff", "group_index"]
    rows = r.mode_rows()
    assert len(rows) == 6 and rows[0]["neff_imag"] == 1e-9
    assert not r.is_dispersion_run() and r.resonator() is None
    assert "3 wavelength(s)" in r.summary()


def test_results_dispersion_run(tmp_path):
    wl = np.linspace(1.4, 1.7, 7)
    table = {"wavelength_um": wl.tolist(), "frequency_THz": (M.C_UM_THZ / wl).tolist(), "neff": (2 - 0.1 * wl).tolist(),
             "group_index": [2.1] * 7, "beta2_ps2_per_km": np.linspace(-50, 30, 7).tolist(),
             "D_ps_per_nm_km": np.linspace(40, -20, 7).tolist(), "overlap_with_previous": [1.0] * 7}
    res = {"mu": [-2, -1, 0, 1, 2], "Dint_over_2pi_GHz_exact": [0.4, 0.1, 0, 0.1, float("nan")],
           "Dint_over_2pi_GHz_taylor": [0.4, 0.1, 0, 0.1, 0.4], "FSR_GHz": 230.0, "D2_over_2pi_Hz": 2e5}
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"name": "ring", "solves": [], "dispersion": {"track_mode": 0, "table": table,
                                                                          "resonator": res, "warning": "overlap low"}}))
    r = M.Results(str(p))
    assert r.is_dispersion_run()
    s = r.series()
    assert list(s) == ["tracked mode 0"]
    assert "beta2_ps2_per_km" in r.quantities() and "D_ps_per_nm_km" in r.quantities()
    assert len(r.mode_rows()) == 7
    assert r.resonator()["FSR_GHz"] == 230.0
    assert "overlap low" in r.summary()


def test_field_quantities():
    rng = np.random.default_rng(0)
    f = {k: rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4)) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")}
    I = M.field_quantity(f, "|E|^2")
    assert np.allclose(I, sum(np.abs(f[c]) ** 2 for c in ("Ex", "Ey", "Ez")))
    assert np.allclose(M.field_quantity(f, "|E|") ** 2, I)
    assert np.allclose(M.field_quantity(f, "Ex", "phase"), np.angle(f["Ex"]))
    Sz = M.field_quantity(f, "Sz")
    assert np.allclose(Sz, 0.5 * np.real(f["Ex"] * np.conj(f["Hy"]) - f["Ey"] * np.conj(f["Hx"])))


def test_plots_build():
    pytest.importorskip("plotly")
    from capivarax.ui import plots as P
    from capivarax.rotations import orientation_matrix

    cfg = M.parse_input(M.DEFAULT_INPUT)
    assert len(P.geometry_figure(cfg).data) == 4
    fig = P.axes_figure(orientation_matrix({"axis_angle": {"axis": "y", "angle_deg": 30}}))
    assert fig.data
    x, y = np.linspace(-1, 1, 20), np.linspace(-1, 1, 15)
    X, Y = np.meshgrid(x, y)
    g = np.exp(-(X**2 + Y**2))
    f = {"x": x, "y": y, "Ex": g + 0j, "Ey": 0.1 * g + 0j, "Ez": 0.01j * g, "Hx": -0.1 * g + 0j, "Hy": 2 * g + 0j,
         "Hz": 0j * g, "region_tag": (X**2 + Y**2 < 0.3).astype(int) + 1}
    assert P.field_figure(f, "Ex", "real", arrows=True).data
    assert P.field_components_figure(f).data


def test_mesh_command(tmp_path):
    pytest.importorskip("dolfinx")
    import yaml

    from capivarax.cli import main

    cfg = {"geometry": {"domain": {"shape": "rectangle", "width": 2, "height": 1, "material": "SiO2"},
                        "regions": [{"name": "core", "shape": "trapezoid", "center": [0, 0], "bottom_width": 0.6,
                                     "top_width": 0.4, "height": 0.3, "material": "Si"}],
                        "mesh": {"size": 0.1}}, "wavelength": 1.55}
    inp = tmp_path / "in.yaml"
    inp.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "mesh.npz"
    assert main(["mesh", str(inp), "--out", str(out)]) == 0
    m = M.load_mesh(str(out))
    p, t = m["points"], m["triangles"]
    u, v = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    assert np.isclose(area.sum(), 2.0)
    assert np.isclose(area[m["cell_tags"] == 2].sum(), 0.15)  # (0.6 + 0.4) / 2 * 0.3
    assert list(m["region_names"]) == ["domain", "core"]


def test_app_builds(tmp_path):
    pytest.importorskip("panel")
    from capivarax.ui.app import App

    a = App(str(tmp_path))
    a.view()
    assert "valid" in a.messages.object
    a.sw_mode.value = "sweep"
    a.sw_n.value = 5
    a.sw_spacing.value = "uniform in frequency"
    assert len(M.wavelengths_of(a.cfg)) == 5
    a.or_region.value = "ridge"
    a.or_angle.value = 30.0
    a._apply_orientation()
    ridge = M.region_list(a.cfg)[-1]
    assert ridge["orientation"] == {"sequence": ["x-cut-y-prop", {"axis_angle": {"axis": "y", "angle_deg": 30.0}}]}
    assert "orientation" in a.editor.value and "angle_deg: 30.0" in a.editor.value


def test_dispersion_points_carry_ids_and_fem_view(tmp_path):
    """Dispersion points know their (solve, mode); their FEM file becomes a mesh view for the inset."""
    import json

    from capivarax.ui import model as M
    from capivarax.ui import plots as P

    # a P1 "FEM" file on two triangles: Ex = x, so the refined view can be checked exactly
    np.savez(tmp_path / "fem_a.npz", format="capivarax-fem/1", kind="optical", fields=np.array(["E", "H"]), degree=1,
             continuous=True, ref_points=np.array([[0, 0], [1, 0], [0, 1]], float),
             x=np.array([0.0, 1, 0, 1]), y=np.array([0.0, 0, 1, 1]), cells=np.array([[0, 1, 2], [1, 3, 2]]),
             cell_tag=np.array([1, 2]), mesh_nodes=np.array([[0.0, 0], [1, 0], [0, 1], [1, 1]]),
             mesh_cells=np.array([[0, 1, 2], [1, 3, 2]]), meta="{}",
             **{k: (np.array([0.0, 1, 0, 1]) if k == "Ex" else np.zeros(4)).astype(complex)
                for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")})
    res = {"solves": [{"wavelength_um": 1.5, "modes": [{"index": 0, "neff": [1.5, 0], "fem_file": "fem_a.npz"},
                                                       {"index": 1, "neff": [1.4, 0]}]},
                      {"wavelength_um": 1.6, "modes": [{"index": 0, "neff": [1.45, 0]}]}]}
    (tmp_path / "results.json").write_text(json.dumps(res))
    r = M.Results(str(tmp_path / "results.json"))
    s = r.series()
    assert list(s["0"]["_solve"]) == [0, 1] and list(s["1"]["_mode"]) == [1]
    assert "_solve" not in r.quantities()
    cd = P.dispersion_figure(s, "neff").data[0].customdata
    assert cd[0][:3].tolist() == [0, 0, 0]
    assert r.point_files(0, 0)[0].endswith("fem_a.npz") and r.point_files(1, 0) == (None, None)
    assert r.point_view(1, 0) is None
    v = r.point_view(0, 0)
    assert np.allclose(v["Ex"].real, v["x"]) and len(v["edges"]) == 5  # 4 outer sides + the region interface
    sym = {"planes": {"x": "pec"}, "center": [0.0, 0.0], "factor": 2}
    vm = M.fem_view(str(tmp_path / "fem_a.npz"), sym)
    assert len(vm["x"]) == 2 * len(v["x"]) and np.allclose(vm["Ex"].real, np.abs(vm["x"]))  # Ex even for a PEC x-wall


def _ring_results(tmp_path, with_resonator=True):
    from capivarax.dispersion import dispersion_table, resonator_dispersion

    wl = np.linspace(1.3, 1.8, 26)
    n = 1.9 + 0.05 * (wl - 1.55) - 0.08 * (wl - 1.55) ** 2 + 0.03 * (wl - 1.55) ** 3
    dn = 0.05 - 0.16 * (wl - 1.55) + 0.09 * (wl - 1.55) ** 2
    tab = dispersion_table(wl, 2 * np.pi * n / wl, n - wl * dn)
    d = {"track_mode": 0, "table": {k: np.asarray(v).tolist() for k, v in tab.items()}}
    if with_resonator:
        d["resonator"] = resonator_dispersion(tab, 1.55, radius_um=100, mu_max=60)
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"name": "ring", "solves": [], "dispersion": d}))
    return M.Results(str(p)), tab


def test_resonator_at_new_pump_without_solving(tmp_path):
    from capivarax.dispersion import resonator_dispersion

    r, tab = _ring_results(tmp_path)
    assert r.pump_range() == pytest.approx((1.3, 1.8))
    dfl = r.resonator_defaults()
    assert dfl["pump_wavelength_um"] == 1.55 and dfl["radius_um"] == pytest.approx(100) and dfl["mu_max"] == 60
    # same pump and ring as the run: the saved D_int back
    same = r.resonator_at(1.55, 100, 60)
    assert np.allclose(same["Dint_over_2pi_GHz_exact"], r.resonator()["Dint_over_2pi_GHz_exact"], equal_nan=True)
    assert not same["clamped"]
    # pump between sweep samples (grid step 0.02 um) and another ring
    new = r.resonator_at(1.4137, 250, 80)
    ref = resonator_dispersion(tab, 1.4137, radius_um=250, mu_max=80)
    assert new["FSR_GHz"] == pytest.approx(ref["FSR_GHz"]) and new["D2_over_2pi_Hz"] == pytest.approx(ref["D2_over_2pi_Hz"])
    assert np.allclose(new["Dint_over_2pi_GHz_exact"], ref["Dint_over_2pi_GHz_exact"], equal_nan=True)
    assert new["FSR_GHz"] < same["FSR_GHz"] * 100 / 250 * 1.05
    # outside the band: clamped to the edge, still finite
    out = r.resonator_at(2.5, 100, 20)
    assert out["clamped"] and out["pump_wavelength_um"] == pytest.approx(1.8)
    assert np.isfinite(out["D2_over_2pi_Hz"])


def test_app_dint_controls(tmp_path):
    pytest.importorskip("panel")
    from capivarax.ui.app import App

    r, _ = _ring_results(tmp_path, with_resonator=False)  # no resonator in the run: defaults, still adjustable
    a = App(str(tmp_path))
    a.view()
    a.results = r
    a._update_dispersion()
    assert a.d_dint_card.visible and not a.d_pump.disabled
    assert a.d_pump.value == pytest.approx(1.55) and a.d_radius.value == 100
    a.d_pump.value = 1.62
    assert "1.6200 µm" in a.d_dint_info.object
    assert "1.62" in a.d_dint.object.layout.title.text
    assert any(s.x0 == pytest.approx(1.62) for s in a.d_fig1.object.layout.shapes)
    a.d_radius.value = 50.0
    csv = a._dint_csv().getvalue()
    assert "pump_wavelength_um=1.62" in csv and csv.count("\n") == 2 + 2 * a.d_mumax.value + 1
