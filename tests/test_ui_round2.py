"""Symmetry reduction, cascaded sweeps, field expressions, DOF estimates and the app wiring for them."""

import json
import os

import numpy as np
import pytest

from capivarax.symmetry import PARITY, apply_symmetry, check_tensors, unfold
from capivarax.ui import expr as X
from capivarax.ui import model as M
from capivarax.ui import sweeps as S

WIRE = {
    "name": "wire",
    "geometry": {"domain": {"shape": "rectangle", "width": 3.0, "height": 2.4, "material": "SiO2"},
                 "regions": [{"name": "core", "shape": "rectangle", "width": 0.5, "height": 0.22, "material": "Si",
                              "mesh_size": 0.05}],
                 "mesh": {"size": 0.3}},
    "wavelength": 1.55,
    "solver": {"num_modes": 1, "element": {"family": "N1curl", "degree": 2}, "boundary": "pec"},
    "output": {"fields": {"grid": [41, 31]}},
}


def test_apply_symmetry_cuts_domain_and_sets_walls():
    cfg = json.loads(json.dumps(WIRE))
    assert apply_symmetry(cfg) == (cfg, None)
    cfg["geometry"]["symmetry"] = {"x": "pec", "y": "pmc"}
    red, info = apply_symmetry(cfg)
    dom = red["geometry"]["domain"]
    assert (dom["width"], dom["height"], dom["center"]) == (1.5, 1.2, [0.75, 0.6])
    assert red["solver"]["boundary"] == {"default": "pec", "left": "pec", "bottom": "pmc"}
    assert info["factor"] == 4 and "symmetry" not in red["geometry"]
    assert "symmetry" in cfg["geometry"]  # the input is not modified
    with pytest.raises(ValueError):
        apply_symmetry({"geometry": {"symmetry": {"x": "abc"}, "domain": dom}})


def test_check_tensors_rejects_broken_mirror():
    T = np.diag([2.0, 3.0, 4.0]).astype(complex)
    check_tensors({"x": "pec", "y": "pmc"}, {"a": T})
    T[0, 2] = T[2, 0] = 0.1
    check_tensors({"y": "pec"}, {"a": T})  # xz coupling is even under the y mirror
    with pytest.raises(ValueError, match="xz"):
        check_tensors({"x": "pec"}, {"a": T})


def test_unfold_parity():
    x, y = np.linspace(0, 1, 5), np.linspace(-1, 1, 4)
    Xg, _ = np.meshgrid(x, y)
    f = {"x": x, "y": y, "region_tag": np.ones_like(Xg, dtype=int)}
    for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        f[k] = (1 + Xg) * (1 + 0j)
    u = unfold(f, {"planes": {"x": "pmc"}, "center": [0.0, 0.0], "factor": 2})
    assert np.allclose(u["x"], np.linspace(-1, 1, 9)) and u["Ex"].shape == (4, 9)
    for k, s in PARITY[("x", "pmc")].items():
        assert np.allclose(u[k][:, 0], s * u[k][:, -1])


def test_sweep_parameters_and_expansion(tmp_path):
    cfg = M.parse_input(M.DEFAULT_INPUT)
    paths = S.numeric_paths(cfg)
    assert "@rotate/ridge/y" in paths and "geometry.regions.ridge.top_width" in paths and "@wavelength" in paths
    c2 = S.set_param(cfg, "@rotate/ridge/y", 30)
    assert M.region_list(c2)[-1]["orientation"] == {"sequence": ["x-cut-y-prop", {"axis_angle": {"axis": "y", "angle_deg": 30.0}}]}
    assert S.get_param(c2, "@rotate/ridge/y") == 30.0 and S.get_param(cfg, "@rotate/ridge/y") == 0.0
    c3 = S.set_param(c2, "@rotate/ridge/y", 45)  # replaces the step instead of stacking another
    assert len(M.region_list(c3)[-1]["orientation"]["sequence"]) == 2
    w0 = S.get_param(cfg, "geometry.regions.ridge.top_width")
    assert S.get_param(S.set_param(cfg, "geometry.regions.ridge.top_width", 2 * w0), "geometry.regions.ridge.top_width") == 2 * w0
    assert S.get_param(cfg, "geometry.regions.ridge.top_width") == w0
    levels = [{"path": "@rotate/ridge/y", "start": 0, "stop": 90, "num": 4},
              {"path": "geometry.regions.ridge.top_width", "values": [0.8, 1.0, 1.2]}]
    pts = S.expand(cfg, levels)
    assert len(pts) == 12 and pts[0][0] == [0.0, 0.8] and pts[1][0] == [0.0, 1.0] and pts[-1][0] == [90.0, 1.2]
    d = S.write_sweep(str(tmp_path), cfg, levels)
    sw = S.SweepResults(d)
    assert sw.status() == {"points": 12, "done": 0, "failed": 0} and sw.rows() == []
    assert os.path.exists(os.path.join(d, "p0011", "input.yaml")) and S.find_sweeps(str(tmp_path)) == [d]


def test_field_expressions():
    rng = np.random.default_rng(1)
    x, y = np.linspace(0, 1, 4), np.linspace(0, 1, 3)
    f = {"x": x, "y": y, **{k: rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4)) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")}}
    g = {"x": x, "y": y, **{k: rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4)) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")}}
    assert np.allclose(X.evaluate("abs(Ex)**2 + abs(Ey)**2 + abs(Ez)**2", f), X.evaluate("E2", f))
    assert np.allclose(X.evaluate("Sz", f), M.field_quantity(f, "Sz"))
    assert np.allclose(X.evaluate("real(Ex*conj(Hy_b)) / 2 + x", f, g), 0.5 * np.real(f["Ex"] * np.conj(g["Hy"])) + np.meshgrid(x, y)[0])
    assert X.evaluate("2", f).shape == (3, 4)
    for bad in ("__import__('os')", "Ex.real", "open('x')", "[Ex]", "Ex if 1 else Ey", "lambda: 1", "Ex_b", "foo(Ex)", "Ex +"):
        with pytest.raises(X.ExpressionError):
            X.evaluate(bad, f)


def test_dof_estimate_matches_dolfinx():
    pytest.importorskip("dolfinx")
    import basix.ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI

    msh = mesh.create_unit_square(MPI.COMM_WORLD, 5, 4)
    V = msh.topology.index_map(0).size_global
    T = msh.topology.index_map(2).size_global
    for fam, k in (("N1curl", 1), ("N1curl", 2), ("N1curl", 3), ("N2curl", 1), ("N2curl", 2)):
        ned = fem.functionspace(msh, basix.ufl.element(fam, "triangle", k))
        lag = fem.functionspace(msh, basix.ufl.element("Lagrange", "triangle", k + 1 if fam == "N2curl" else k))
        est = M.dof_estimate(V, T, fam, k)
        assert est["transverse"] == ned.dofmap.index_map.size_global, (fam, k)
        assert est["longitudinal"] == lag.dofmap.index_map.size_global, (fam, k)


def test_half_domain_run_and_batch(tmp_path):
    """Half-domain solve agrees with the full one; fields unfold; a 2-point batch runs and is read back."""
    pytest.importorskip("dolfinx")
    import yaml

    from capivarax.cli import main
    from capivarax.runner import run

    full = tmp_path / "full"
    half = tmp_path / "half"
    cfgh = json.loads(json.dumps(WIRE))
    cfgh["geometry"]["symmetry"] = {"x": "pec"}
    for d, c in ((full, WIRE), (half, cfgh)):
        d.mkdir()
        M.write_run_input(str(d), c)
        run(str(d / "input.yaml"), write=True, verbose=False)
    rf, rh = M.Results(str(full / "out" / "results.json")), M.Results(str(half / "out" / "results.json"))
    mf, mh = rf.mode_rows()[0], rh.mode_rows()[0]
    assert abs(mf["neff"] - mh["neff"]) < 5e-3
    assert abs(mf["effective_area_um2"] / mh["effective_area_um2"] - 1) < 0.05  # rescaled to the full guide
    assert rh.symmetry["factor"] == 2 and rh.input["geometry"]["symmetry"] == {"x": "pec"}
    assert rh.data["mesh"]["num_dofs"] < 0.7 * rf.data["mesh"]["num_dofs"]
    assert rh.data["mesh"]["num_dofs"] == rh.data["mesh"]["num_dofs_transverse"] + rh.data["mesh"]["num_dofs_longitudinal"]
    assert any(k == "Degrees of freedom" for k, _ in rh.info_rows())
    fh, fu = rh.fields(0, 0, unfold=False), rh.fields(0, 0)
    assert fu["Ex"].shape[1] == 2 * fh["Ex"].shape[1] - 1 and np.isclose(fu["x"][0], -fu["x"][-1])
    assert np.allclose(fu["Ex"][:, 0], fu["Ex"][:, -1])  # E_x even across a PEC wall

    d = S.write_sweep(str(tmp_path), cfgh, [{"path": "geometry.regions.core.width", "values": [0.45, 0.55]}])
    assert main(["batch", d]) == 0
    sw = S.SweepResults(d)
    rows = sw.rows()
    assert sw.status()["done"] == 2 and len(rows) == 2
    assert rows[0]["core.width"] == 0.45 and rows[1]["neff"] > rows[0]["neff"]
    assert M.Results(sw.point_results(1)).fields(0, 0) is not None
    assert yaml.safe_load(open(os.path.join(d, "p0001", "input.yaml")))["geometry"]["regions"][0]["width"] == 0.55


def test_app_round2(tmp_path):
    pytest.importorskip("panel")
    from capivarax.ui.app import App

    a = App(str(tmp_path))
    a.view()
    a.sym_x.value = "pec"
    assert a.cfg["geometry"]["symmetry"] == {"x": "pec"} and "symmetry: {x: pec}" in a.editor.value
    a.sym_x.value = ""
    assert "symmetry" not in a.cfg["geometry"]
    a.or_region.value = "ridge"
    a.or_mode.value = "Euler angles"
    a.or_e[1].value = 20.0
    a._apply_orientation()
    assert M.region_list(a.cfg)[-1]["orientation"] == {"euler": {"seq": "ZXZ", "angles_deg": [0.0, 20.0, 0.0]}}
    a.or_mode.value = "Cut + rotation"
    a.or_angle.value = 12.34
    a._apply_orientation()
    assert S.get_param(a.cfg, "@rotate/ridge/y") == 12.34
    a._sweep_this_angle()
    lv = a.ps_levels[0]
    assert lv["on"].value and lv["par"].value == "@rotate/ridge/y" and a._tab_names()[a.tabs.active] == "Run & sweeps"
    a.ps_levels[1]["on"].value = True
    a.ps_levels[1]["par"].value = "geometry.regions.ridge.top_width"
    a.ps_levels[1]["vals"].value = "0.8, 1.0"
    levels = a._levels()
    assert len(S.expand(a.cfg, levels)) == 20 and "20 points" in a.ps_summary.object and a.run_btn.name == "Run sweep (20)"
