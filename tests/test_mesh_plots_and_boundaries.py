"""Fields on the FEM triangulation, triangle-based maps, void regions, picked boundary segments."""

import copy
import json
import os

import numpy as np
import pytest

from capivarax import boundary as B
from capivarax.elastic import ElasticModeSolver, ElasticSettings
from capivarax.geometry import Geometry, build_mesh, mesh_arrays
from capivarax.materials import Constant, Material, MaterialLibrary, OpticalModel
from capivarax.materials.material import voigt_from_components
from capivarax.meshfields import reference_lattice, region_edges, sample_on_mesh
from capivarax.runner import run
from capivarax.symmetry import unfold
from capivarax.ui import expr as X
from capivarax.ui import model as M
from capivarax.ui import plots as P

BOX = (-1.0, -0.5, 1.0, 0.5)


def _glass():
    C = voigt_from_components({"c11": 78e9, "c12": 16e9, "c44": 31e9}, crystal_class="isotropic")
    return Material("glass", OpticalModel("isotropic", {"n": Constant(1.45)}), density=2203.0, stiffness=C)


def _lib():
    lib = MaterialLibrary()
    lib.add(Material("vac", OpticalModel("isotropic", {"n": Constant(1.0)})))
    lib.add(_glass())
    return lib


# ------------------------------------------------------------------ boundary spec (pure numpy)
def _square_facets():
    """Unit facets around the box (2 x 1), curves: 1 bottom, 2 right, 3 top, 4 left."""
    x = np.linspace(-1, 1, 5)
    y = np.linspace(-0.5, 0.5, 3)
    segs, cur = [], []
    for a, b in zip(x[:-1], x[1:]):
        segs += [[[a, -0.5], [b, -0.5]]]
        cur.append(1)
    for a, b in zip(y[:-1], y[1:]):
        segs += [[[1, a], [1, b]]]
        cur.append(2)
    for a, b in zip(x[:-1], x[1:]):
        segs += [[[a, 0.5], [b, 0.5]]]
        cur.append(3)
    for a, b in zip(y[:-1], y[1:]):
        segs += [[[-1, a], [-1, b]]]
        cur.append(4)
    return np.array(segs, float), np.array(cur, np.int32)


def test_normalise_accepts_old_and_new_forms():
    assert B.normalise("free") == {"default": "free"}
    assert B.normalise("clamped") == {"default": "fixed"}
    assert B.normalise({"default": "FREE", "bottom": "fixed"}) == {"default": "free", "bottom": "fixed"}
    s = B.normalise({"segments": [{"at": [0, 1], "condition": "clamped"}, {"at": [1, 2]}]})
    assert s["segments"] == [{"at": [0.0, 1.0], "condition": "fixed"}, {"at": [1.0, 2.0], "condition": "fixed"}]
    for bad in ({"middle": "fixed"}, {"default": "glued"}, {"segments": [{"condition": "fixed"}]}, 3):
        with pytest.raises(ValueError):
            B.normalise(bad)


def test_facet_conditions_sides_segments_precedence():
    ends, cur = _square_facets()
    assert not B.facet_conditions("free", ends, cur, BOX).any()
    assert B.facet_conditions("fixed", ends, cur, BOX).all()
    m = B.facet_conditions({"default": "free", "bottom": "fixed"}, ends, cur, BOX)
    assert m.tolist() == (cur == 1).tolist()
    # a point on the right side picks its whole curve; later entries win
    spec = {"default": "free", "segments": [{"at": [1.0, 0.1], "condition": "fixed"},
                                            {"at": [0.2, 0.5], "condition": "fixed"},
                                            {"at": [1.001, -0.3], "condition": "free"}]}
    m = B.facet_conditions(spec, ends, cur, BOX)
    assert m.tolist() == (cur == 3).tolist()
    with pytest.raises(ValueError, match="no solid surface"):
        B.facet_conditions({"segments": [{"at": [0.0, 0.0]}]}, ends, cur, BOX)


def test_set_segment_replaces_entry_and_segment_table():
    ends, cur = _square_facets()
    s = B.set_segment("free", [-1.0, 0.2], "fixed", ends, cur, BOX)
    s = B.set_segment(s, [-1.0, -0.4], "free", ends, cur, BOX)  # same curve (left): replaced
    assert s["segments"] == [{"at": [-1.0, -0.4], "condition": "free"}]
    s = B.set_segment(s, [0.3, -0.5], "clamped", ends, cur, BOX)
    rows = B.segment_table(ends, cur, s, BOX)
    assert [r["curve"] for r in rows] == [1, 2, 3, 4]
    assert [r["condition"] for r in rows] == ["fixed", "free", "free", "free"]
    assert rows[0]["length"] == pytest.approx(2.0)
    # the stored point lies on the segment
    assert B.pick(rows[2]["at"], ends, cur, 3.0) == 3


# ------------------------------------------------------------------ meshes, curves, sampling
def test_reference_lattice_and_curve_edges():
    for n in (1, 2, 3):
        X_, T = reference_lattice(n)
        assert len(X_) == (n + 1) * (n + 2) // 2 and len(T) == n * n
        u, w = X_[T[:, 1]] - X_[T[:, 0]], X_[T[:, 2]] - X_[T[:, 0]]
        a = 0.5 * np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0])
        assert a.sum() == pytest.approx(0.5)
    g = Geometry.from_dict({"domain": {"shape": "rectangle", "width": 2, "height": 1, "material": "vac"},
                            "regions": [{"name": "rod", "shape": "circle", "center": [0, 0], "radius": 0.3,
                                         "material": "glass"}], "mesh": {"size": 0.1, "order": 2}})
    mb = build_mesh(g)
    m = mesh_arrays(mb)
    assert m["edge_xy"].shape[1:] == (2, 2) and len(np.unique(m["edge_curve"])) == 5  # 4 sides + circle
    radii = [np.hypot(*m["edge_xy"][m["edge_curve"] == c].reshape(-1, 2).T) for c in np.unique(m["edge_curve"])]
    assert sum(np.allclose(r, 0.3, atol=1e-9) for r in radii) == 1  # the circle is one curve
    ed = region_edges(m["points"], m["triangles"], m["cell_tags"])
    rr = np.hypot(*ed.mean(axis=1).T)
    assert ((rr < 0.31) & (rr > 0.29)).sum() > 10  # circle interface present, interior edges absent
    assert len(ed) < 0.2 * 3 * len(m["triangles"])


def test_sample_on_mesh_is_exact_for_quadratics():
    import ufl
    from dolfinx import fem

    g = Geometry.from_dict({"domain": {"shape": "rectangle", "width": 2, "height": 1, "material": "vac"},
                            "mesh": {"size": 0.3}})
    mb = build_mesh(g)
    x = ufl.SpatialCoordinate(mb.mesh)
    out = sample_on_mesh(mb.mesh, mb.cell_tags, {"u": ufl.as_vector([x[0] ** 2, x[0] * x[1], 1.0 + 0 * x[0]])}, 2)
    X_, Y_ = out["mesh_x"], out["mesh_y"]
    assert np.allclose(out["mesh_ux"], X_**2) and np.allclose(out["mesh_uy"], X_ * Y_)
    assert out["mesh_tri"].max() < len(X_) and len(out["mesh_tri"]) == 4 * mb.mesh.topology.index_map(2).size_local
    v = {"x": X_, "y": Y_, "tri": out["mesh_tri"]}
    st = P.mesh_stats(v, np.ones_like(X_))
    assert st["area"] == pytest.approx(2.0) and st["integral"] == pytest.approx(2.0)


# ------------------------------------------------------------------ elastic solver with picked segments
def test_segment_clamp_matches_side_clamp_and_void_interface():
    geo = {"domain": {"shape": "rectangle", "center": [0, 0], "width": 1.0, "height": 0.5, "material": "glass"},
           "mesh": {"size": 0.1}}
    lib = _lib()
    side = ElasticModeSolver(build_mesh(Geometry.from_dict(geo)), lib,
                             ElasticSettings(degree=2, boundary={"default": "free", "bottom": "fixed"}))
    seg = ElasticModeSolver(build_mesh(Geometry.from_dict(geo)), lib, ElasticSettings.from_dict(
        {"element": {"degree": 2}, "boundary": {"segments": [{"at": [0.1, -0.25], "condition": "clamped"}]}}))
    assert len(seg.clamped_facets) == len(side.clamped_facets) > 0
    fs = [m.frequency_GHz for m in side.solve_wavenumber(2.0, 3)]
    fg = [m.frequency_GHz for m in seg.solve_wavenumber(2.0, 3)]
    assert np.allclose(fs, fg, rtol=1e-10)
    # a rod in vacuum: its surface is an interface with a void region; clamping it stiffens every mode
    rod = {"domain": {"shape": "rectangle", "width": 1.2, "height": 1.2, "material": "vac"},
           "regions": [{"name": "rod", "shape": "circle", "center": [0, 0], "radius": 0.5, "material": "glass"}],
           "mesh": {"size": 0.12, "order": 2}}
    free = ElasticModeSolver(build_mesh(Geometry.from_dict(rod)), lib, ElasticSettings(degree=2))
    clamp = ElasticModeSolver(build_mesh(Geometry.from_dict(rod)), lib, ElasticSettings.from_dict(
        {"boundary": {"default": "free", "segments": [{"at": [0.0, 0.5], "condition": "fixed"}]}}))
    assert len(free.clamped_facets) == 0 and len(clamp.clamped_facets) > 20
    ff = [m.frequency_GHz for m in free.solve_wavenumber(2.0, 3)]
    fc = [m.frequency_GHz for m in clamp.solve_wavenumber(2.0, 3)]
    assert all(c > f for c, f in zip(fc, ff))
    with pytest.raises(ValueError, match="no solid surface"):
        ElasticModeSolver(build_mesh(Geometry.from_dict(rod)), lib, ElasticSettings.from_dict(
            {"boundary": {"segments": [{"at": [0.0, 0.0]}]}}))


ACOUSTIC = {
    "physics": "acoustic",
    "materials": {"define": {
        "vac": {"optical": {"type": "isotropic", "n": 1.0}},
        "glass": {"optical": {"type": "isotropic", "n": 1.45}, "crystal_class": "isotropic",
                  "acoustic": {"density": 2203, "stiffness_voigt": {"c11": 78e9, "c12": 16e9, "c44": 31e9}}}}},
    "geometry": {"domain": {"shape": "rectangle", "width": 2.0, "height": 1.2, "material": "vac"},
                 "regions": [{"name": "slab", "shape": "rectangle", "center": [0, -0.4], "width": 2.0, "height": 0.4,
                              "material": "glass"},
                             {"name": "ridge", "shape": "rectangle", "center": [0, 0.0], "width": 0.5, "height": 0.4,
                              "material": "glass"}],
                 "mesh": {"size": 0.1}},
    "wavenumber": 3.0,
    "solver": {"num_modes": 3, "boundary": {"default": "free", "segments": [{"at": [0.3, -0.6], "condition": "fixed"}]}},
    "output": {"fields": {"grid": [31, 21]}},
}


def test_runner_acoustic_mesh_fields_and_ui(tmp_path):
    cfg = copy.deepcopy(ACOUSTIC)
    cfg["output"]["directory"] = str(tmp_path / "out")
    assert M.validate_input(cfg) == []
    res = run(cfg)
    assert res["mesh"]["num_clamped_facets"] > 0
    assert res["solver"]["boundary"]["segments"][0]["condition"] == "fixed"
    r = M.AcousticResults(str(tmp_path / "out" / "results.json"))
    row = r.rows()[0]
    f = r.fields(row)
    v = M.mesh_view(f)
    assert v is not None and len(v["void"]) > 0 and len(v["edges"]) > 0
    assert np.isfinite(v["ux"]).all() and len(v["x"]) == 3 * len(v["tri"]) // 2  # P2: 6 points, 4 triangles per cell
    # clamped bottom: u = 0 there (exactly, at the lattice points on it)
    bottom = np.abs(v["y"] + 0.6) < 1e-9
    assert bottom.any() and np.abs(np.c_[v["ux"], v["uy"], v["uz"]][bottom]).max() < 1e-12
    z = M.displacement_quantity(v, "|u|")
    fig = P.mesh_map_figure(v, z, label="|u|", arrows=P._arrow_segments(f, 4, ("ux", "uy")))
    kinds = [t.type for t in fig.data]
    assert kinds[0] == "mesh3d" and kinds.count("mesh3d") == 2  # field + void cells
    assert any(t.name == P.VOID_NAME for t in fig.data)
    fig = P.mesh_map_figure(v, z, flat=True, show_void=False, window=(-0.5, 0.5, None, None))
    assert fig.data[0].intensitymode == "cell" and len(fig.data[0].intensity) == len(v["tri"])
    assert list(fig.layout.scene.xaxis.range) == [-0.5, 0.5]


def test_optical_mesh_fields_unfold_and_expressions(tmp_path):
    cfg = {"name": "wire", "wavelength": 1.55,
           "geometry": {"domain": {"shape": "rectangle", "width": 3.0, "height": 2.4, "material": "SiO2"},
                        "regions": [{"name": "core", "shape": "rectangle", "width": 0.5, "height": 0.22,
                                     "material": "Si", "mesh_size": 0.05}], "mesh": {"size": 0.3}},
           "solver": {"num_modes": 1, "element": {"family": "N1curl", "degree": 2}, "boundary": "pec"},
           "output": {"fields": {"grid": [41, 31]}}}
    cfg["geometry"]["symmetry"] = {"x": "pec"}
    cfg["output"]["directory"] = str(tmp_path / "out")
    run(cfg)
    r = M.Results(str(tmp_path / "out" / "results.json"))
    half = M.mesh_view(r.fields(0, 0, unfold=False))
    full = M.mesh_view(r.fields(0, 0, unfold=True))
    assert len(full["x"]) == 2 * len(half["x"]) and full["x"].min() < -1.4 and half["x"].min() > -1e-9
    # the PEC wall is not drawn as a boundary after mirroring
    assert not np.any(np.all(np.abs(full["edges"][..., 0]) < 1e-9, axis=1))
    e2 = X.evaluate("E2", full)
    assert e2.shape == full["x"].shape and np.isfinite(e2).all()
    assert np.allclose(X.evaluate("x*0 + y", full), full["y"])
    # Ex even about x = 0 under a PEC wall: mirror pairs carry equal values
    n = len(half["x"])
    assert np.allclose(full["Ex"][n:], full["Ex"][:n])
    assert np.allclose(full["Ey"][n:], -full["Ey"][:n])
    fig = P.mesh_components_figure(full)
    assert len(fig.data) == 4 and all(t.type == "mesh3d" for t in fig.data)
    # older files without the mesh copy still work (grid only)
    assert M.mesh_view({"x": np.zeros(2)}) is None


def test_unfold_mesh_parities_synthetic():
    f = {"x": np.array([0.0, 1.0]), "y": np.array([0.0, 1.0]),
         **{k: np.ones((2, 2), complex) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")},
         "mesh_x": np.array([0.0, 1.0, 0.0]), "mesh_y": np.array([0.0, 0.0, 1.0]), "mesh_tri": np.array([[0, 1, 2]]),
         "mesh_tag": np.array([1]), "mesh_edges": np.array([[[0.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]]),
         **{f"mesh_{k}": np.ones(3, complex) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")}}
    out = unfold(f, {"center": [0.0, 0.0], "planes": {"x": "pmc", "y": "pec"}})
    assert len(out["mesh_x"]) == 12 and len(out["mesh_tri"]) == 4
    assert sorted(set(np.round(out["mesh_Ex"].real, 6))) == [-1.0, 1.0]
    assert len(out["mesh_edges"]) == 4  # edges on both walls dropped; the hypotenuse mirrored twice


# ------------------------------------------------------------------ UI: structure, boundary picking, physics switch
def test_geometry_and_mesh_views_mark_void(tmp_path):
    cfg = copy.deepcopy(ACOUSTIC)
    fig = P.geometry_figure(cfg, void_materials={"vac"})
    void = [t for t in fig.data if t.fillpattern and t.fillpattern.shape == "/"]
    assert len(void) == 1 and P.VOID_NAME in void[0].name
    mb = build_mesh(Geometry.from_dict(cfg["geometry"]))
    m = mesh_arrays(mb)
    fig = P.mesh_figure(m, void_materials={"vac"})
    assert any(P.VOID_NAME in (t.name or "") for t in fig.data)
    hx, hy = P.hatch_segments(np.array([[[0, 0], [1, 0], [0, 1]]], float), 0.1)
    assert len(hx) > 10 and np.nanmax(hx + hy) <= 1 + 1e-9 and np.nanmin(hx) >= -1e-9


def test_app_physics_switch_and_boundary_picking(tmp_path):
    from capivarax.ui.app import App

    app = App(str(tmp_path))
    app.view()
    names = app._tab_names()
    assert names[-3:] == ["Sweeps", "Chi2 (SHG, SPDC)", "Brillouin"] and app._tab_items()[4][1].objects[0] is app.tab_boundaries
    app._load_text(M.dump_input(copy.deepcopy(ACOUSTIC)))
    assert app.physics.value == "mechanical"
    assert app._tab_names() == names[:-3] + ["Brillouin"] and len(app.tabs.objects) == 9
    assert app._tab_items()[4][1].objects[0] is app.tab_ac_boundaries
    assert app.void_mats == {"vac"}
    assert app.bc_spec["segments"][0]["at"] == [0.3, -0.6]
    app.bc_spec = {"default": "free"}
    mb = build_mesh(Geometry.from_dict(ACOUSTIC["geometry"]))
    app.bc_load_mesh(mesh_arrays(mb))
    rows = app.bc_rows
    assert len(rows) >= 6 and all(r["condition"] == "free" for r in rows)
    # click the bottom segment, box-select the two ridge sides
    bottom = next(i for i, r in enumerate(rows) if abs(r["at"][1] + 0.6) < 1e-9)
    app._bc_click(type("E", (), {"new": {"points": [{"customdata": [bottom, 0, "free", 2.0]}]}})())
    assert app.bc_rows[bottom]["condition"] == "fixed"
    sides = [i for i, r in enumerate(rows) if abs(abs(r["at"][0]) - 0.25) < 1e-9]
    assert len(sides) == 2
    app._bc_select(type("E", (), {"new": {"points": [{"customdata": [i, 0, "free", 0.2]} for i in sides]}})())
    assert sum(r["condition"] == "fixed" for r in app.bc_rows) == 3
    inp = app._ac_input()
    assert len(inp["solver"]["boundary"]["segments"]) == 3 and M.validate_input(inp) == []
    app.bc_apply.value = "free"
    app._bc_apply_to([bottom])
    assert sum(r["condition"] == "fixed" for r in app.bc_rows) == 2
    assert app.cfg["solver"]["boundary"] == app._bc_input()  # picked segments are in the input (and the editor)
    app._bc_reset()
    assert app._bc_input() == "free" and app.cfg["solver"]["boundary"] == "free"
    app.physics.value = "optical"
    assert "Sweeps" in app._tab_names() and app.void_mats == set()


def test_physics_switch_keeps_or_resets_active_tab(tmp_path):
    from capivarax.ui.app import App

    app = App(str(tmp_path))
    app.view()
    app._goto("Sweeps")  # not in the mechanical set
    app.physics.value = "mechanical"
    assert app.tabs.active == 0
    app._goto("Modes")  # same name, same place in both sets
    app.physics.value = "optical"
    assert app._tab_names()[app.tabs.active] == "Modes"
    app.physics.value = "mechanical"
    app._goto("Mesh")
    app.physics.value = "optical"
    assert app._tab_names()[app.tabs.active] == "Mesh"


# ------------------------------------------------------------------ switching solvers converts the input
ROD = os.path.join(os.path.dirname(__file__), "..", "examples", "silica_rod_acoustic.yaml")


def test_convert_physics_round_trip():
    cfg = M.parse_input(open(ROD).read())
    opt = M.convert_physics(cfg, "optical")
    assert M.physics_of(opt) == "optical" and "physics" not in opt and "wavenumber" not in opt
    assert opt["wavelength"] == 1.55 and opt["solver"]["element"]["family"] == "N1curl"
    assert opt["geometry"] == cfg["geometry"] and opt["materials"] == cfg["materials"]
    assert opt["output"]["directory"] == cfg["output"]["directory"]
    assert M.validate_input(opt) == []
    back = M.convert_physics(opt, "acoustic", M.physics_settings(cfg))
    assert back == cfg
    # optical-only geometry (PML, symmetry) is put aside, not carried into the elastic input
    o2 = copy.deepcopy(opt)
    o2["geometry"]["pml"] = {"shape": "circular", "thickness": 0.1}
    o2["geometry"]["symmetry"] = {"x": "pmc"}
    ac = M.convert_physics(o2, "acoustic")
    assert "pml" not in ac["geometry"] and "symmetry" not in ac["geometry"] and M.validate_input(ac) == []
    assert M.convert_physics(ac, "optical", M.physics_settings(o2))["geometry"]["pml"]["thickness"] == 0.1


def test_app_acoustic_example_then_optical(tmp_path):
    """Gustavo's report: after loading silica_rod_acoustic the optical solver could not be run."""
    from capivarax.ui.app import App

    app = App(str(tmp_path))
    app.view()
    app._load_text(open(ROD).read())
    assert app.physics.value == "mechanical" and app.cfg["physics"] == "acoustic"
    assert app.ac_mode.value == "sweep" and app.ac_nq.value == 12  # acoustic forms follow the example
    app.ac_modes.value = 20  # acoustic forms write into the input and the editor
    assert app.cfg["solver"]["num_modes"] == 20 and "num_modes: 20" in app.editor.value
    app._goto("Run & sweeps")
    app.physics.value = "optical"
    assert app._tab_names()[app.tabs.active] == "Run & sweeps"
    assert M.physics_of(app.cfg) == "optical" and "wavenumber" not in app.cfg and M.validate_input(app.cfg) == []
    assert "physics: acoustic" not in app.editor.value and "wavelength: 1.55" in app.editor.value
    app.sw_wl.value = 1.3
    assert app.cfg["wavelength"] == 1.3 and "physics" not in app.cfg
    app.physics.value = "mechanical"  # acoustic settings come back, optical ones are kept aside
    assert app.cfg["solver"]["num_modes"] == 20 and app.cfg["wavenumber"]["stop"] == 12.0
    assert "wavelength" not in app.cfg
    app.sw_wl.value = 1.0  # hidden optical forms never write into an acoustic input
    assert "wavelength" not in app.cfg and app.cfg["physics"] == "acoustic"
    app.physics.value = "optical"
    assert app.cfg["wavelength"] == 1.3
    # loading an optical example from the mechanical side moves the switch back
    app.physics.value = "mechanical"
    app._load_text(M.DEFAULT_INPUT)
    assert app.physics.value == "optical" and "Sweeps" in app._tab_names()
    # the optical Run refuses an acoustic input instead of running the elastic solver
    app.cfg = M.parse_input(open(ROD).read())
    app._start_run()
    assert app.job is None and "mechanical" in app.run_status.object
