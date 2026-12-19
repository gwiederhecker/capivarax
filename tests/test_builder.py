"""Python geometry API (capivarax.builder): shapes, YAML output, checks, examples."""

import glob
import importlib.util
import math
import os

import numpy as np
import pytest
import yaml

from capivarax.builder import (GeometryError, Model, box, circle, ellipse, hole_lattice, polygon, rect, ridge,
                               trapezoid)

HERE = os.path.dirname(__file__)
EXAMPLES = os.path.join(HERE, "..", "examples")
YAML_EXAMPLES = sorted(glob.glob(os.path.join(EXAMPLES, "*.yaml")))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(EXAMPLES, "python", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _example(name):
    with open(os.path.join(EXAMPLES, f"{name}.yaml")) as fh:
        return yaml.safe_load(fh)


def simple(wavelength=1.55):
    m = Model("test", wavelength=wavelength)
    m.domain(rect(6, 4), "Air")
    m.layer("sub", -2, 0, "SiO2")
    m.add("core", rect(1.0, 0.4, center=(0, 0.2)), "Si3N4", mesh_size=0.05)
    m.mesh(size=0.3)
    return m


# ---- shapes ---------------------------------------------------------------------------------


def test_shape_specs_match_yaml_conventions():
    assert rect(2, 1, (1, 0)).spec == {"shape": "rectangle", "center": [1.0, 0.0], "width": 2.0, "height": 1.0}
    assert box(-1, -0.5, 3, 0.5).spec == rect(4, 1, (1, 0)).spec
    assert circle(0.5).spec == {"shape": "circle", "center": [0.0, 0.0], "radius": 0.5}
    t = ridge(1.2, 0.3, 60, base_y=0.3)
    assert t.kind == "trapezoid"
    assert t.spec["top_width"] == 1.2
    assert t.spec["bottom_width"] == pytest.approx(1.2 + 2 * 0.3 / math.tan(math.radians(60)))
    assert t.spec["center"] == pytest.approx([0.0, 0.45])
    assert ridge(1.0, 0.5, 90).spec["bottom_width"] == 1.0
    assert ridge(1.5, 0.3, 60, width_at="bottom").spec["bottom_width"] == 1.5


@pytest.mark.parametrize("bad", [lambda: rect(0, 1), lambda: circle(-1), lambda: polygon([(0, 0), (1, 1)]),
                                 lambda: polygon([(0, 0), (1, 1), (2, 2)]), lambda: ridge(0.2, 1.0, 30, width_at="bottom"),
                                 lambda: hole_lattice(1.0, radius=0.6, rings=2),
                                 lambda: hole_lattice(1.0, radius=0.2, diameter=0.4, rings=2)])
def test_bad_shapes_raise(bad):
    with pytest.raises(GeometryError):
        bad()


def test_contains_bbox_area():
    r = rect(2, 1, (1, 0))
    assert r.contains([1, 2, 2.01], [0, 0.5, 0]).tolist() == [True, True, False]
    assert r.bbox() == (0, -0.5, 2, 0.5)
    e = ellipse(2, 1)
    assert e.area() == pytest.approx(2 * math.pi)
    p = polygon([(0, 0), (2, 0), (0, 2)])
    assert p.area() == pytest.approx(2)
    assert p.contains([0.5, 1.5], [0.5, 1.5]).tolist() == [True, False]
    tz = trapezoid(2, 1, 1)
    assert tz.area() == pytest.approx(1.5)
    assert tz.contains([0.9, 0.9], [-0.4, 0.4]).tolist() == [True, False]


def test_polygon_stored_counter_clockwise():
    cw = polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
    p = np.asarray(cw.spec["points"])
    signed = 0.5 * (np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    assert signed > 0


def test_hole_lattice_sites():
    h = hole_lattice(2.0, diameter=0.8, rings=3)
    assert len(h.outlines()) == 6 + 12 + 18
    assert hole_lattice(2.0, diameter=0.8, rings=3, missing=2).area() == pytest.approx(30 * math.pi * 0.16)
    assert hole_lattice(1.0, radius=0.2, rings=1, lattice="square").bbox() == pytest.approx((-1.2, -1.2, 1.2, 1.2))
    assert bool(h.contains(2.0, 0.0)) and not bool(h.contains(0.0, 0.0))


def test_transforms():
    r = rect(2, 1, (1, 0))
    assert r.translate(1, 1).spec["center"] == [2.0, 1.0]
    q = r.rotate(90)  # about its own centre: stays a rectangle, width/height swapped
    assert q.kind == "rectangle" and (q.spec["width"], q.spec["height"]) == (1.0, 2.0)
    q = r.rotate(90, about=(0, 0))
    assert q.spec["center"] == pytest.approx([0.0, 1.0])
    p = r.rotate(30)
    assert p.kind == "polygon" and p.area() == pytest.approx(2.0)
    assert r.moved_to(5, 5).center == (5.0, 5.0)
    assert trapezoid(2, 1, 1).mirror("y").spec["top_width"] == 2.0
    assert circle(1, (1, 2)).mirror("x", at=0).spec["center"] == [-1.0, 2.0]
    with pytest.raises(GeometryError):
        ellipse(2, 1).rotate(45)
    assert ellipse(2, 1).rotate(90).spec["rx"] == 1.0
    with pytest.raises(GeometryError):
        hole_lattice(2.0, radius=0.3, rings=2).rotate(30)


# ---- model ----------------------------------------------------------------------------------


def test_model_to_dict_and_yaml_roundtrip():
    m = simple()
    m.set(wavelength=1.55, solver={"num_modes": 2})
    d = m.to_dict()
    assert list(d) == ["name", "geometry", "wavelength", "solver"]
    assert any("geometry only" in w for w in simple(wavelength=None).check())
    assert d["geometry"]["domain"] == {"shape": "rectangle", "center": [0.0, 0.0], "width": 6.0, "height": 4.0,
                                       "material": "Air"}
    assert [r["name"] for r in d["geometry"]["regions"]] == ["sub", "core"]
    assert d["geometry"]["regions"][0]["center"] == [0.0, -1.0]
    assert yaml.safe_load(m.to_yaml(header="hello")) == d
    assert m.to_yaml(header="hello").startswith("# hello\n")
    assert m.check() == []


def test_float_noise_is_cleaned():
    m = Model("noise")
    m.domain(rect(0.1 + 0.2, 1), "Air")
    assert m.to_dict()["geometry"]["domain"]["width"] == 0.3


def test_material_at_and_ring_fill():
    m = simple()
    assert m.material_at(0, 0.2) == "Si3N4"
    assert m.material_at(0, -1) == "SiO2"
    assert m.material_at(2.5, 1.5) == "Air"
    m.ring("cap", 0.2, 0.3, "Si", center=(2, -1))
    assert m.region("cap_inside").material == "SiO2"  # what was there before the ring
    assert m.material_at(2.25, -1) == "Si"
    assert m.material_at(2, -1) == "SiO2"


def test_names_and_order():
    m = simple()
    with pytest.raises(GeometryError):
        m.add("core", circle(0.1), "Si")
    with pytest.raises(GeometryError):
        m.add("bad name", circle(0.1), "Si")
    m.remove("core")
    assert [r.name for r in m.regions] == ["domain", "sub"]
    with pytest.raises(KeyError):
        m.remove("core")


def test_layers_stack():
    m = Model("stack")
    m.domain(rect(4, 4), "Air")
    m.layers([("box", 2.0, "SiO2"), ("film", 0.3, "Si3N4")], start=-2.0)
    assert m.region("film").shape.bbox() == pytest.approx((-2, 0, 2, 0.3))
    c = Model("c").domain(circle(3), "Air")
    with pytest.raises(GeometryError):
        c.layer("x", 0, 1, "SiO2")


def test_set_rejects_geometry_and_removes_with_none():
    m = simple()
    with pytest.raises(GeometryError):
        m.set(geometry={})
    m.set(wavelength=1.55)
    m.set(wavelength=None)
    assert "wavelength" not in m.to_dict()


# ---- checks ---------------------------------------------------------------------------------


def test_check_unknown_material():
    m = simple().add("x", circle(0.1, (2, 1)), "Unobtainium")
    with pytest.raises(GeometryError, match="Unobtainium"):
        m.check()
    m.define_material("Unobtainium", {"optical": {"type": "isotropic", "n": 2.0}})
    assert m.check() == []


def test_check_regions_outside_hidden_and_cut():
    m = simple().add("far", circle(0.2, (10, 10)), "Si")
    with pytest.raises(GeometryError, match="outside"):
        m.check()
    m = simple().add("edge", circle(0.5, (3, 0)), "Si")
    assert any("cut off" in w for w in m.check())
    m = simple()
    m.add("small", rect(0.2, 0.2, center=(0, 0.2)), "Si")
    m.add("big", rect(2, 1, center=(0, 0.2)), "Si3N4")
    w = m.check()
    assert any("'small'" in x and "covered" in x for x in w)
    assert not any("'sub'" in x for x in w)  # only partly covered
    with pytest.raises(GeometryError):
        m.check(raise_on_warning=True)


def test_check_schema_and_symmetry():
    m = simple().set(solver={"num_modes": "four"})
    with pytest.raises(GeometryError, match="schema"):
        m.check()
    m = simple().symmetry(x="pec")
    assert m.check() == []
    m.add("off", circle(0.1, (1, 1)), "Si")
    assert any("not mirror symmetric" in w for w in m.check())
    with pytest.raises(GeometryError):
        simple().symmetry(x="wall")
    m = simple().symmetry(x="pec").twist(period_mm=1)
    with pytest.raises(GeometryError, match="twist"):
        m.check(materials=False)


def test_pml_and_twist_options():
    m = simple().pml(0.5, sides=["left", "right"], order=2)
    assert m.to_dict()["geometry"]["pml"] == {"thickness": 0.5, "sides": ["left", "right"], "order": 2}
    with pytest.raises(GeometryError):
        simple().twist(period=1, rate=2)
    c = Model("c").domain(circle(3), "Air").pml(0.5)
    with pytest.raises(GeometryError, match="rectangular PML"):
        c.check()


# ---- the shipped examples -------------------------------------------------------------------


@pytest.mark.parametrize("path", YAML_EXAMPLES, ids=os.path.basename)
def test_yaml_examples_roundtrip_and_check(path):
    m = Model.from_yaml(path)
    assert m.check() == []
    cfg = yaml.safe_load(open(path))
    again = Model.from_dict(m.to_dict()).to_dict()
    assert again == m.to_dict()
    for k in cfg:
        if k != "geometry":
            assert m.to_dict()[k] == cfg[k]
    assert len(m.to_dict()["geometry"].get("regions", [])) == len(cfg["geometry"].get("regions", []) or [])


@pytest.mark.parametrize("name", ["si3n4_ring_air_top", "capillary_arf", "twisted_pcf"])
def test_python_examples_reproduce_yaml_geometry(name):
    built = _script(name).build().to_dict()["geometry"]
    ref = Model.from_dict(_example(name)).to_dict()["geometry"]  # normalised (explicit centres)
    assert built == ref


def test_tfln_script_matches_rounded_yaml():
    built = _script("tfln_ridge_xcut").build().to_dict()["geometry"]
    ref = Model.from_dict(_example("tfln_ridge_xcut")).to_dict()["geometry"]
    assert built["regions"][2]["bottom_width"] == pytest.approx(ref["regions"][2]["bottom_width"], abs=5e-4)
    built["regions"][2]["bottom_width"] = ref["regions"][2]["bottom_width"]
    assert built == ref


def test_save_and_plot(tmp_path):
    pytest.importorskip("matplotlib")
    m = _script("capillary_arf").build()
    path = m.save(str(tmp_path / "sub" / "cap.yaml"))
    assert os.path.exists(path) and m.path == path
    assert Model.from_yaml(path).to_dict() == m.to_dict()
    m.plot(str(tmp_path / "cap.png"))
    assert (tmp_path / "cap.png").stat().st_size > 1000


def test_cli_check(tmp_path, capsys):
    from capivarax.cli import main

    p = tmp_path / "x.yaml"
    simple().save(str(p))
    assert main(["check", str(p)]) == 0
    assert "ok" in capsys.readouterr().out
    bad = simple().add("x", circle(0.1, (2, 1)), "Unobtainium")
    p.write_text(bad.to_yaml())
    assert main(["check", str(p)]) == 1


# ---- meshing (needs gmsh + DOLFINx) ---------------------------------------------------------


def test_builder_mesh_equals_yaml_mesh():
    pytest.importorskip("dolfinx")
    from capivarax.geometry import Geometry, build_mesh, mesh_arrays

    m = _script("si3n4_ring_air_top").build()
    a = m.mesh_arrays()
    b = mesh_arrays(build_mesh(Geometry.from_dict(_example("si3n4_ring_air_top")["geometry"])))
    assert len(a["triangles"]) == len(b["triangles"])
    assert np.array_equal(np.bincount(a["cell_tags"]), np.bincount(b["cell_tags"]))
    s = m.mesh_summary()
    assert all(v > 0 for v in s["per_region"].values())
    assert s["h_min"] < 0.06 < s["h_max"]


def test_builder_mesh_applies_symmetry():
    pytest.importorskip("dolfinx")
    m = simple().symmetry(x="pec")
    p = m.mesh_arrays()["points"]
    assert p[:, 0].min() == pytest.approx(0.0, abs=1e-12)
