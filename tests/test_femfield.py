"""Native FEM field files (fem_*.npz, capivarax.femfield): format, exactness against the solver,
integrals, curved cells, and the NumPy-only reader."""

import json

import numpy as np
import pytest
import yaml

from capivarax.femfield import FORMAT, FEMField, _triangle_quadrature, load
from capivarax.runner import run

OPTICAL = """
name: fem file test (optics)
geometry:
  domain: {shape: rectangle, width: 3, height: 2, material: SiO2}
  regions:
    - {name: core, shape: rectangle, width: 0.6, height: 0.3, material: Si, mesh_size: 0.05}
  mesh: {size: 0.25}
wavelength: 1.55
solver: {num_modes: 1, element: {family: N1curl, degree: 2}}
output: {directory: out, group_index: false, fields: {grid: [41, 31]}}
"""

ACOUSTIC = """
name: fem file test (acoustics)
physics: acoustic
materials: {library: [builtin, numbat]}
geometry:
  domain: {shape: rectangle, center: [0, 0], width: 1.2, height: 1.2, material: Vacuum}
  regions:
    - {name: rod, shape: circle, center: [0, 0], radius: 0.5, material: SiO2_2013_Laude}
  mesh: {size: 0.12, order: 2}
wavenumber: 4.0
solver: {num_modes: 3, element: {degree: 2}, boundary: free}
output: {directory: out, fields: {grid: [41, 41]}}
"""


def _strictly_inside(f, X, Y, eps=1e-6):
    cell, ref = f.locate(X, Y)
    return (cell >= 0) & (ref[:, 0] > eps) & (ref[:, 1] > eps) & (1 - ref.sum(1) > eps)


def test_quadrature_exact():
    R, w = _triangle_quadrature(6)
    assert np.isclose(w.sum(), 0.5)
    # int_T xi^a eta^b = a! b! / (a + b + 2)!
    assert np.isclose(np.sum(w * R[:, 0] ** 2 * R[:, 1] ** 3), 2 * 6 / 5040)


@pytest.mark.slow
def test_optical_fem_file(tmp_path):
    p = tmp_path / "in.yaml"
    p.write_text(OPTICAL)
    res = run(str(p))
    md = res["solves"][0]["modes"][0]
    f = load(str(tmp_path / "out" / md["fem_file"]))
    assert str(f.data["format"]) == FORMAT and f.kind == "optical" and not f.continuous
    assert f.components == ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
    assert f.cells.shape[1] == 6 and f.degree == 2 and set(f.regions) == {"domain", "core"}
    assert np.isclose(f.meta["neff"][0], md["neff"][0])
    # unit power, as normalised by the solver
    P = f.integrate(lambda v, x, y: 0.5 * np.real(v["Ex"] * np.conj(v["Hy"]) - v["Ey"] * np.conj(v["Hx"])))
    assert abs(P - 1) < 1e-8
    # same field as the solver's own evaluation, away from cell edges (E_n jumps across them)
    g = dict(np.load(tmp_path / "out" / md["field_file"]))
    X, Y = np.meshgrid(g["x"], g["y"])
    inside = _strictly_inside(f, X.ravel(), Y.ravel())
    v = f.eval(["Ex", "Ey", "Ez", "Hz"], X, Y)
    for c, vals in v.items():
        a, b = vals.ravel()[inside], g[c].ravel()[inside]
        assert np.abs(a - b).max() < 1e-9 * np.abs(b).max(), c
    x, y, tri, vals = f.refine()
    assert tri.shape == (4 * len(f.cells), 3) and len(vals["Ex"]) == len(x)
    assert json.loads(str(f.data["meta"]))["mode"] == 0


@pytest.mark.slow
def test_acoustic_fem_file_curved(tmp_path):
    p = tmp_path / "in.yaml"
    p.write_text(ACOUSTIC)
    res = run(str(p))
    md = res["solves"][0]["modes"][0]
    f = FEMField.load(str(tmp_path / "out" / md["fem_file"]))
    assert f.kind == "acoustic" and f.continuous and int(f.data["mesh_degree"]) == 2
    assert f.components == ["ux", "uy", "uz"] and set(f.regions) == {"rod"}
    # shared nodes: fewer nodes than cells * 6
    assert len(f.x) < 0.5 * f.cells.size
    # curved cells: the disc area to quadrature accuracy, far better than the polygon
    area = f.integrate(lambda v, x, y: np.ones_like(x))
    assert abs(area - np.pi * 0.25) < 1e-5
    g = dict(np.load(tmp_path / "out" / md["field_file"]))
    X, Y = np.meshgrid(g["x"], g["y"])
    v = f.eval(["ux", "uy", "uz"], X, Y)
    for c in ("ux", "uy", "uz"):
        ok = np.isfinite(g[c]) & np.isfinite(v[c])
        # only points on the curved rim may be located differently (tolerances)
        assert np.sum(np.isfinite(g[c]) != np.isfinite(v[c])) <= 8
        assert np.abs(v[c][ok] - g[c][ok]).max() < 1e-10 * np.abs(g[c][ok]).max()


@pytest.mark.slow
def test_fem_only_and_off(tmp_path):
    cfg = yaml.safe_load(OPTICAL)
    cfg["output"]["fields"] = {"grid": None}
    res = run(dict(cfg, output=dict(cfg["output"], directory=str(tmp_path / "a"))))
    md = res["solves"][0]["modes"][0]
    assert "field_file" not in md and (tmp_path / "a" / md["fem_file"]).exists()
    cfg["output"]["fields"] = {"grid": [11, 11], "fem": False}
    res = run(dict(cfg, output=dict(cfg["output"], directory=str(tmp_path / "b"))))
    md = res["solves"][0]["modes"][0]
    assert "fem_file" not in md and "field_file" in md
