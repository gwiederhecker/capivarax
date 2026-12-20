"""Live Python API (capivarax.api): mesh/dof data, scipy matrices, modes, fields, Brillouin, sweeps."""

import functools

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from capivarax import api  # noqa: E402
from capivarax.builder import GeometryError, Model, circle, rect  # noqa: E402
from capivarax.runner import run  # noqa: E402


def strip(w=0.8, size=0.3):
    m = Model("Si3N4 strip in oxide")
    m.domain(rect(3.0, 2.0), "SiO2")
    m.add("core", rect(w, 0.4), "Si3N4", mesh_size=0.08)
    m.mesh(size=size)
    return m.set(wavelength=1.55, solver={"num_modes": 2, "element": {"family": "N1curl", "degree": 2}})


@pytest.fixture(scope="module")
def sim():
    return strip().optical()


@pytest.fixture(scope="module")
def modes(sim):
    return sim.solve()


def test_modes_match_capivarax_run(sim, modes):
    res = run(strip().to_dict(), write=False)
    ref = res["solves"][0]["modes"]
    for md, r in zip(modes, ref):
        assert md.neff.real == pytest.approx(r["neff"][0], abs=1e-9)
        assert md.properties["effective_area_um2"] == pytest.approx(r["effective_area_um2"], rel=1e-8)
        assert md.properties["group_index"] == pytest.approx(r["group_index"], rel=1e-8)


def test_mesh_data(sim):
    mesh = sim.mesh
    s = mesh.summary()
    assert s["triangles"] == mesh.num_cells == sim.info()["num_cells"]
    assert sum(r["triangles"] for r in s["regions"].values()) == s["triangles"]
    assert s["regions"]["core"]["h_max"] <= 0.08 * 1.3
    assert len(mesh.region_cells("core")) == s["regions"]["core"]["triangles"]
    assert mesh.areas().sum() == pytest.approx(6.0)
    assert 0 < mesh.quality().min() <= 1


def test_dof_info(sim):
    d = sim.dofs
    c = d.counts()
    info = sim.info()
    assert c["total"] == info["num_dofs"]
    assert c["e_t"] == info["num_dofs_transverse"] and c["e_z"] == info["num_dofs_longitudinal"]
    assert (d.space_index >= 0).all() and (d.entity_dim >= 0).all()
    # N1curl degree 2: 2 dofs per edge, 2 per cell; Lagrange P2 e_z on vertices and edges
    et = d.of("e_t")
    assert set(np.unique(d.entity_dim[et])) == {1, 2}
    assert set(np.unique(d.entity_dim[d.of("e_z")])) == {0, 1}
    # PEC: constrained dofs lie on the outer boundary
    xy = d.coords[d.constrained]
    on_edge = np.isclose(np.abs(xy[:, 0]), 1.5) | np.isclose(np.abs(xy[:, 1]), 1.0)
    assert on_edge.all() and len(xy) > 0
    assert d.cell_dofs["e_t"].shape == (sim.mesh.num_cells, 8)


def test_matrices_residual_and_scipy_eigensolver(sim, modes):
    import scipy.sparse.linalg as sla

    A = sim.matrices(1.55)
    n = sim.dofs.n
    assert A.shape == (n, n)
    for k in ("K0", "K1", "K2", "M"):  # lossless: Hermitian blocks
        B = A[k]
        assert abs(B - B.getH()).max() <= 1e-10 * abs(B).max()
    assert A.residual(modes[0]) < 1e-7
    R = A.reduced()
    assert R.shape[0] == len(sim.dofs.free)
    assert R.residual(modes[0]) < 1e-7
    # fixed beta: K(beta) u = k0^2 M u with scipy on the free dofs gives back k0
    vals, vecs = sla.eigs(R.stiffness(modes[0].beta.real), k=2, M=R.M, sigma=(2 * np.pi / 1.55) ** 2)
    k0 = np.sqrt(vals[np.argmin(abs(vals - (2 * np.pi / 1.55) ** 2))])
    assert k0.real == pytest.approx(2 * np.pi / 1.55, rel=1e-8)
    # the eigenvector, put back on the full dofs, is the solver's mode up to a factor
    v = R.expand(vecs[:, np.argmin(abs(vals - (2 * np.pi / 1.55) ** 2))], n)
    u = modes[0].vector
    assert abs(np.vdot(u, A.M @ v)) / np.sqrt(abs(np.vdot(u, A.M @ u)) * abs(np.vdot(v, A.M @ v))) == pytest.approx(1, abs=1e-6)
    raw = sim.matrices(1.55, raw=True)
    assert not raw.constrained.any()
    assert abs(raw.K0 - A.K0).max() > 0  # BC rows differ
    free = sim.dofs.free
    assert abs(raw.M[free][:, free] - A.M[free][:, free]).max() < 1e-12


def test_fields_power_and_plots(tmp_path, modes):
    md = modes[0]
    f = md.field()
    P = f.integrate(lambda v, x, y: 0.5 * np.real(v["Ex"] * np.conj(v["Hy"]) - v["Ey"] * np.conj(v["Hx"])))
    assert P == pytest.approx(1.0, rel=1e-6)
    vals = md.eval([0.0, 10.0], [0.0, 0.0], "Ey")
    assert np.isfinite(vals[0]) and np.isnan(vals[1])
    parts = md.parts()
    assert sum(len(v) for v in parts.values()) == len(md.vector)
    for comp in (None, "Ex", "Sz", "|H|"):
        md.plot(comp, path=str(tmp_path / f"f_{comp}.png".replace("|", "")))
    md.save(str(tmp_path / "mode.npz"))
    from capivarax.femfield import FEMField

    assert FEMField.load(str(tmp_path / "mode.npz")).components == f.components


def test_plots_of_mesh_dofs_matrix(tmp_path, sim):
    sim.mesh.plot(path=str(tmp_path / "mesh.png"))
    sim.mesh.plot(color_by="size", path=str(tmp_path / "size.png"))
    sim.dofs.plot(mesh=sim.mesh, path=str(tmp_path / "dofs.png"))
    sim.matrices().spy("M", path=str(tmp_path / "spy.png"))
    for p in ("mesh", "size", "dofs", "spy"):
        assert (tmp_path / f"{p}.png").stat().st_size > 1000


def test_overlap_fixed_beta_and_material_change(modes):
    sim = strip().optical()
    md = sim.solve(num_modes=2)
    assert sim.overlap(md[0], md[0]) == pytest.approx(1.0)
    assert sim.overlap(md[0], md[1]) < 1e-3
    mb = sim.solve_beta(neff=md[0].neff.real, num_modes=1)
    assert mb[0].wavelength == pytest.approx(1.55, rel=1e-6)
    n_ox = md[0].neff.real
    sim.set_material("core", "Si")
    assert sim.solve(num_modes=1)[0].neff.real > n_ox + 1.0
    sim.define_material("glass", {"optical": {"type": "isotropic", "n": 1.6}})
    sim.set_material("core", "glass")
    assert sim.permittivity("core")[0, 0].real == pytest.approx(2.56)


def test_symmetry_rescaled_like_runner():
    m = strip().symmetry(x="pec")
    res = run(m.to_dict(), write=False)
    md = m.optical().solve(num_modes=1)[0]
    assert md.properties["effective_area_um2"] == pytest.approx(res["solves"][0]["modes"][0]["effective_area_um2"], rel=1e-8)


def test_sweep_records_errors_and_grid(tmp_path):
    @functools.lru_cache(maxsize=1)
    def sim_for(w):
        return strip(w).optical()

    def point(w, wl):
        if w > 1.0:
            raise ValueError("too wide")
        md = sim_for(w).solve(wl, 1)[0]
        return {"neff": md.neff.real, "mode": {"aeff": md.properties["effective_area_um2"]}}

    res = api.sweep(point, w=[0.7, 0.9, 1.1], wl=[1.5, 1.6], save=str(tmp_path / "s.csv"), verbose=False)
    assert res.shape == (3, 2) and len(res) == 6 and len(res.errors) == 2
    g = res.grid("neff")
    assert np.isnan(g[2]).all() and (g[1] > g[0]).all() and (g[:2, 0] > g[:2, 1]).all()
    assert "mode.aeff" in res.columns
    txt = (tmp_path / "s.csv").read_text()
    assert txt.splitlines()[0].startswith("w,wl,neff") and "too wide" in txt
    res.save(str(tmp_path / "s.json"))
    res.plot("wl", "neff", by="w", path=str(tmp_path / "sweep.png"))
    with pytest.raises(ValueError):
        api.sweep(point, w=[1.2], wl=[1.55], on_error="raise", verbose=False)


def test_mesh_controls_and_convergence():
    m = strip()
    m.refine("core", edge_mesh_size=0.03, edge_distance=0.1)
    assert m.region("core").edge_mesh_size == 0.03
    with pytest.raises(GeometryError):
        m.refine("domain", edge_mesh_size=0.1)
    c = m.copy().scale_mesh(0.5)
    assert c.to_dict()["geometry"]["mesh"]["size"] == 0.15 and c.region("core").mesh_size == 0.04
    res = api.mesh_convergence(strip(), [2.0, 1.0, 0.7], lambda s: {"neff": s.solve(1.55, 1)[0].neff.real},
                               verbose=False)
    assert np.all(np.diff(res["num_dofs"]) > 0)
    n = res["neff"]
    assert abs(n[2] - n[1]) < abs(n[1] - n[0])


def test_mesh_zone_refines_without_a_material(tmp_path):
    m = strip()
    m.mesh_zone(rect(1.0, 0.6, center=(-1.0, 0.5)), size=0.04, transition=0.1)
    m.mesh_zone(circle(0.3, center=(1.0, -0.5)), size=0.05)
    d = m.to_dict()
    assert d["geometry"]["mesh"]["refine"][0] == {"shape": "rectangle", "center": [-1.0, 0.5], "width": 1.0,
                                                  "height": 0.6, "size": 0.04, "transition": 0.1}
    m.check()
    a = strip().mesh_arrays()
    b = m.mesh_arrays()
    assert len(b["triangles"]) > len(a["triangles"]) + 200
    assert set(b["region_names"]) == {"domain", "core"}  # no new region
    p, t = b["points"], b["triangles"]
    cen = p[t].mean(axis=1)
    inside = (np.abs(cen[:, 0] + 1.0) < 0.4) & (np.abs(cen[:, 1] - 0.5) < 0.2)
    h = np.linalg.norm(p[t] - p[np.roll(t, -1, axis=1)], axis=2).max(axis=1)
    assert h[inside].max() < 0.04 * 1.5
    assert m.copy().scale_mesh(2).to_dict()["geometry"]["mesh"]["refine"][1]["size"] == 0.1
    m.plot(str(tmp_path / "zones.png"))
    m.plot_mesh(str(tmp_path / "zones_mesh.png"))


def test_acoustic_and_brillouin_on_shared_mesh():
    m = Model.from_yaml("examples/silica_rod_brillouin.yaml").scale_mesh(1.6)
    b = m.brillouin()
    r = b.run(num_acoustic=6)
    assert r["q"] == pytest.approx(2 * r["pump"].beta.real, rel=1e-9)  # backward, mirrored Stokes
    assert len(r["couplings"]) == len(r["acoustic"]) > 0
    a = r["acoustic"][0]
    A = b.acoustic.matrices(r["q"])
    assert A.residual(a) < 1e-8
    assert b.acoustic.dofs.counts()["u_x"] * 3 == A.shape[0]
    assert a.field().components == ["ux", "uy", "uz"]
    k = int(np.argmax([c["gain_peak_per_W_per_m"] for c in r["couplings"]]))
    mp = b.maps(r["pump"], r["stokes"], r["acoustic"][k])
    assert "deps_pe_xx" in mp.components
    G = b.spectrum(np.linspace(4, 8, 200), r["couplings"])
    assert G.max() > 0


def test_builder_simulation_dispatch():
    assert isinstance(strip().simulation(), api.OpticalSimulation)
    m = Model.from_yaml("examples/silica_rod_acoustic.yaml").scale_mesh(1.5)
    s = m.simulation()
    assert isinstance(s, api.AcousticSimulation)
    md = s.solve(num_modes=3)
    assert len(md) == 3 and md[0].frequency_GHz >= 0
    assert md[2].properties["family"] == md[2].family


@pytest.mark.parametrize("name", ["fem_data_tour", "width_wavelength_sweep", "mesh_convergence"])
def test_api_example_models_check(name):
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(__file__), "..", "examples", "python", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.build(1.2) if name == "width_wavelength_sweep" else mod.build()
    assert m.check() == []
