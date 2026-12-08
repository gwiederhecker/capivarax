"""Rectangular PML: exact multilayer reference, leaky capillary benchmark, plumbing."""

import copy
import os

import numpy as np
import pytest

from capivarax.analytic import capillary_modes, find_mode
from capivarax.symmetry import apply_symmetry
from capivarax.transforms import CartesianPML

from test_fem_analytic import _fiber_modes

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.join(HERE, "..", "examples", "capillary_arf.yaml")


def test_multilayer_reproduces_step_index_fibre():
    n1, n2, a, wl = 1.45, 1.40, 2.0, 1.55
    k0 = 2 * np.pi / wl
    _, ex = _fiber_modes(n1, n2, a, wl)
    assert abs(find_mode(ex["HE11"] + 1e-4, k0, [a], [n1, n2], 1) - ex["HE11"]) < 1e-12
    assert abs(find_mode(ex["TE01"] + 1e-4, k0, [a], [n1, n2], 0, "TE") - ex["TE01"]) < 1e-12
    assert abs(find_mode(ex["TM01"] + 1e-4, k0, [a], [n1, n2], 0, "TM") - ex["TM01"]) < 1e-12
    # a fictitious interface inside the cladding changes nothing
    assert abs(find_mode(ex["HE11"] + 1e-4, k0, [a, 3.0], [n1, n2, n2], 1) - ex["HE11"]) < 1e-12


def test_capillary_exact_is_leaky_and_ordered():
    r = capillary_modes(1.55, 10.0, 0.5, 1.45)
    for v in r.values():
        assert 0.99 < v["neff"].real < 1 and v["neff"].imag > 0
    assert r["HE11"]["neff"].imag < r["TE01"]["neff"].imag < r["TM01"]["neff"].imag


def test_pml_strength_and_inner_box():
    p = CartesianPML((-5, -4, 5, 4), 1.0, order=2, reflection=1e-8, sides=("right", "top"), n_background=1.0)
    assert p.inner == (-5, -4, 4, 3)
    k0 = 2 * np.pi / 1.55
    # guided shift (n_target > n_b): normal incidence, R = exp(-2 k0 n sigma0 d / (m + 1))
    s = p.sigma_for(1.55, n_target=1.2)
    assert np.isclose(np.exp(-2 * k0 * 1.0 * s * 1.0 / 3), 1e-8)
    # leaky shift: transverse index sqrt(1 - 0.998^2)
    s2 = p.sigma_for(1.55, n_target=0.998)
    assert np.isclose(s2 / s, 1 / np.sqrt(1 - 0.998**2))
    with pytest.raises(ValueError):
        CartesianPML((0, 0, 1, 1), 0.6)


def test_symmetry_removes_pml_on_mirror_planes():
    cfg = {"geometry": {"domain": {"shape": "rectangle", "width": 4, "height": 4, "material": "air"},
                        "pml": {"thickness": 0.5}, "symmetry": {"x": "pec", "y": "pmc"}}}
    out, _ = apply_symmetry(cfg)
    assert out["geometry"]["pml"]["sides"] == ["right", "top"]


@pytest.mark.slow
def test_pml_leaves_guided_mode_real():
    """Guided step-index fibre with a PML: same n_eff, negligible imaginary part."""
    from conftest import const_material, make_solver
    from capivarax.materials import MaterialLibrary

    lib = MaterialLibrary([const_material("core", 1.45), const_material("clad", 1.40)])
    n1, n2, a, wl = 1.45, 1.40, 2.0, 1.55
    _, ex = _fiber_modes(n1, n2, a, wl)
    geom = {"domain": {"shape": "rectangle", "width": 12, "height": 12, "material": "clad"},
            "regions": [{"name": "core", "shape": "circle", "radius": a, "material": "core", "mesh_size": 0.2}],
            "pml": {"thickness": 1.5}, "mesh": {"size": 0.4, "order": 2}}
    from capivarax.geometry import Geometry
    tr = Geometry.from_dict(geom).pml_transform()
    s = make_solver(geom, lib, transform=tr)
    md = s.solve_wavelength(wl, 2)[0]
    assert abs(md.neff.real - ex["HE11"]) < 2e-5
    assert abs(md.neff.imag) < 1e-9
    props = s.mode_properties(md, group_index=False)
    assert props["pml_energy_fraction"] < 1e-3  # evanescent tail only


@pytest.mark.slow
def test_capillary_leakage_vs_exact(tmp_path):
    """Anti-resonant capillary HE11: complex n_eff against the exact multilayer solution."""
    import yaml

    from capivarax.runner import run

    with open(EXAMPLE) as fh:
        cfg = yaml.safe_load(fh)
    cfg = copy.deepcopy(cfg)
    cfg["geometry"]["mesh"]["size"] = 0.6
    cfg["geometry"]["regions"][0].update(mesh_size=0.18, edge_mesh_size=0.18)
    cfg["output"] = {"directory": str(tmp_path), "group_index": True}
    cfg["solver"]["n_target"] = 0.9983
    res = run(cfg, write=False)
    ex = capillary_modes(1.55, 10.0, 0.5, 1.45)["HE11"]["neff"]
    modes = res["solves"][0]["modes"]
    m = min(modes, key=lambda m: abs(complex(*m["neff"]) - ex))
    ne = complex(*m["neff"])
    assert abs(ne.real - ex.real) < 1e-6
    assert abs(ne.imag - ex.imag) / ex.imag < 0.01
    assert res["solver"]["pml"]["n_transverse"] == "auto"
    assert m["pml_energy_fraction"] < 0.05
    assert abs(m["loss_dB_per_cm"] - 5.4796) < 0.06
    # group index of the leaky core mode: close to (just above) 1
    assert 1.0 < m["group_index"] < 1.01


@pytest.mark.parametrize("shape", ["rectangular", "circular"])
def test_pml_jacobian_is_gradient_of_map(shape):
    """J[:2, :2] = d map / d xi everywhere (needed when the PML is the inner map of a composite)."""
    import ufl
    from dolfinx import fem, mesh as dmesh
    from mpi4py import MPI

    from capivarax.transforms import make_pml

    msh = dmesh.create_rectangle(MPI.COMM_WORLD, [[-4, -4], [4, 4]], [24, 24])
    p = make_pml({"shape": shape, "thickness": 1.5, "order": 2}, (-4, -4, 4, 4),
                 {"shape": "rectangle", "center": [0, 0], "width": 8, "height": 8})
    p.setup(msh)
    p.set_wavelength(1.0, n_domain=1.0, n_target=0.99)
    x = ufl.SpatialCoordinate(msh)
    J = p.jacobian(x)
    G = ufl.grad(p.map(x))
    diff = sum(abs(J[i, j] - G[i, j]) ** 2 for i in range(2) for j in range(2))
    err = fem.assemble_scalar(fem.form(ufl.real(diff) * ufl.dx(metadata={"quadrature_degree": 6})))
    ref = fem.assemble_scalar(fem.form(ufl.real(sum(abs(J[i, j]) ** 2 for i in range(2) for j in range(2)))
                                       * ufl.dx(metadata={"quadrature_degree": 6})))
    assert abs(err) < 1e-20 * abs(ref) + 1e-24
    assert p.sigma0 > 0


def test_symmetry_clips_circular_domain():
    cfg = {"geometry": {"domain": {"shape": "circle", "center": [1, 2], "radius": 5, "material": "air"},
                        "pml": {"shape": "circular", "thickness": 1.0}, "symmetry": {"x": "pec", "y": "pmc"}}}
    out, info = apply_symmetry(cfg)
    g = out["geometry"]
    assert g["clip"] == [1, 2, 6, 7] and info["factor"] == 4
    assert g["pml"]["center"] == [1.0, 2.0] and g["pml"]["inner_radius"] == 4.0
    assert out["solver"]["boundary"] == {"default": "pec", "left": "pec", "bottom": "pmc"}


@pytest.mark.slow
def test_circular_pml_capillary_vs_exact():
    """Circular PML in a quarter disk: capillary HE11 against the exact multilayer solution."""
    import yaml

    from capivarax.runner import run

    with open(os.path.join(HERE, "..", "examples", "capillary_arf_circular.yaml")) as fh:
        cfg = yaml.safe_load(fh)
    cfg["geometry"]["mesh"]["size"] = 0.6
    cfg["geometry"]["regions"][0].update(mesh_size=0.18, edge_mesh_size=0.18)
    cfg["solver"]["n_target"] = 0.9983
    res = run(cfg, write=False)
    ex = capillary_modes(1.55, 10.0, 0.5, 1.45)["HE11"]["neff"]
    m = min(res["solves"][0]["modes"], key=lambda m: abs(complex(*m["neff"]) - ex))
    ne = complex(*m["neff"])
    assert abs(ne.real - ex.real) < 1e-6
    assert abs(ne.imag - ex.imag) / ex.imag < 0.01
    assert res["solver"]["pml"]["type"] == "cylindrical_pml"
    assert m["pml_energy_fraction"] < 0.05
