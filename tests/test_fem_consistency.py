"""Exact invariances and cross-driver consistency of the FEM solver (anisotropic, rotated media)."""

import numpy as np
import pytest

from brillouinx import rotations as rot
from brillouinx.geometry import Geometry, build_mesh
from brillouinx.materials import Constant, Material, MaterialLibrary, OpticalModel, builtin_library
from brillouinx.solver import OpticalModeSolver, SolverSettings
from brillouinx.transforms import DiagonalStretch

from conftest import const_material, make_solver

pytestmark = pytest.mark.slow

GEOM = {"domain": {"shape": "rectangle", "width": 3.0, "height": 2.4, "material": "clad"},
        "regions": [{"name": "core", "shape": "rectangle", "width": 1.1, "height": 0.7, "material": "core",
                     "mesh_size": 0.06}],
        "mesh": {"size": 0.15}}


def _tilted_lib(R):
    eps_c = np.diag([1.74, 1.75, 1.83]) ** 2  # KTP-like biaxial
    return MaterialLibrary([
        Material("core", OpticalModel("tensor", eps_tensor=R @ eps_c @ R.T + 0j)),
        const_material("clad", n=1.444),
    ])


def test_rotating_mesh_and_crystal_together_is_exact():
    """Rotate the mesh by theta about z and the (arbitrarily tilted, biaxial) crystal by the same
    rotation: the discrete problem is congruent, so effective indices agree to solver precision."""
    R0 = rot.euler("ZXZ", [20.0, 35.0, -50.0])  # full 3x3 tensor, eps_tz != 0
    theta = 37.0
    Rz = rot.axis_angle("z", theta)
    ref = make_solver(GEOM, _tilted_lib(R0)).solve_wavelength(1.0, 4)
    g = Geometry.from_dict(GEOM)
    mb = build_mesh(g)
    x = mb.mesh.geometry.x
    x[:, :2] = x[:, :2] @ Rz[:2, :2].T
    s = OpticalModeSolver(mb, _tilted_lib(Rz @ R0), SolverSettings())
    rotd = s.solve_wavelength(1.0, 4)
    for a, b in zip(ref, rotd):
        assert abs(a.beta - b.beta) / abs(a.beta) < 1e-10


def test_crystal_rotation_changes_modes():
    """Sanity: rotating only the crystal (not the mesh) does change the spectrum."""
    R0 = rot.euler("ZXZ", [20.0, 35.0, -50.0])
    a = make_solver(GEOM, _tilted_lib(R0)).solve_wavelength(1.0, 1)[0]
    b = make_solver(GEOM, _tilted_lib(rot.axis_angle("z", 37.0) @ R0)).solve_wavelength(1.0, 1)[0]
    assert abs(a.neff - b.neff) > 1e-5


def test_fixed_beta_driver_matches_fixed_wavelength():
    lib = _tilted_lib(rot.euler("ZXZ", [20.0, 35.0, -50.0]))
    s = make_solver(GEOM, lib)
    wl = 1.0
    modes = s.solve_wavelength(wl, 3)
    for md in modes:
        back = s.solve_beta(md.beta.real, wl, num_modes=3)
        k0s = np.array([m.k0 for m in back])
        assert np.min(np.abs(k0s - 2 * np.pi / wl)) / (2 * np.pi / wl) < 1e-9


def test_stretch_transform_reproduces_physical_guide():
    """Shrink the mesh by s in x and put x = s*xi back through eps~ = det(J) J^-1 eps J^-T."""
    lib = _tilted_lib(rot.euler("ZXZ", [10.0, 50.0, 30.0]))
    ref = make_solver(GEOM, lib).solve_wavelength(1.0, 3)
    sx = 1.7
    mb = build_mesh(Geometry.from_dict(GEOM))
    mb.mesh.geometry.x[:, 0] /= sx
    s = OpticalModeSolver(mb, lib, SolverSettings(), transform=DiagonalStretch(sx, 1.0))
    out = s.solve_wavelength(1.0, 3)
    for a, b in zip(ref, out):
        assert abs(a.beta - b.beta) / abs(a.beta) < 1e-10


def test_lossy_filling_complex_beta():
    """PEC box filled with absorbing isotropic medium: beta = sqrt(eps k0^2 - (pi/a)^2), complex."""
    n = 1.6 + 0.01j
    lib = MaterialLibrary([Material("lossy", OpticalModel("isotropic", {"n": Constant(n.real, n.imag)}))])
    a, b, wl = 2.0, 0.8, 1.0
    s = make_solver({"domain": {"shape": "rectangle", "width": a, "height": b, "material": "lossy"},
                     "mesh": {"size": 0.08}}, lib)
    md = s.solve_wavelength(wl, 1)[0]
    k0 = 2 * np.pi / wl
    exact = np.sqrt(n**2 * k0**2 - (np.pi / a) ** 2)
    assert abs(md.beta - exact) / abs(exact) < 1e-6
    p = s.mode_properties(md, group_index=False)
    assert np.isclose(p["loss_dB_per_cm"], 20 * np.log10(np.e) * exact.imag * 1e4, rtol=1e-5)


def test_group_index_matches_finite_difference_with_dispersion():
    """Si wire in SiO2 (dispersive library data): Hellmann-Feynman n_g vs n_eff - lambda dn_eff/dlambda."""
    geom = {"domain": {"shape": "rectangle", "width": 3.0, "height": 2.0, "material": "SiO2"},
            "regions": [{"name": "core", "shape": "rectangle", "width": 0.5, "height": 0.22,
                         "material": "Si", "mesh_size": 0.02}],
            "mesh": {"size": 0.15}}
    s = make_solver(geom, builtin_library())
    wl, d = 1.55, 1e-3
    md = s.solve_wavelength(wl, 1)[0]
    ng = s.group_index(md)
    np_ = s.solve_wavelength(wl + d, 1)[0].neff.real
    nm = s.solve_wavelength(wl - d, 1)[0].neff.real
    ng_fd = md.neff.real - wl * (np_ - nm) / (2 * d)
    assert abs(ng - ng_fd) < 2e-4
    assert 4.0 < ng < 4.5  # published Si-wire group index ~4.2-4.3


def test_power_normalisation_and_fractions():
    s = make_solver(GEOM, _tilted_lib(np.eye(3)))
    md = s.solve_wavelength(1.0, 1)[0]
    p = s.mode_properties(md, group_index=False)
    assert np.isclose(sum(p["power_fraction"].values()), 1.0)
    assert p["power_fraction"]["core"] > 0.5
    assert 0 <= p["te_fraction"] <= 1
