"""Cylindrical (axisymmetric) coordinates: infinite-cylinder benchmarks (optics and mechanics),
tensor checks, boundary conditions and input handling.  Full study: validation/cylindrical_resonators.py."""

import numpy as np
import pytest

from capivarax.axisym_analytic import (cylinder_order_complex, cylinder_orders, rod_antiplane_frequencies,
                                       rod_antiplane_leaky, rod_plane_strain_frequencies)
from capivarax.boundary import mirror_facets, normalise
from capivarax.elastic_analytic import IsotropicElastic
from capivarax.geometry import Geometry
from capivarax.runner import run

WL = 1.55
K0 = 2 * np.pi / WL
SILICA = IsotropicElastic(78e9, 31e9, 2203.0)  # SiO2_2013_Laude


def optical(r0, a, r1, H, pol, n=2.0, degree=2, h=0.08, pml=None, n_target=1.85, **coords):
    geo = {"coordinates": {"system": "cylindrical", "reference_radius": a, **coords},
           "domain": {"shape": "rectangle", "center": [(r0 + r1) / 2, H / 2], "width": r1 - r0, "height": H,
                      "material": "V"},
           "regions": [{"name": "core", "shape": "rectangle", "center": [(r0 + a) / 2, H / 2], "width": a - r0,
                        "height": H, "material": "G"}],
           "mesh": {"size": h}}
    if pml:
        geo["pml"] = {"thickness": pml, "sides": ["right"]}
    return {"materials": {"define": {"G": {"optical": {"type": "isotropic", "n": n}},
                                     "V": {"optical": {"type": "isotropic", "n": 1.0}}}},
            "geometry": geo, "wavelength": WL,
            "solver": {"num_modes": 3, "n_target": n_target, "element": {"degree": degree},
                       "boundary": {"default": "pec"} if pol == "TM" else {"default": "pec", "top": "pmc", "bottom": "pmc"}},
            "output": {"group_index": True}}


@pytest.mark.parametrize("pol", ["TM", "TE"])
def test_closed_cylinder_order(pol):
    res = run(optical(1.0, 3.0, 5.0, 0.2, pol), write=False)
    ex = cylinder_orders(K0, [3.0], [2.0, 1.0], pol, 1.0, 5.0, 5, 2.0 * K0 * 3.0 * 1.05)
    modes = res["solves"][0]["modes"]
    assert len(modes) == 3
    for md in modes:
        m = md["azimuthal_order"][0]
        assert np.min(np.abs(ex - m)) < 2e-4
        assert md["reference_radius_um"] == 3.0
        assert abs(md["neff"][0] - m / (K0 * 3.0)) < 1e-12
        assert md["te_fraction"] == pytest.approx(0.0 if pol == "TM" else 1.0, abs=1e-4)
    assert res["coordinates"]["system"] == "cylindrical"
    assert modes[0]["fsr_GHz"] > 0


def test_fixed_order_resonance():
    """Integer m (fixed beta): resonant wavelength of the closed cylinder."""
    from capivarax.axisym_analytic import cylinder_resonance_k0

    cfg = optical(1.0, 3.0, 5.0, 0.2, "TM")
    cfg["solver"].update(driver="fixed_beta", azimuthal_order=20, material_wavelength=WL)
    res = run(cfg, write=False)
    s = res["solves"][0]
    assert s["azimuthal_order"] == pytest.approx(20.0)
    k = s["modes"][0]["k0_per_um"]
    exk = cylinder_resonance_k0(20, [3.0], [2.0, 1.0], "TM", 1.0, 5.0, k * 0.99, k * 1.01, 200)
    assert np.min(np.abs(exk - k)) / k < 1e-5


def test_open_cylinder_pml_complex_order():
    pytest.importorskip("mpmath")  # Bessel functions of complex order for the exact solution
    cfg = optical(0.5, 2.0, 5.0, 0.1, "TM", n=1.8, h=0.06, pml=1.0, n_target=1.6)
    cfg["solver"]["num_modes"] = 6
    res = run(cfg, write=False)
    wgm = [md for md in res["solves"][0]["modes"] if md["pml_energy_fraction"] < 0.02]
    assert wgm
    m = complex(*wgm[0]["azimuthal_order"])
    ex = cylinder_order_complex(m, K0, [2.0], [1.8, 1.0], "TM", 0.5)
    assert abs(m.real - ex.real) < 1e-4
    assert abs(m.imag - ex.imag) / ex.imag < 1e-3
    assert 0 < wgm[0]["quality_factor"] < np.inf


def test_anisotropic_lab_frame_checks():
    base = optical(1.0, 3.0, 5.0, 0.2, "TM", n_target=2.1)
    base["materials"]["library"] = ["builtin"]
    base["geometry"]["regions"][0]["material"] = "LiNbO3"
    base["geometry"]["regions"][0]["orientation"] = "z-cut-x-prop"   # optic axis along y: axisymmetric
    run(base, write=False)
    base["geometry"]["regions"][0]["orientation"] = "x-cut-y-prop"   # optic axis in the plane: not axisymmetric
    with pytest.raises(ValueError, match="not\\s+invariant|axisymmetric"):
        run(base, write=False)
    base["geometry"]["coordinates"]["tensor_frame"] = "local"        # co-rotating crystal: accepted
    run(base, write=False)


def rod(orders, kind, degree=2, material="SiO2_2013_Laude", orientation=None, h=0.04):
    dom = {"shape": "rectangle", "center": [0.25, 0.025], "width": 0.5, "height": 0.05, "material": material}
    if orientation:
        dom["orientation"] = orientation
    return {"physics": "acoustic", "materials": {"library": ["builtin", "numbat"]},
            "geometry": {"coordinates": "cylindrical", "domain": dom, "mesh": {"size": h}},
            "azimuthal_order": orders,
            "solver": {"num_modes": 4, "element": {"degree": degree},
                       "boundary": {"default": "free", "top": kind, "bottom": kind}}}


def test_rod_plane_strain():
    res = run(rod([0, 2], "symmetric"), write=False)
    for s in res["solves"]:
        n = int(s["azimuthal_order"])
        ex = rod_plane_strain_frequencies(n, 0.5e-6, SILICA, 20e9) / 1e9
        fs = [md["frequency_GHz"] for md in s["modes"] if md["frequency_GHz"] > 1e-3]
        assert fs
        for f in fs[:2]:
            assert np.min(np.abs(ex - f)) / f < 2e-4
        assert all(md["displacement_fraction"]["z"] < 1e-8 for md in s["modes"])
        assert s["modes"][0]["azimuthal_order"] == n


def test_rod_antiplane_and_axis_conditions():
    res = run(rod([1, 3], "antisymmetric"), write=False)
    for s in res["solves"]:
        n = int(s["azimuthal_order"])
        ex = rod_antiplane_frequencies(n, 0.5e-6, SILICA, 4) / 1e9
        f = s["modes"][0]["frequency_GHz"]
        assert f == pytest.approx(ex[0], rel=2e-4)
        assert s["modes"][0]["family"].startswith("antiplane")


def test_leaky_rod_pml():
    cfg = rod([1], "antisymmetric", h=0.04)
    cfg["geometry"]["domain"] = {"shape": "rectangle", "center": [1.5, 0.025], "width": 3.0, "height": 0.05,
                                 "material": "Si3N4_2014_Wolff"}
    cfg["geometry"]["regions"] = [{"name": "rod", "shape": "rectangle", "center": [0.25, 0.025], "width": 0.5,
                                   "height": 0.05, "material": "SiO2_2013_Laude"}]
    cfg["geometry"]["coordinates"] = {"system": "cylindrical", "reference_radius": 0.5}
    cfg["geometry"]["pml"] = {"thickness": 1.0, "sides": ["right"]}
    cfg["solver"].update(frequency_target_GHz=4.5, num_modes=3)
    res = run(cfg, write=False)
    md = min(res["solves"][0]["modes"], key=lambda d: d["pml_energy_fraction"])
    w = 2 * np.pi * 1e9 * complex(md["frequency_GHz"], md["frequency_imag_GHz"])
    ex = rod_antiplane_leaky(1, 0.5e-6, SILICA, _wolff(), w)
    assert abs(w - ex) / abs(ex) < 1e-4


def _wolff():
    from capivarax.materials import load_library

    m = load_library(["builtin", "numbat"])["Si3N4_2014_Wolff"]
    return IsotropicElastic.from_voigt(np.asarray(m.stiffness), m.density)


def test_cubic_refused_in_lab_frame():
    with pytest.raises(ValueError, match="invariant under rotation"):
        run(rod([1], "symmetric", material="CdS_1973_Auld"), write=False)  # c axis along z
    run(rod([1], "symmetric", material="CdS_1973_Auld", orientation={"lab_axes": {"y": "Z", "z": "X"}}), write=False)


def test_coordinates_spec_and_boundaries():
    g = Geometry.from_dict({"coordinates": "cylindrical",
                            "domain": {"shape": "rectangle", "center": [10, 0], "width": 4, "height": 2, "material": "Air"},
                            "regions": [{"name": "ring", "shape": "rectangle", "center": [10, 0], "width": 1.5,
                                         "height": 0.8, "material": "Si3N4"}]})
    assert g.cylindrical and g.coordinates["reference_radius"] == pytest.approx(10.75)
    assert g.coordinates["tensor_frame"] == "lab"
    with pytest.raises(ValueError, match="r = x - axis"):
        Geometry.from_dict({"coordinates": {"system": "cylindrical", "axis": 9.0},
                            "domain": {"shape": "rectangle", "center": [9, 0], "width": 4, "height": 2, "material": "Air"}})
    assert Geometry.from_dict({"domain": {"shape": "circle", "radius": 1, "material": "Air"}}).coordinates is None
    b = normalise({"default": "free", "top": "roller", "bottom": "antisymmetric"})
    assert b["top"] == "symmetric" and b["bottom"] == "antisymmetric"
    ends = np.array([[[0, 1], [1, 1]], [[0, 0], [1, 0]], [[1, 0], [1, 1]]], float)
    mf = mirror_facets(b, ends, np.zeros(3, bool), (0, 0, 1, 1))
    assert mf[1].tolist() == [True, False, False]          # top: u_y = 0
    assert mf[0].tolist() == [False, True, False] and mf[2].tolist() == [False, True, False]  # bottom: u_x = u_z = 0
    with pytest.raises(ValueError):
        normalise({"segments": [{"at": [0, 0], "condition": "symmetric"}]})


def test_symmetry_x_refused():
    cfg = optical(1.0, 3.0, 5.0, 0.2, "TM")
    cfg["geometry"]["symmetry"] = {"x": "pec"}
    with pytest.raises(ValueError, match="only the axial"):
        run(cfg, write=False)


def test_cylindrical_field_components(tmp_path):
    """Saved fields are cylindrical components (r, phi, z) of the mode exp(i(m phi - omega t)): Faraday's
    law in cylindrical coordinates, Z0 H_r = ((i m / r) E_z - dE_phi/dz) / (i k0), holds on the grid,
    and S_phi = 0.5 Re(E_z H_r* - E_r H_z*) carries the power towards +phi."""
    from capivarax.femfield import FEMField

    cfg = optical(1.0, 3.0, 5.0, 0.2, "TM", h=0.06)  # E_z and H_r dominate
    cfg["solver"]["num_modes"] = 1
    cfg["output"] = {"directory": str(tmp_path), "fields": {"grid": [161, 21]}}
    res = run(cfg, write=True)
    md = res["solves"][0]["modes"][0]
    m = md["azimuthal_order"][0]
    f = np.load(tmp_path / md["field_file"])
    assert {"Er", "Ephi", "Ez", "Hr", "Hphi", "Hz", "ur"} & set(f.files) == {"Er", "Ephi", "Ez", "Hr", "Hphi", "Hz"}
    assert "Ex" not in f.files and str(f["frame"]) == "cylindrical"
    assert "mesh_Ephi" in f.files
    r = (f["x"] - float(f["cyl_axis"]))[None, :]
    dEphi_dz = np.gradient(f["Ephi"], f["y"], axis=0)
    Hr = ((1j * m / r) * f["Ez"] - dEphi_dz) / (1j * K0)
    sl = (slice(2, -2), slice(2, -2))
    assert np.linalg.norm(Hr[sl] - f["Hr"][sl]) < 1e-3 * np.linalg.norm(f["Hr"][sl])
    S = 0.5 * np.real(f["Ez"] * np.conj(f["Hr"]) - f["Er"] * np.conj(f["Hz"]))
    assert np.nanmin(S) > -1e-9 * np.nanmax(S) and np.nanmax(S) > 0
    ff = FEMField.load(tmp_path / md["fem_file"])
    assert ff.components == ["Er", "Ephi", "Ez", "Hr", "Hphi", "Hz"]
    assert ff.meta["azimuthal_order"][0] == pytest.approx(m)
    reg = res["solves"][0]["regions"] if "regions" in res["solves"][0] else res["regions"]
    assert "eps_cyl_real" in reg[0]


def test_cylindrical_tensor_and_parity_helpers():
    from capivarax.components import CYLINDRICAL, tensor_components, voigt_components
    from capivarax.rotations import rotate_voigt_stiffness
    from capivarax.symmetry import parity

    T = np.arange(9.0).reshape(3, 3)  # solver frame (x, y, z) = (r, z, phi)
    Tc = tensor_components(T, CYLINDRICAL)
    assert Tc[1, 2] == T[2, 1] and Tc[0, 1] == T[0, 2] and Tc[2, 2] == T[1, 1]
    # Voigt permutation = Bond transform of the index permutation (r, phi, z) <- (x, z, y)
    C = np.random.default_rng(1).normal(size=(6, 6))
    C = C + C.T
    P = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
    assert np.allclose(voigt_components(C, CYLINDRICAL), rotate_voigt_stiffness(C, P))
    par = parity("y", "pec", CYLINDRICAL)
    assert par == {"Er": -1, "Ephi": -1, "Ez": +1, "Hr": +1, "Hphi": +1, "Hz": -1}


def test_orientation_schematic_figures():
    from capivarax.ui.plots import orientation_schematic

    R = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    names = {t.name for t in orientation_schematic(R).data}
    assert "waveguide (core)" in names and "crystal X" in names
    for frame in ("lab", "local"):
        fig = orientation_schematic(R, {"system": "cylindrical", "tensor_frame": frame})
        names = {t.name for t in fig.data}
        assert any(n and n.startswith("φ = 0 half-plane") for n in names)
        assert frame in fig.layout.title.text
