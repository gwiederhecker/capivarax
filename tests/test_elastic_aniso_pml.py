"""Anisotropic elastic modes against exact references, and the acoustic PML (leaky modes)."""

from __future__ import annotations

import numpy as np
import pytest

from capivarax.elastic import ElasticModeSolver, ElasticSettings
from capivarax.elastic_analytic import IsotropicElastic, rod_frequencies
from capivarax.elastic_layers import Layer, find_mode, layered_matrix, transversely_isotropic
from capivarax.geometry import Geometry, build_mesh
from capivarax.materials import load_library
from capivarax.materials.material import voigt_from_components
from capivarax.runner import run
from capivarax.ui import model as M

LIB = load_library(["builtin", "numbat"])
TWO_PI = 2 * np.pi


def _layer(name, r):
    m = LIB[name]
    return Layer(np.asarray(m.stiffness), m.density, r)


# ------------------------------------------------------------------ exact layered reference
def test_layers_reproduce_pochhammer_chree():
    C = voigt_from_components({"c11": 78e9, "c12": 16e9, "c44": 31e9}, "isotropic")
    m = IsotropicElastic.from_voigt(C, 2203.0)
    a, q = 0.5e-6, 6e6
    for n in (1, 2):
        for w in rod_frequencies(q, n, a, m, TWO_PI * 10e9)[:3]:
            w2 = find_mode(w * (1 + 1e-4), q, n, [Layer(C, 2203.0, a)])
            assert abs(w2 - w) < 1e-10 * w
    # a material interface inside a homogeneous rod changes nothing
    w = rod_frequencies(q, 1, a, m, TWO_PI * 10e9)[0]
    M2 = layered_matrix(w, q, 1, [Layer(C, 2203.0, 0.3e-6), Layer(C, 2203.0, a)])
    M2 = M2 / np.abs(M2).max(axis=0)
    sv = np.linalg.svd(M2, compute_uv=False)
    assert sv[-1] / sv[0] < 1e-10


def test_layers_need_transverse_isotropy():
    assert transversely_isotropic(LIB["CdS_1973_Auld"].stiffness)
    assert transversely_isotropic(LIB["Si3N4_2014_Wolff"].stiffness)
    # labelled isotropic in NumBAT but c44 != (c11 - c12)/2: cubic, not transversely isotropic
    assert not transversely_isotropic(LIB["Si3N4_2021_Steel"].stiffness)
    with pytest.raises(ValueError, match="transversely isotropic"):
        layered_matrix(TWO_PI * 3e9, 4e6, 1, [_layer("Si3N4_2021_Steel", 1e-6)])


# ------------------------------------------------------------------ anisotropic FEM
def _rod(material, h=0.08, degree=2, orientation=None, a=0.5):
    r = {"name": "rod", "shape": "circle", "center": [0, 0], "radius": a, "material": material}
    if orientation is not None:
        r["orientation"] = orientation
    g = Geometry.from_dict({"domain": {"shape": "rectangle", "width": 2.4 * a, "height": 2.4 * a, "material": "Vacuum"},
                            "regions": [r], "mesh": {"size": h, "order": 2}})
    return ElasticModeSolver(build_mesh(g), LIB, ElasticSettings(degree=degree))


def test_hexagonal_cds_rod_matches_exact():
    """CdS (hexagonal, c-axis on the rod axis): every mode vs the exact transversely isotropic rod."""
    s = _rod("CdS_1973_Auld", h=0.08, degree=3)
    lay = [_layer("CdS_1973_Auld", 0.5e-6)]
    modes = s.solve_wavenumber(6.0, 10)
    fams = set()
    for md in modes:
        p = s.mode_properties(md)
        n = int(round(p["azimuthal_order"]))
        w = find_mode(md.omega, 6e6, n, lay).real
        assert md.omega == pytest.approx(w, rel=3e-6)
        fams.add(p["family"])
    assert {"T", "L", "F"} <= fams
    t0 = next(m for m in modes if s.mode_properties(m)["family"] == "T")
    c44 = LIB["CdS_1973_Auld"].stiffness[3][3]
    assert t0.omega / 6e6 == pytest.approx(np.sqrt(c44 / LIB["CdS_1973_Auld"].density), rel=1e-9)


@pytest.mark.parametrize("d,E_GPa", [([1, 1, 1], 187.65), ([1, 1, 0], 168.93)])
def test_silicon_rod_young_modulus(d, E_GPa):
    """Long-wave extensional velocity of a Si rod along [111] / [110] = sqrt(E/rho), E from the
    compliance formula (independent of the solver's Bond-matrix rotation)."""
    si = LIB["Si_2016_Smith"]
    S = np.linalg.inv(np.asarray(si.stiffness))
    l, m, n = np.asarray(d, float) / np.linalg.norm(d)
    E = 1 / (S[0, 0] - 2 * (S[0, 0] - S[0, 1] - 0.5 * S[3, 3]) * (l * l * m * m + m * m * n * n + n * n * l * l))
    assert E / 1e9 == pytest.approx(E_GPa, abs=0.01)
    dd = np.asarray(d, float) / np.linalg.norm(d)
    ax = np.cross(dd, [0, 0, 1.0])
    ori = {"axis_angle": {"axis": (ax / np.linalg.norm(ax)).tolist(), "angle_deg": float(np.degrees(np.arccos(dd[2])))}}
    s = _rod("Si_2016_Smith", h=0.1, degree=3, orientation=ori)
    v = []
    for q in (0.1, 0.2):
        props = [s.mode_properties(md) for md in s.solve_wavenumber(q, 6)]
        v.append(max(props, key=lambda p: p["axial_fraction"])["phase_velocity_m_per_s"])
    v0 = np.sqrt((0.04 * v[0] ** 2 - 0.01 * v[1] ** 2) / 0.03)
    assert v0 == pytest.approx(np.sqrt(E / si.density), rel=1e-6)


# ------------------------------------------------------------------ acoustic PML
A, T, Q = 2.5, 0.3, 4.0
CAP = {
    "domain": {"shape": "circle", "center": [0, 0], "radius": A + T + 1.5 + 3.0, "material": "Si3N4_2014_Wolff"},
    "regions": [{"name": "ring", "shape": "circle", "center": [0, 0], "radius": A + T, "material": "SiO2_2013_Laude",
                 "mesh_size": 0.1, "edge_mesh_size": 0.1, "edge_distance": 0.8},
                {"name": "core", "shape": "circle", "center": [0, 0], "radius": A, "material": "Si3N4_2014_Wolff"}],
    "pml": {"shape": "circular", "thickness": 3.0},
    "mesh": {"size": 0.4, "order": 2},
}


@pytest.fixture(scope="module")
def capillary():
    s = ElasticModeSolver(build_mesh(Geometry.from_dict(CAP)), LIB, ElasticSettings(degree=2, frequency_target_GHz=4.07))
    modes = s.solve_wavenumber(Q, 12)
    return s, modes, [s.mode_properties(m) for m in modes]


def test_capillary_leaky_modes_match_exact(capillary):
    s, modes, props = capillary
    lay = [_layer("Si3N4_2014_Wolff", A * 1e-6), _layer("SiO2_2013_Laude", (A + T) * 1e-6),
           _layer("Si3N4_2014_Wolff", None)]
    ref = find_mode(TWO_PI * (4.071125658 - 0.0227j) * 1e9, Q * 1e6, 1, lay)
    fl = [(m, p) for m, p in zip(modes, props) if abs(p["azimuthal_order"] - 1) < 0.1]
    m, p = min(fl, key=lambda mp: abs(mp[0].omega_complex - ref))
    assert m.omega == pytest.approx(ref.real, rel=1e-5)
    assert m.omega_imag == pytest.approx(ref.imag, rel=2e-2)
    assert p["frequency_imag_GHz"] < 0 and 50 < p["quality_factor"] < 150
    assert 0 < p["pml_energy_fraction"] < 0.5
    assert p["energy_fraction"]["core"] > 0.5
    d = s.pml_describe()
    assert d["k_transverse_reason"].startswith("grazing") and d["regions_in_layer"] == ["domain"]
    # leakage loss = -Im(Omega)/v_g with the PML (left-vector Hellmann-Feynman) group velocity
    assert p["loss_dB_per_cm"] == pytest.approx(20 / np.log(10) * -m.omega_imag / p["group_velocity_m_per_s"] / 100)


def test_pml_group_velocity_left_vector():
    """Hellmann-Feynman with the left eigenvector (mirror shortcut, and the -q solve for a crystal
    without z-mirror symmetry) agrees with a finite difference of Re Omega(q)."""
    for ori in (None, {"euler": {"seq": "ZXZ", "angles_deg": [20, 35, 10]}}):
        dom = {"shape": "rectangle", "width": 3.0, "height": 3.0, "material": "Si_2016_Smith"}
        if ori:
            dom["orientation"] = ori
        g = Geometry.from_dict({"domain": dom,
                                "regions": [{"name": "rod", "shape": "circle", "center": [0, 0], "radius": 0.5,
                                             "material": "SiO2_2013_Laude"}],
                                "pml": {"shape": "rectangular", "thickness": 0.6}, "mesh": {"size": 0.12, "order": 2}})
        s = ElasticModeSolver(build_mesh(g), LIB, ElasticSettings(degree=2, frequency_target_GHz=3.0))
        assert s._z_mirror_symmetric() is (ori is None)
        q, dq = 6.0, 1e-3
        md = min(s.solve_wavenumber(q, 4), key=lambda m: abs(m.frequency_GHz - 3.0))
        vg = s.group_velocity(md)

        def near(qq):
            return min(s.solve_wavenumber(qq, 4), key=lambda m: abs(m.omega_complex - md.omega_complex)).omega

        fd = (near(q + dq) - near(q - dq)) / (2 * dq * 1e6)
        assert vg == pytest.approx(fd, rel=1e-4)


def test_pml_requires_target_and_solid_layer():
    bad = dict(CAP, domain=dict(CAP["domain"], material="Vacuum"))
    with pytest.raises(ValueError, match="no solid material in the layer"):
        ElasticModeSolver(build_mesh(Geometry.from_dict(bad)), LIB, ElasticSettings(frequency_target_GHz=4.0))
    s = ElasticModeSolver(build_mesh(Geometry.from_dict(dict(CAP, mesh={"size": 0.8, "order": 1}))), LIB,
                          ElasticSettings(degree=1))
    with pytest.raises(ValueError, match="frequency_target_GHz"):
        s.solve_wavenumber(Q, 2)


def test_runner_and_ui_with_acoustic_pml(tmp_path):
    cfg = {"name": "cap", "physics": "acoustic", "materials": {"library": ["builtin", "numbat"]},
           "geometry": dict(CAP, mesh={"size": 0.6, "order": 2}), "wavenumber": Q,
           "solver": {"num_modes": 4, "frequency_target_GHz": 4.07, "element": {"degree": 2}},
           "output": {"directory": str(tmp_path / "out")}}
    res = run(cfg, write=True)
    assert "non-Hermitian" in res["solver"]["eigenproblem"]
    assert res["solver"]["pml"]["k_transverse_used_per_um"] > 0
    m = res["solves"][0]["modes"][0]
    for k in ("frequency_imag_GHz", "quality_factor", "loss_dB_per_cm", "pml_energy_fraction"):
        assert k in m
    assert "loss_dB_per_cm" in res["acoustic_dispersion"]
    rows = M.AcousticResults(str(tmp_path / "out" / "results.json")).rows()
    assert rows and "quality_factor" in rows[0]
    assert "PML" in M.AcousticResults(str(tmp_path / "out" / "results.json")).summary()
    # the acoustic PML survives the UI round trips: forms -> input, and Optical <-> Mechanical
    a = M.acoustic_input(cfg, Q, pml={"shape": "circular", "thickness": 3.0})
    assert a["geometry"]["pml"]["thickness"] == 3.0
    saved = M.physics_settings(cfg)
    assert saved["geometry"]["pml"]["shape"] == "circular"
    opt = M.convert_physics(cfg, "optical")
    assert "pml" not in opt["geometry"]
    back = M.convert_physics(opt, "acoustic", saved)
    assert back["geometry"]["pml"] == cfg["geometry"]["pml"]
