"""Elastic (acoustic) mode solver: exact rod modes, group velocity, rotations, runner."""

import json

import numpy as np
import pytest
from scipy.special import jv

from capivarax.elastic import ElasticModeSolver, ElasticSettings, is_solid
from capivarax.elastic_analytic import IsotropicElastic, rod_char, rod_frequencies
from capivarax.geometry import Geometry, build_mesh
from capivarax.materials import Constant, Material, MaterialLibrary, OpticalModel
from capivarax.materials.material import voigt_from_components
from capivarax.runner import run

A = 0.5
MAT = IsotropicElastic(78e9, 31e9, 2203.0)


def _glass(name="glass", c11=78e9, c12=16e9, c44=31e9, rho=2203.0, crystal_class="isotropic"):
    C = voigt_from_components({"c11": c11, "c12": c12, "c44": c44}, crystal_class=crystal_class)
    return Material(name, OpticalModel("isotropic", {"n": Constant(1.45)}), density=rho, stiffness=C)


def _lib(*mats):
    lib = MaterialLibrary()
    lib.add(Material("vac", OpticalModel("isotropic", {"n": Constant(1.0)})))
    for m in mats:
        lib.add(m)
    return lib


def _rod_solver(h=0.08, degree=2, lib=None, orientation=None, material="glass"):
    rod = {"name": "rod", "shape": "circle", "center": [0, 0], "radius": A, "material": material}
    if orientation is not None:
        rod["orientation"] = orientation
    g = Geometry.from_dict({"domain": {"shape": "rectangle", "width": 1.2, "height": 1.2, "material": "vac"},
                            "regions": [rod], "mesh": {"size": h, "order": 2}})
    return ElasticModeSolver(build_mesh(g), lib or _lib(_glass()), ElasticSettings(degree=degree))


# ------------------------------------------------------------------ analytic
def test_analytic_longitudinal_matches_classical_pochhammer():
    q, a = 6e6, A * 1e-6
    roots = rod_frequencies(q, 0, a, MAT, 2 * np.pi * 15e9, "L")
    assert len(roots) >= 3

    def poch(w):
        p = np.sqrt(w**2 / MAT.c_long**2 - q**2 + 0j)
        s = np.sqrt(w**2 / MAT.c_shear**2 - q**2 + 0j)
        return (2 * p / a * (s * s + q * q) * jv(1, p * a) * jv(1, s * a) - (s * s - q * q) ** 2 * jv(0, p * a) * jv(1, s * a)
                - 4 * q * q * p * s * jv(1, p * a) * jv(0, s * a))

    for w in roots:
        if w > MAT.c_long * q:  # classical form is real only above the longitudinal line
            assert abs(poch(w)) < 1e-9 * abs(poch(1.02 * w))


def test_analytic_long_wave_limits():
    a, q = A * 1e-6, 2e5  # q a = 0.1
    wl = rod_frequencies(q, 0, a, MAT, 2 * MAT.c_bar * q, "L")[0]
    assert wl / q == pytest.approx(MAT.c_bar, rel=2e-3)
    wf = rod_frequencies(q, 1, a, MAT, 3 * MAT.c_bar * a * q * q)[0]
    assert wf == pytest.approx(MAT.c_bar * a / 2 * q * q, rel=1e-2)  # Euler-Bernoulli
    wt = rod_frequencies(q, 0, a, MAT, 2 * MAT.c_shear * q, "T")[0]
    assert wt == pytest.approx(MAT.c_shear * q, rel=1e-12)


def test_analytic_char_is_real_and_continuous_across_bulk_lines():
    q, a = 4e6, A * 1e-6
    for w0 in (MAT.c_shear * q, MAT.c_long * q):
        v = [rod_char(w0 * (1 + d), q, 1, a, MAT) for d in (-1e-6, 1e-6)]
        assert np.isfinite(v).all() and abs(v[0] - v[1]) < 1e-3 * (abs(v[0]) + 1e-30) + 1e-12


# ------------------------------------------------------------------ FEM vs exact
def test_rod_modes_match_pochhammer_chree():
    s = _rod_solver()
    q = 4.0
    modes = s.solve_wavenumber(q, 14)
    fam = {"L": (0, "L"), "T": (0, "T"), "F": (1, "auto"), "n2": (2, "auto"), "n3": (3, "auto")}
    seen = set()
    for md in modes:
        p = s.mode_properties(md)
        assert p["family"] in fam, p
        n, f = fam[p["family"]]
        ex = rod_frequencies(q * 1e6, n, A * 1e-6, MAT, 2 * np.pi * 10e9, f) / 2 / np.pi / 1e9
        k = np.argmin(abs(ex - p["frequency_GHz"]))
        assert p["frequency_GHz"] == pytest.approx(ex[k], rel=1e-4)
        seen.add(p["family"])
    assert {"L", "T", "F", "n2"} <= seen
    # Flexural modes come in degenerate pairs
    fF = sorted(md.data["frequency_GHz"] for md in modes if md.data["family"] == "F")
    assert fF[1] == pytest.approx(fF[0], rel=1e-6)


def test_group_velocity_hellmann_feynman():
    s = _rod_solver()
    q, dq = 5.0, 1e-3
    m0 = s.solve_wavenumber(q, 4)
    mp = s.solve_wavenumber(q + dq, 4)
    mm = s.solve_wavenumber(q - dq, 4)
    for i in (0, 2):  # F(1,1) and the next distinct branch
        vg = s.group_velocity(s.solve_wavenumber(q, 4)[i])
        fd = (mp[i].omega - mm[i].omega) / (2 * dq * 1e6)
        assert vg == pytest.approx(fd, rel=1e-5)
    assert m0[0].omega > 0


def test_rotated_isotropic_and_cubic_crystal_invariance():
    """An isotropic stiffness is invariant under rotation; a cubic crystal rotated about the
    rod axis (z) by any angle gives the same spectrum as the unrotated one (circular rod)."""
    s0 = _rod_solver()
    s1 = _rod_solver(orientation={"euler": {"seq": "ZXZ", "angles_deg": [20, 35, 10]}})
    f0 = [m.frequency_GHz for m in s0.solve_wavenumber(3.0, 6)]
    f1 = [m.frequency_GHz for m in s1.solve_wavenumber(3.0, 6)]
    assert np.allclose(f0, f1, rtol=1e-10)
    lib = _lib(_glass("si", 165.7e9, 63.9e9, 79.6e9, 2329.0, crystal_class="cubic"))
    a = [m.frequency_GHz for m in _rod_solver(lib=lib, material="si").solve_wavenumber(3.0, 6)]
    b = [m.frequency_GHz for m in _rod_solver(lib=lib, material="si",
                                              orientation={"axis_angle": {"axis": "z", "angle_deg": 90}}).solve_wavenumber(3.0, 6)]
    assert np.allclose(a, b, rtol=1e-6)
    c = [m.frequency_GHz for m in _rod_solver(lib=lib, material="si",
                                              orientation={"axis_angle": {"axis": "x", "angle_deg": 45}}).solve_wavenumber(3.0, 6)]
    assert not np.allclose(a, c, rtol=1e-4)  # rotating away from [001] changes the spectrum


def test_void_detection_and_errors():
    assert not is_solid(Material("v", OpticalModel("isotropic", {"n": Constant(1.0)})))
    assert is_solid(_glass())
    g = Geometry.from_dict({"domain": {"shape": "rectangle", "width": 1, "height": 1, "material": "vac"},
                            "mesh": {"size": 0.2}})
    with pytest.raises(ValueError, match="no region"):
        ElasticModeSolver(build_mesh(g), _lib(), ElasticSettings())


def test_clamped_beam_is_stiffer_than_free():
    """A rectangular bar filling the domain: clamping the bottom raises every frequency."""
    geo = {"domain": {"shape": "rectangle", "center": [0, 0], "width": 1.0, "height": 0.5, "material": "glass"},
           "mesh": {"size": 0.1}}
    lib = _lib(_glass())
    free = ElasticModeSolver(build_mesh(Geometry.from_dict(geo)), lib, ElasticSettings(degree=2))
    fixed = ElasticModeSolver(build_mesh(Geometry.from_dict(geo)), lib,
                              ElasticSettings(degree=2, boundary={"default": "free", "bottom": "fixed"}))
    ff = [m.frequency_GHz for m in free.solve_wavenumber(2.0, 4)]
    fc = [m.frequency_GHz for m in fixed.solve_wavenumber(2.0, 4)]
    assert all(c > f for c, f in zip(fc, ff))


def test_runner_acoustic(tmp_path):
    cfg = {
        "physics": "acoustic",
        "materials": {"define": {
            "vac": {"optical": {"type": "isotropic", "n": 1.0}},
            "glass": {"optical": {"type": "isotropic", "n": 1.45}, "crystal_class": "isotropic",
                      "acoustic": {"density": 2203, "stiffness_voigt": {"c11": 78e9, "c12": 16e9, "c44": 31e9}}}}},
        "geometry": {"domain": {"shape": "rectangle", "width": 1.2, "height": 1.2, "material": "vac"},
                     "regions": [{"name": "rod", "shape": "circle", "center": [0, 0], "radius": A, "material": "glass"}],
                     "mesh": {"size": 0.1, "order": 2}},
        "wavenumber": [2.0, 4.0],
        "solver": {"num_modes": 4},
        "output": {"directory": str(tmp_path / "out"), "fields": {"grid": [21, 21]}},
    }
    res = run(cfg)
    assert res["physics"] == "acoustic" and len(res["solves"]) == 2
    md = res["solves"][1]["modes"][0]
    assert md["family"] == "F"
    ex = rod_frequencies(4e6, 1, A * 1e-6, MAT, 2 * np.pi * 5e9)[0] / 2 / np.pi / 1e9
    assert md["frequency_GHz"] == pytest.approx(ex, rel=1e-4)
    d = json.load(open(tmp_path / "out" / "results.json"))
    assert len(d["acoustic_dispersion"]["frequency_GHz"]) == 8
    fz = np.load(tmp_path / "out" / md["field_file"])
    assert np.isnan(fz["ux"][0, 0]) and np.isfinite(fz["ux"][10, 10])
    with pytest.raises(ValueError, match="does not support geometry.twist"):
        cfg2 = dict(cfg, geometry=dict(cfg["geometry"], twist={"period": 1000.0}))
        run(cfg2, write=False)


def test_ui_acoustic_helpers(tmp_path):
    from capivarax.ui import model as M
    from capivarax.ui import plots as P

    opt = {"name": "rod", "wavelength": 1.55, "materials": {"library": ["builtin", "numbat"]},
           "geometry": {"domain": {"shape": "rectangle", "width": 1.2, "height": 1.2, "material": "Vacuum"},
                        "regions": [{"name": "rod", "shape": "circle", "center": [0, 0], "radius": A,
                                     "material": "SiO2_2013_Laude"}],
                        "pml": {"thickness": 0.1}, "mesh": {"size": 0.12, "order": 2}},
           "solver": {"element": {"family": "N1curl", "degree": 2}, "boundary": "pec"}}
    cfg = M.acoustic_input(opt, [3.0], num_modes=4, grid=(21, 21))
    assert cfg["physics"] == "acoustic" and "wavelength" not in cfg and "pml" not in cfg["geometry"]
    assert M.validate_input(cfg) == []
    assert M.backward_sbs_wavenumber(1.0, 2 * np.pi) == pytest.approx(2.0)
    cfg["output"]["directory"] = str(tmp_path / "out")
    run(cfg)
    path = str(tmp_path / "out" / "results.json")
    assert M.AcousticResults.is_acoustic(path)
    r = M.AcousticResults(path)
    rows = r.rows()
    assert len(rows) == 4 and rows[0]["family"] == "F"
    f = r.fields(rows[0])
    for qty in ("|u|", "|u_t|", "Re u_z"):
        assert np.isfinite(M.displacement_quantity(f, qty)).any()
    fig = P.acoustic_dispersion_figure(rows, selected=0)
    assert len(fig.data) >= 2
    P.image_figure(f, M.displacement_quantity(f, "|u|"), arrows=True, arrow_keys=("ux", "uy"))
