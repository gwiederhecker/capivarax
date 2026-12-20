"""Acoustic loss in the Brillouin gain: optical force vector, left/right (bi-orthogonal) modal
expansion with the complex norm, and the driven acoustic problem as the reference.
Hermitian problem (uniform loss tangent), viscous materials, anisotropy without mirror planes, and
leaky modes with a PML (the validation scripts in validation/brillouin_left_right)."""

import os
import sys

import numpy as np
import pytest

from capivarax import api
from capivarax.builder import Model, circle, ellipse, rect

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation", "brillouin_left_right"))

SILICA = {"crystal_class": "isotropic", "optical": {"type": "isotropic", "n": 1.45},
          "acoustic": {"density": 2203, "stiffness_voigt": {"c11": 78.57e9, "c12": 16.09e9},
                       "photoelastic_voigt": {"p11": 0.121, "p12": 0.27, "p44": -0.0745},
                       "viscosity_voigt": {"eta11": 1.6e-3, "eta12": 1.29e-3}}}


def _rod(num_acoustic=30):
    m = Model("rod")
    m.define_material("Glass", SILICA)
    m.define_material("Air1", {"optical": {"type": "isotropic", "n": 1.0}})
    m.domain(rect(5.0, 5.0), "Air1")
    m.add("rod", circle(0.5), "Glass", mesh_size=0.08)
    m.mesh(size=0.4, order=2)
    m.set(physics="brillouin", wavelength=1.55, solver={"num_modes": 2, "element": {"family": "N1curl", "degree": 2}},
          acoustic_solver={"num_modes": num_acoustic, "element": {"degree": 2}}, brillouin={"mechanical_q": 500})
    return m


@pytest.fixture(scope="module")
def rod():
    return _rod().brillouin()


def _strongest(res):
    g = np.nan_to_num(np.real(res["analysis"]["gain_complex_per_W_per_m"]))
    return int(np.argmax(g))


def test_force_vector_reproduces_overlaps(rod):
    """conj(u_m) . b equals the assembled coupling integral of every mode (volume and boundary terms)."""
    res = rod.run()
    bc = rod.coupling_solver
    b = bc.force_vector(res["pump"].raw, res["stokes"].raw, res["q"])
    checked = 0
    for a in res["acoustic"]:
        bc.coupling(res["pump"].raw, res["stokes"].raw, a.raw)
        ref = sum(bc.last_integrals.values())
        got = np.vdot(a.raw.u.x.array, b)
        scale = max(abs(v) for v in bc.last_integrals.values())
        assert abs(got - ref) < 1e-9 * scale
        checked += abs(ref) > 1e-3 * scale
    assert checked >= 3
    assert bc.force_fraction_in_pml == 0.0


def test_hermitian_left_right_is_energy_normalised(rod):
    """Uniform loss tangent, no PML: left = conj(right), residue ratio 1, G^ real and equal to the
    energy-normalised peak; the driven problem gives the same line."""
    res = rod.run(mechanical_q=500)
    an = res["analysis"]
    assert an["left_vectors"].startswith("conjugate")
    assert an["gram_offdiagonal_max"] < 1e-9
    k = _strongest(res)
    c = res["couplings"][k]
    assert c["mechanical_q"] == 500 and c["mechanical_q_total"] == pytest.approx(500, rel=1e-5)
    assert c["residue_ratio"][0] == pytest.approx(1.0, abs=1e-9) and abs(c["residue_ratio"][1]) < 1e-9
    assert c["gain_peak_biorthogonal_per_W_per_m"] == pytest.approx(c["gain_peak_per_W_per_m"], rel=1e-5)
    assert abs(c["fano_asymmetry"]) < 2e-3  # O(1/Q)
    f0, hw = c["frequency_GHz"], 0.5e-3 * c["linewidth_MHz"]
    f = f0 + hw * np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    Gd = rod.driven(f, res)["gain_per_W_per_m"]
    Gm = rod.modal_spectrum(f, res)
    Gl = rod.spectrum(f, res["couplings"])
    assert np.abs(Gm - Gd).max() < 1e-4 * Gd.max()      # truncated modal sum (30 modes)
    assert np.abs(Gl - Gd).max() < 5e-3 * Gd.max()      # Lorentzian: O(1/Q) in the line shape
    assert Gd[2] == pytest.approx(c["gain_peak_per_W_per_m"], rel=1e-3)
    assert Gd[1] == pytest.approx(0.5 * Gd[2], rel=2e-2)


def test_viscosity_gives_each_mode_its_linewidth(rod):
    """Material viscosity: complex modes (z-mirror left vectors), Q = c/(Omega eta) scale, and the
    modal spectrum (first order in Omega - Omega_v) follows the driven problem away from Omega_v."""
    res = rod.run(mechanical_q=None, viscosity=True, viscosity_frequency_GHz=9.0)
    an = res["analysis"]
    assert an["left_vectors"].startswith("z-mirror")
    k = _strongest(res)
    c = res["couplings"][k]
    # the strongest mode is longitudinal-like: bulk estimate Q = c11 / (Omega eta11)
    q_bulk = 78.57e9 / (2 * np.pi * c["frequency_GHz"] * 1e9 * 1.6e-3)
    assert c["mechanical_q_total"] == pytest.approx(q_bulk, rel=0.08)
    # shear-like modes have a much higher Q (eta44 = (eta11 - eta12)/2 is ten times smaller than eta11)
    qs = np.array([x["mechanical_q_total"] for x in res["couplings"]])
    assert qs.max() > 2.5 * c["mechanical_q_total"]
    assert c["residue_ratio"][0] == pytest.approx(1.0, abs=1e-3)   # uniform material: nearly Hermitian modes
    f0, hw = c["frequency_GHz"], 0.5e-3 * c["linewidth_MHz"]
    f = f0 + hw * np.array([-2.0, 0.0, 2.0])
    Gd = rod.driven(f, res)["gain_per_W_per_m"]
    assert np.abs(rod.modal_spectrum(f, res) - Gd).max() < 2e-3 * Gd.max()
    assert Gd[1] == pytest.approx(c["gain_peak_biorthogonal_per_W_per_m"], rel=2e-3)
    # the viscous Q is not the uniform one: with Q_m = 500 the same mode peaks differently
    assert abs(c["mechanical_q_total"] - 500) > 100


def test_left_vectors_without_mirror_symmetry():
    """Viscous anisotropic core in a tilted orientation (no z-mirror): the left vectors are the modes
    at -q, bi-orthogonal to the right ones, and the modal sum reproduces the driven problem."""
    eta = (np.diag([3.0, 1.0, 2.0, 0.6, 0.9, 0.4]) + 0.3) * 4e-3
    eta[0, 3] = eta[3, 0] = 1.5e-3
    core = {"optical": {"type": "biaxial", "X": 2.4, "Y": 2.0, "Z": 1.7},
            "acoustic": {"density": 4650, "stiffness_voigt": (np.eye(6) * 60e9 + 20e9).tolist(),
                         "photoelastic_voigt": (np.eye(6) * 0.1 + 0.05).tolist(), "viscosity_voigt": eta.tolist()}}
    m = Model("tilted viscous core")
    m.define_material("Core", core)
    m.define_material("Clad", {"optical": {"type": "isotropic", "n": 1.3}})
    m.domain(rect(4.0, 4.0), "Clad")
    m.add("core", ellipse(0.6, 0.35), "Core", mesh_size=0.09,
          orientation={"euler": {"seq": "ZXZ", "angles_deg": [23, 37, 51]}})
    m.mesh(size=0.3, order=2)
    m.set(physics="brillouin", wavelength=1.55, solver={"num_modes": 2, "element": {"family": "N1curl", "degree": 2}},
          acoustic_solver={"num_modes": 16, "element": {"degree": 2}, "frequency_target_GHz": 9.0},
          brillouin={"mechanical_q": None, "viscosity": True})
    b = m.brillouin()
    assert not b.acoustic.solver._z_mirror_symmetric()
    res = b.run()
    an = res["analysis"]
    assert an["left_vectors"].startswith("modes at -q")
    assert not an["unpaired"] and an["gram_offdiagonal_max"] < 1e-6
    k = _strongest(res)
    c = res["couplings"][k]
    assert np.isfinite(c["mechanical_q_total"]) and c["mechanical_q_total"] > 5
    f0, hw = c["frequency_GHz"], 0.5e-3 * c["linewidth_MHz"]
    f = f0 + hw * np.array([-1.0, 0.0, 1.0])
    Gd = b.driven(f, res)["gain_per_W_per_m"]
    assert np.abs(b.modal_spectrum(f, res) - Gd).max() < 0.03 * Gd.max()   # 16 modes of a broad (low-Q) spectrum
    # the z-mirror shortcut would be wrong here: (u_x, u_y, -u_z) is not a left eigenvector
    s = b.acoustic.solver
    md = res["acoustic"][k].raw
    K, M, V = b.coupling_solver._operators(res["q"])
    A = K + s.viscous_coefficient * V
    lam = complex(md.data["eigenvalue_scaled"])
    y = md.data["_left"]
    ym = md.u.x.array.copy()
    ym[2::3] *= -1
    r_left = np.linalg.norm(A.T @ y - lam * (M.T @ y)) / np.linalg.norm(A.T @ y)
    r_mirror = np.linalg.norm(A.T @ ym - lam * (M.T @ ym)) / np.linalg.norm(A.T @ ym)
    assert r_left < 1e-6 < 1e-3 < r_mirror


@pytest.fixture(scope="module")
def ln_small():
    from ln_ridge import model

    m = model("z-cut LN ridge (test)", {"lab_axes": {"y": "Z", "z": "X"}}, h_solid=0.1, h_core=0.07, pml=0.7,
              half_width=1.8, depth=1.0)
    b = m.brillouin()
    return b, b.run(frequency_target_GHz=8.5, num_acoustic=24)


def test_leaky_mode_needs_the_complex_norm(ln_small):
    """Z-cut LiNbO3 ridge on silica with an acoustic PML: the slow mode near 8.5 GHz leaks.  The
    left/right gain follows the driven problem; the energy-normalised Lorentzian does not."""
    b, res = ln_small
    an = res["analysis"]
    assert an["left_vectors"].startswith("z-mirror") and an["force_fraction_in_pml"] < 1e-4
    k = _strongest(res)
    c = res["couplings"][k]
    assert 8.3 < c["frequency_GHz"] < 8.7 and 50 < c["mechanical_q_total"] < 400
    assert res["acoustic"][k].properties["pml_energy_fraction"] > 0.02     # it radiates into the layer
    f0, hw = c["frequency_GHz"], 0.5e-3 * c["linewidth_MHz"]
    f = f0 + hw * np.array([-1.5, -0.5, 0.0, 0.5, 1.5])
    Gd = b.driven(f, res)["gain_per_W_per_m"]
    Gm = b.modal_spectrum(f, res)
    Gl = b.spectrum(f, res["couplings"])
    assert np.abs(Gm - Gd).max() < 0.02 * Gd.max()
    assert np.abs(Gl - Gd).max() > 0.2 * Gd.max()
    assert abs(complex(*c["residue_ratio"]) - 1) > 0.2
    assert Gd.min() > 0


def test_runner_writes_driven_spectrum(tmp_path):
    import json

    from capivarax.runner import run

    m = _rod(30)
    cfg = m.to_dict()
    cfg["brillouin"].update(viscosity=True, viscosity_frequency_GHz=9.0, driven={"points": 5},
                            spectrum={"start_GHz": 8.5, "stop_GHz": 9.5, "points": 201}, maps="none")
    cfg["output"] = {"directory": str(tmp_path), "fields": {"grid": None, "fem": False}}
    res = run(cfg, verbose=False)
    b = res["brillouin"]
    assert b["loss"]["viscosity"] and not b["loss"]["hermitian"] and b["loss"]["viscous_regions"] == ["rod"]
    sd = b["spectrum_driven"]
    assert len(sd["frequency_GHz"]) >= 5 and len(sd["gain_per_W_per_m"]) == len(sd["frequency_GHz"])
    Gd, Gm = np.array(sd["gain_per_W_per_m"]), np.array(sd["gain_modal_per_W_per_m"])
    assert np.abs(Gd - Gm).max() < 5e-3 * Gd.max()
    assert "gain_modal_per_W_per_m" in b["spectrum"] and b["modal_analysis"]["left_vectors"].startswith("z-mirror")
    assert os.path.exists(tmp_path / "brillouin_spectrum_driven.csv")
    saved = json.load(open(tmp_path / "results.json"))
    assert saved["brillouin"]["modes"][0]["mechanical_q_total"] > 0
