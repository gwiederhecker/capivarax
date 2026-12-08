"""Twisted (helicoidal) guides: input handling and exact benchmarks.

Exact benchmark: a guide with continuous rotational symmetry is unchanged by a twist, so in the
twisted frame every mode of total angular momentum ``j`` has ``beta = beta_0 + j alpha`` exactly
(HE11: j = +-1, TE01/TM01: j = 0, HE21: j = +-2).  This exercises all the off-diagonal blocks of
the helicoidal metric (eps~_tz, nu~_tz, the xi-dependent eps~_zz) and the lab-frame field map.
"""

import math

import numpy as np
import pytest

from capivarax.geometry import Geometry, lattice_sites
from capivarax.materials import MaterialLibrary
from capivarax.runner import build_problem, run
from capivarax.symmetry import apply_symmetry
from capivarax.transforms import Helicoidal, Identity, make_twist, twist_rate

from conftest import const_material, make_solver


def test_twist_rate_parsing():
    assert twist_rate(None) == 0.0
    assert twist_rate({"rate": 0.01}) == 0.01
    assert math.isclose(twist_rate({"rate_per_mm": 6.0}), 6e-3)
    assert math.isclose(twist_rate({"period": 100.0}), 2 * math.pi / 100)
    assert math.isclose(twist_rate({"period_mm": -2.0}), -2 * math.pi / 2000)
    with pytest.raises(ValueError):
        twist_rate({"rate": 1.0, "period": 3.0})
    assert isinstance(make_twist({"period_mm": 0}), Identity)
    h = make_twist({"period_mm": 1.0, "center": [1, 2]})
    assert isinstance(h, Helicoidal) and h.center == (1.0, 2.0)
    assert math.isclose(h.describe()["period_um"], 1000.0)


def test_hole_lattice_sites():
    hexa = lattice_sites({"pitch": 2.0, "rings": 3})
    assert len(hexa) == 6 + 12 + 18
    r = np.hypot(*hexa.T)
    assert np.isclose(r.min(), 2.0) and np.isclose(r.max(), 6.0)
    assert len(lattice_sites({"pitch": 1.0, "rings": 2, "missing": 0})) == 1 + 6 + 12
    assert len(lattice_sites({"pitch": 1.0, "rings": 2, "missing": 2})) == 12
    sq = lattice_sites({"pitch": 1.0, "rings": 2, "lattice": "square", "center": [5, 0]})
    assert len(sq) == 8 + 16 and np.isclose(sq[:, 0].mean(), 5.0)
    # all sites distinct
    assert len({(round(x, 9), round(y, 9)) for x, y in hexa}) == len(hexa)


def test_twist_refuses_symmetry():
    cfg = {"geometry": {"domain": {"shape": "rectangle", "width": 4, "height": 4, "material": "a"},
                        "symmetry": {"x": "pec"}, "twist": {"period_mm": 1}}, "wavelength": 1.55}
    with pytest.raises(ValueError, match="chiral"):
        apply_symmetry(cfg)


def test_twist_refuses_anisotropic():
    lib = MaterialLibrary([const_material("iso", n=1.45), const_material("bi", principal=(2.1, 2.2, 2.0))])
    s = make_solver({"domain": {"shape": "circle", "radius": 1.5, "material": "iso"},
                     "regions": [{"name": "core", "shape": "circle", "radius": 0.4, "material": "bi"}],
                     "mesh": {"size": 0.4}}, lib, transform=Helicoidal(0.01))
    with pytest.raises(ValueError, match="isotropic"):
        s.solve_wavelength(1.55, 2)


def _fibre(alpha=0.0, center=(0.0, 0.0), size=0.25, core_size=0.07):
    cfg = {
        "materials": {"library": [], "define": {
            "core": {"optical": {"type": "isotropic", "n": {"model": "constant", "n": 2.0}}},
            "clad": {"optical": {"type": "isotropic", "n": {"model": "constant", "n": 1.45}}}}},
        "geometry": {"domain": {"shape": "circle", "center": list(center), "radius": 2.0, "material": "clad"},
                     "regions": [{"name": "core", "shape": "circle", "center": list(center), "radius": 0.5,
                                  "material": "core", "mesh_size": core_size}],
                     "mesh": {"size": size, "order": 2}},
        "wavelength": 1.55,
        "solver": {"num_modes": 4},
        "output": {"group_index": False},
    }
    if alpha:
        cfg["geometry"]["twist"] = {"rate": alpha, "center": list(center)}
    return cfg


@pytest.mark.slow
def test_twisted_circular_fibre_exact_shift():
    """beta(alpha) = beta_0 + j alpha for HE11 (j = +-1) and TE01/TM01 (j = 0); also off the origin."""
    alpha = 0.08  # rad/um: period 78.5 um, beta shift ~1 % of beta
    ref = run(_fibre(), write=False)["solves"][0]["modes"]
    b0 = {"HE11": np.mean([m["beta_per_um"][0] for m in ref[:2]]),
          "TM01": ref[2]["beta_per_um"][0], "TE01": ref[3]["beta_per_um"][0]}
    for center in ((0.0, 0.0), (0.7, -0.3)):
        cfg = _fibre(alpha, center)
        cfg["solver"]["num_modes"] = 6  # HE21 (j = +2) moves above TE01 / TM01
        tw = run(cfg, write=False)["solves"][0]["modes"]
        by_j = {}
        for m in tw:
            by_j.setdefault(round(m["angular_momentum_jz"]), []).append(m)
        p = max(by_j[1], key=lambda m: m["beta_per_um"][0])  # HE11 (box modes may also carry j = +-1)
        mi = max(by_j[-1], key=lambda m: m["beta_per_um"][0])
        assert abs(p["beta_per_um"][0] - (b0["HE11"] + alpha)) < 1e-3 * alpha
        assert abs(mi["beta_per_um"][0] - (b0["HE11"] - alpha)) < 1e-3 * alpha
        assert abs(p["beta_lab_estimate_per_um"] - b0["HE11"]) < 1e-3 * alpha
        assert p["circular_polarisation"] > 0.95 and mi["circular_polarisation"] < -0.95
        zero = sorted(m["beta_per_um"][0] for m in by_j[0])[-2:]
        assert np.allclose(zero, sorted([b0["TM01"], b0["TE01"]]), atol=1e-4 * alpha)


@pytest.mark.slow
def test_tiny_twist_recovers_straight_guide():
    ref = run(_fibre(), write=False)["solves"][0]["modes"]
    tw = run(_fibre(1e-9), write=False)["solves"][0]["modes"]
    a = sorted(m["beta_per_um"][0] for m in ref)
    b = sorted(m["beta_per_um"][0] for m in tw)
    assert np.allclose(a, b, rtol=0, atol=1e-8)


@pytest.mark.slow
def test_untwisted_jz_and_twist_metadata():
    res = run(_fibre(0.05), write=False)
    assert res["transform"]["type"] == "helicoidal"
    assert math.isclose(res["transform"]["rate_rad_per_um"], 0.05)
    s = build_problem(_fibre(0.05))
    assert s.transform.twist_rate == 0.05


def _leaky_fibre(alpha=0.0):
    """Core n=2 (r=0.5) in a 0.9 um gap of n=1.45, then n=1.9 out to a circular PML: HE11 leaks."""
    cfg = {"materials": {"library": [], "define": {
               "core": {"optical": {"type": "isotropic", "n": 2.0}},
               "gap": {"optical": {"type": "isotropic", "n": 1.45}},
               "out": {"optical": {"type": "isotropic", "n": 1.9}}}},
           "geometry": {"domain": {"shape": "circle", "radius": 3.2, "material": "out"},
                        "regions": [{"name": "gap", "shape": "circle", "radius": 1.4, "material": "gap"},
                                    {"name": "core", "shape": "circle", "radius": 0.5, "material": "core",
                                     "mesh_size": 0.07}],
                        "pml": {"shape": "circular", "thickness": 1.0}, "mesh": {"size": 0.2, "order": 2}},
           "wavelength": 1.55, "solver": {"num_modes": 2, "n_target": 1.78}, "output": {"group_index": False}}
    if alpha:
        cfg["geometry"]["twist"] = {"rate": alpha}
    return cfg


@pytest.mark.slow
def test_twist_with_circular_pml_leaky_mode():
    """Twist composed with a circular PML (PML = inner map): the complex beta of a leaky HE11 shifts by
    exactly j alpha and its leakage Im(beta) is unchanged, since the guide and the PML are rotationally
    symmetric."""
    alpha = 0.05
    ref = run(_leaky_fibre(), write=False)
    b0 = np.mean([complex(*m["beta_per_um"]) for m in ref["solves"][0]["modes"]])
    assert b0.imag > 1e-5  # leaky
    res = run(_leaky_fibre(alpha), write=False)
    assert [p["type"] for p in res["transform"]["parts"]] == ["helicoidal", "cylindrical_pml"]
    assert "pml" in res["solver"]
    for m in res["solves"][0]["modes"]:
        j = round(m["angular_momentum_jz"])
        assert abs(j) == 1
        b = complex(*m["beta_per_um"])
        assert abs(b.real - (b0.real + j * alpha)) < 1e-3 * alpha
        assert abs(b.imag - b0.imag) < 1e-3 * b0.imag
