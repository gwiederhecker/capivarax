"""Case 1. Silica rod in air (d = 1 um), backward SBS HE11 -> HE11, no radiation loss.

The elastic problem is Hermitian (free rod, uniform loss tangent 1/Q_m = 1e-3): left vectors are the
conjugates, the complex norm is the energy norm, and the three spectra must agree (the Lorentzian
only to O(1/Q_m) in the line shape).  A second run uses the material viscosity instead (eta of
SiO2_2013_Laude), which gives every mode its own linewidth.

    python case1_silica_rod.py        # ~1 min; writes case1_*.png, case1_silica_rod.json
"""

from __future__ import annotations

import os

from capivarax.builder import Model, circle, rect

from common import compare, plot, report, save

HERE = os.path.dirname(os.path.abspath(__file__))

SILICA = {"crystal_class": "isotropic", "optical": {"type": "isotropic", "n": 1.45},
          "acoustic": {"density": 2203, "stiffness_voigt": {"c11": 78.57e9, "c12": 16.09e9},
                       "photoelastic_voigt": {"p11": 0.121, "p12": 0.27, "p44": -0.0745},
                       # viscosity of fused silica as in NumBAT's SiO2_2013_Laude (Pa s)
                       "viscosity_voigt": {"eta11": 1.6e-3, "eta12": 1.29e-3}}}


def model() -> Model:
    m = Model("silica rod d = 1 um, backward SBS HE11 -> HE11")
    m.define_material("SiO2_tutorial", SILICA)
    m.define_material("Air_n1", {"optical": {"type": "isotropic", "n": 1.0}})
    m.domain(rect(8.0, 8.0), "Air_n1")
    m.add("rod", circle(0.5), "SiO2_tutorial", mesh_size=0.05)
    m.mesh(size=0.4, order=2)
    m.set(physics="brillouin", wavelength=1.55,
          solver={"num_modes": 2, "element": {"family": "N1curl", "degree": 2}},
          acoustic_solver={"num_modes": 150, "element": {"degree": 2}},
          brillouin={"scattering": "backward", "mechanical_q": 1000})
    return m


def main() -> None:
    b = model().brillouin()
    out = {}
    # (a) uniform loss tangent, Hermitian modes
    res = b.run(mechanical_q=1000)
    c = compare(b, res, 5.0, 15.0, points=101, label="silica rod, uniform Q_m = 1000 (Hermitian)")
    report(c["summary"])
    f0 = c["summary"]["strongest_mode"]["frequency_GHz"]
    plot(c, os.path.join(HERE, "case1_silica_rod_q1000.png"), "Case 1a: silica rod, uniform Q_m = 1000", zoom=(f0 - 0.04, f0 + 0.04))
    out["uniform_q"] = c["summary"]
    # (b) material viscosity, no uniform loss: complex modes, one linewidth per mode
    res = b.run(mechanical_q=None, viscosity=True, viscosity_frequency_GHz=9.2)
    c = compare(b, res, 5.0, 15.0, points=101, label="silica rod, material viscosity (complex modes)")
    report(c["summary"])
    plot(c, os.path.join(HERE, "case1_silica_rod_viscosity.png"), "Case 1b: silica rod, material viscosity",
         zoom=(f0 - 0.04, f0 + 0.04))
    out["viscosity"] = c["summary"]
    out["viscosity"]["lines"] = [
        {"acoustic_mode": k["acoustic_mode"], "frequency_GHz": k["frequency_GHz"], "linewidth_MHz": k["linewidth_MHz"],
         "quality_factor": k["mechanical_q_total"], "gain_peak_biorthogonal_per_W_per_m": k["gain_peak_biorthogonal_per_W_per_m"]}
        for k in res["couplings"] if (k["gain_peak_biorthogonal_per_W_per_m"] or 0) > 0.05]
    save(out, os.path.join(HERE, "case1_silica_rod.json"))


if __name__ == "__main__":
    main()
