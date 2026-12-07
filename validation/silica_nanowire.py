"""Air-clad pure-silica nanowire: FEM sweep vs the exact HE11 solution of the step-index fibre.

Silica index from Malitson's Sellmeier formula (built-in SiO2), cladding n = 1 (Vacuum), so the
index contrast is ~0.44 and the vector (not weakly guiding) eigenvalue equation is required
(Snyder & Love, Optical Waveguide Theory, eq. 12-7 / Table 12-3):

    (J'/(uJ) + K'/(wK)) (n1^2 J'/(uJ) + n2^2 K'/(wK)) = (beta/k0)^2 (1/u^2 + 1/w^2)^2,  nu = 1

Run:  python validation/silica_nanowire.py [radius_um]   -> markdown table + PNG
"""

import os
import sys
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.special import jv, jvp, kv, kvp

from capivarax.dispersion import C0, dispersion_table, wavelength_grid
from capivarax.geometry import Geometry, build_mesh
from capivarax.materials import builtin_library
from capivarax.solver import OpticalModeSolver, SolverSettings

warnings.simplefilter("ignore")
LIB = builtin_library()
SIO2 = LIB["SiO2"]


def he11_neff(wl_um: float, a_um: float, n2: float = 1.0) -> float:
    n1 = SIO2.eps_crystal(wl_um)[0, 0].real ** 0.5
    k0 = 2 * np.pi / wl_um

    def f(n):
        u = a_um * k0 * np.sqrt(n1**2 - n**2)
        w = a_um * k0 * np.sqrt(n**2 - n2**2)
        Jt = jvp(1, u) / (u * jv(1, u))
        Kt = kvp(1, w) / (w * kv(1, w))
        return (Jt + Kt) * (n1**2 * Jt + n2**2 * Kt) - n**2 * (1 / u**2 + 1 / w**2) ** 2

    grid = np.linspace(n2 + 1e-9, n1 - 1e-9, 4001)
    vals = np.array([f(x) for x in grid])
    roots = []
    for i in range(len(grid) - 1):
        if np.sign(vals[i]) != np.sign(vals[i + 1]):
            r = brentq(f, grid[i], grid[i + 1], xtol=1e-15, rtol=1e-15)
            if abs(f(r)) < 1e-6:
                roots.append(r)
    return max(roots)


def exact_table(wls_um, a_um):
    """n_eff, n_g, beta2, beta3 from the exact HE11 root by fine central differences in omega."""
    out = {"neff": [], "ng": [], "beta2": [], "beta3": []}
    for wl in wls_um:
        om = 2 * np.pi * C0 / (wl * 1e-6)
        h = 2e-3 * om
        b = [he11_neff(2 * np.pi * C0 / (om + k * h) * 1e6, a_um) * (om + k * h) / C0 for k in (-2, -1, 0, 1, 2)]
        out["neff"].append(b[2] / (om / C0))
        out["ng"].append(C0 * (b[3] - b[1]) / (2 * h))
        out["beta2"].append((b[3] - 2 * b[2] + b[1]) / h**2 * 1e27)
        out["beta3"].append((b[4] - 2 * b[3] + 2 * b[1] - b[0]) / (2 * h**3) * 1e39)
    return {k: np.array(v) for k, v in out.items()}


def fem_track(wls_um, a_um, R_um=4.0, core_h=0.04, clad_h=0.3, degree=3):
    geom = Geometry.from_dict({
        "domain": {"shape": "circle", "radius": R_um, "material": "Vacuum"},
        "regions": [{"name": "core", "shape": "circle", "radius": a_um, "material": "SiO2", "mesh_size": core_h}],
        "mesh": {"size": clad_h, "order": 2}})
    s = OpticalModeSolver(build_mesh(geom), LIB, SolverSettings(degree=degree))
    track = s.track(wls_um, start_mode=0, num_modes=2)
    tab = dispersion_table(wls_um, [m.beta for m in track], [m.data["group_index"] for m in track])
    return tab, track, s


def main(a_um=0.5):
    wls = wavelength_grid({"start": 1.2, "stop": 1.8, "step": 0.025})
    tab, track, s = fem_track(wls, a_um)
    ex = exact_table(tab["wavelength_um"], a_um)
    print(f"\n### Air-clad silica nanowire, radius {a_um} um (FEM vs exact HE11)\n")
    print("| lambda (um) | n_eff FEM | n_eff exact | n_g FEM | n_g exact | beta2 FEM | beta2 exact | beta3 FEM | beta3 exact |")
    print("|---|---|---|---|---|---|---|---|---|")
    for i, wl in enumerate(tab["wavelength_um"]):
        print(f"| {wl:.3f} | {tab['neff'][i]:.7f} | {ex['neff'][i]:.7f} | {tab['group_index'][i]:.6f} | {ex['ng'][i]:.6f} "
              f"| {tab['beta2_ps2_per_km'][i]:.2f} | {ex['beta2'][i]:.2f} | {tab['beta3_ps3_per_km'][i]:.4f} | {ex['beta3'][i]:.4f} |")
    mid = slice(2, -2)
    print("\nmax |dn_eff| =", np.max(np.abs(tab["neff"] - ex["neff"])),
          " max |dn_g| =", np.max(np.abs(tab["group_index"] - ex["ng"])),
          " max rel beta2 (interior) =", np.max(np.abs(tab["beta2_ps2_per_km"][mid] / ex["beta2"][mid] - 1)),
          " max rel beta3 (interior) =", np.max(np.abs(tab["beta3_ps3_per_km"][mid] / ex["beta3"][mid] - 1)))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
        w = tab["wavelength_um"]
        ax[0].plot(w, ex["neff"], "k-", label="exact HE11")
        ax[0].plot(w, tab["neff"], "o", ms=4, label="capivarax")
        ax[0].set_ylabel("n_eff")
        ax[1].plot(w, ex["ng"], "k-")
        ax[1].plot(w, tab["group_index"], "o", ms=4)
        ax[1].set_ylabel("n_g")
        ax[2].plot(w, ex["beta2"], "k-")
        ax[2].plot(w, tab["beta2_ps2_per_km"], "o", ms=4)
        ax[2].set_ylabel("beta2 (ps^2/km)")
        for x in ax:
            x.set_xlabel("wavelength (um)")
        ax[0].legend()
        fig.suptitle(f"Air-clad silica nanowire, radius {a_um} um")
        fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"silica_nanowire_a{a_um}.png"), dpi=110)
    except ImportError:
        pass


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.5)
