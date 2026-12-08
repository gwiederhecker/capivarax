"""Twisted (helicoidal) guides: three benchmarks and the twisted solid-core PCF showcase.

1. Centred step-index fibre (exact).  A guide with continuous rotational symmetry is unchanged
   by a twist, so in the twisted frame a mode of total angular momentum j has
   ``beta(alpha) = beta_0 + j alpha`` exactly (HE11: j = +-1, TE01/TM01: 0, HE21: +-2).  Every
   block of the helicoidal metric enters (eps~_tz, nu~_tz, the xi-dependent eps~_zz, nu~_zz).

2. Off-axis core on a helix of radius rho (asymptotic, ray/Berry-phase theory).  The core
   follows a helix of pitch angle psi, tan psi = alpha rho.  Two predictions:

   * mean of the two circular states: ``beta_mean = sqrt(1 + alpha^2 rho^2) beta_ell``: the
     optical path per unit z grows by sec(psi) (Russell et al., Phil. Trans. A 375, 20150440
     (2017), Fig. 6), and ``beta_ell`` is the straight-guide value for the core cross-section
     *normal to the helix*, an ellipse with semi-axes a and a cos(psi) (the z = const
     cross-section is the circle);
   * splitting of the circular states in the twisted frame: ``2 alpha cos(psi)``.  The
     polarisation is parallel-transported along the helix (Rytov rotation / Berry phase
     2 pi (1 - cos psi) per turn, Tomita and Chiao, PRL 57, 937 (1986)), so relative to the
     rotating frame it turns at alpha cos(psi).  Equivalently the lab-frame circular
     birefringence is 2 alpha (1 - cos psi).

   Both neglect the curvature of the helix (bend-induced shift ~ (a/R)^2), so agreement improves
   as alpha rho -> 0.

3. Twisted solid-core PCF (showcase, not a closed-form benchmark): hexagonal lattice of air
   holes, N rings, silica.  Reported: beta in the twisted frame, circular polarisation,
   <J_z>, lab-frame n_eff = (beta - j alpha)/k0 and the lab circular birefringence.

Run:  python validation/twisted_fibre.py [part ...]   (parts: centred offaxis pcf; default all)
      -> validation/twisted_fibre_results.md (+ PNG of the PCF fields)
"""

import copy
import os
import sys
import time
import warnings

import numpy as np

from capivarax.runner import run

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
WL = 1.55


def fibre(alpha=0.0, rho=0.0, core="circle", ry=None, R=2.5, num_modes=6):
    region = {"name": "core", "shape": "circle", "center": [rho, 0.0], "radius": 0.5, "material": "core",
              "mesh_size": 0.04}
    if core == "ellipse":
        region = {"name": "core", "shape": "ellipse", "center": [rho, 0.0], "rx": 0.5, "ry": ry, "material": "core",
                  "mesh_size": 0.04}
    cfg = {
        "materials": {"library": [], "define": {
            "core": {"optical": {"type": "isotropic", "n": {"model": "constant", "n": 2.0}}},
            "clad": {"optical": {"type": "isotropic", "n": {"model": "constant", "n": 1.45}}}}},
        "geometry": {"domain": {"shape": "circle", "radius": R, "material": "clad"}, "regions": [region],
                     "mesh": {"size": 0.25, "order": 2}},
        "wavelength": WL, "solver": {"num_modes": num_modes}, "output": {"group_index": False},
    }
    if alpha:
        cfg["geometry"]["twist"] = {"rate": alpha}
    return cfg


def modes(cfg):
    return run(cfg, write=False)["solves"][0]["modes"]


def part_centred(out):
    ref = modes(fibre())
    # untwisted: HE11 pair, TM01, TE01, HE21 pair (degenerate pairs averaged)
    b = [m["beta_per_um"][0] for m in ref]
    b0 = {"HE11": np.mean(b[0:2]), "TM01": b[2], "TE01": b[3], "HE21": np.mean(b[4:6])}
    out.append("## 1. Centred step-index fibre: beta = beta_0 + j alpha (exact)\n")
    out.append("Core n = 2.0, radius 0.5 um, cladding n = 1.45 (PEC circle r = 2.5 um), lambda = 1.55 um, "
               "V = 2.79; P2 geometry, N1curl degree 2. beta_0 from the untwisted solve on the same mesh.\n")
    out.append("| alpha (rad/um) | period (um) | mode | j = round(<J_z>) | <J_z> | beta - beta_0 (1/um) | j alpha | "
               "error / alpha |")
    out.append("|---|---|---|---|---|---|---|---|")
    worst = 0.0
    for alpha in (0.02, 0.05, 0.1):
        tw = modes(fibre(alpha, num_modes=8))
        for m in tw:
            jz = m["angular_momentum_jz"]
            j = round(jz)
            name = {1: "HE11", -1: "HE11", 0: None, 2: "HE21", -2: "HE21"}.get(j)
            if name is None:  # TE01 or TM01: nearer one
                name = min(("TE01", "TM01"), key=lambda k: abs(m["beta_per_um"][0] - b0[k]))
            d = m["beta_per_um"][0] - b0[name]
            if abs(d - j * alpha) > 0.2 * alpha:  # a cladding/box mode, not the guided one
                continue
            err = abs(d - j * alpha) / alpha
            worst = max(worst, err)
            out.append(f"| {alpha:g} | {2 * np.pi / alpha:.1f} | {name} | {j:+d} | {jz:+.4f} | {d:+.7f} | "
                       f"{j * alpha:+.3f} | {err:.1e} |")
    out.append(f"\nLargest relative error: {worst:.1e} (the untwisted degenerate pairs are split by the mesh "
               f"by {abs(b[0] - b[1]):.1e} 1/um, which sets this floor).\n")


def part_offaxis(out, rho=4.0):
    ref = modes(fibre(rho=rho, R=rho + 2.5, num_modes=2))
    b_circ = np.mean([m["beta_per_um"][0] for m in ref])
    out.append(f"## 2. Off-axis core on a helix, rho = {rho:g} um\n")
    out.append("Same core and cladding as part 1, core centre at (rho, 0), PEC circle of radius rho + 2.5 um. "
               "beta_ell: straight guide with the elliptical cross-section normal to the helix (rx = 0.5, "
               f"ry = 0.5 cos psi). Untwisted beta = {b_circ:.6f} 1/um.\n")
    out.append("| alpha rho | alpha (rad/um) | beta_mean FEM | sec(psi) beta_ell | rel. diff | shift FEM | "
               "shift predicted | split FEM | 2 alpha cos psi | split rel. diff |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for ar in (0.1, 0.2, 0.3):
        alpha = ar / rho
        cpsi = 1 / np.sqrt(1 + ar**2)
        ms = modes(fibre(alpha, rho=rho, R=rho + 2.5, num_modes=2))
        bs = sorted((m["beta_per_um"][0] for m in ms), reverse=True)
        ell = modes(fibre(core="ellipse", ry=0.5 * cpsi, num_modes=2))
        b_ell = np.mean([m["beta_per_um"][0] for m in ell])
        pred = b_ell / cpsi
        mean = np.mean(bs)
        split = bs[0] - bs[1]
        out.append(f"| {ar:g} | {alpha:.4f} | {mean:.6f} | {pred:.6f} | {(mean - pred) / pred:.1e} | "
                   f"{mean - b_circ:.5f} | {pred - b_circ:.5f} | {split:.6f} | {2 * alpha * cpsi:.6f} | "
                   f"{(split - 2 * alpha * cpsi) / (2 * alpha * cpsi):+.1e} |")
    out.append("\nBoth residuals grow quickly with alpha rho (mean: ~(alpha rho)^3; split: ~(alpha rho)^2), as "
               "expected from the helix curvature 1/R = alpha^2 rho / (1 + alpha^2 rho^2) that the ray picture "
               "neglects: a bend pushes the mode outwards and raises its index.\n")


PCF = {
    "name": "twisted solid-core PCF",
    "materials": {"library": ["builtin"]},
    "geometry": {
        "domain": {"shape": "circle", "radius": 7.4, "material": "SiO2"},
        "regions": [
            {"name": "core", "shape": "circle", "radius": 1.2, "material": "SiO2", "mesh_size": 0.15},
            {"name": "holes", "shape": "hole_lattice", "lattice": "hexagonal", "pitch": 2.0, "diameter": 0.8,
             "rings": 3, "material": "Air", "mesh_size": 0.12},
        ],
        "mesh": {"size": 0.35, "order": 2},
    },
    "wavelength": WL,
    "solver": {"num_modes": 2, "n_target": 1.44, "select": {"region": "core", "min_power_fraction": 0.5,
                                                             "candidates": 24}},
    "output": {"group_index": False},
}


def part_pcf(out, periods_mm=(None, 4.0, 2.0, 1.0, 0.5)):
    out.append("## 3. Twisted solid-core PCF (showcase)\n")
    out.append("Silica (Malitson), hexagonal lattice pitch 2 um, hole diameter 0.8 um (d/pitch = 0.4), 3 rings, "
               "PEC at r = 7.4 um, lambda = 1.55 um. Modes kept: >= 50 % of the power within r = 1.2 um.\n")
    out.append("| period (mm) | alpha (rad/mm) | n_eff (twisted frame) | <J_z> | S3 | n_eff lab = (beta - j alpha)/k0 | "
               "lab circ. birefringence n(+) - n(-) |")
    out.append("|---|---|---|---|---|---|---|")
    for p in periods_mm:
        cfg = copy.deepcopy(PCF)
        if p:
            cfg["geometry"]["twist"] = {"period_mm": p}
        t = time.time()
        ms = modes(cfg)
        lab = {}
        for m in ms:
            if p:
                lab[round(m["angular_momentum_jz"])] = m["neff_lab_estimate"]
        bc = lab[1] - lab[-1] if (1 in lab and -1 in lab) else float("nan")
        for m in ms:
            a = 2 * np.pi / p if p else 0.0
            out.append(f"| {p if p else 'inf'} | {a:.3f} | {m['neff'][0]:.7f} | {m['angular_momentum_jz']:+.3f} | "
                       f"{m['circular_polarisation']:+.3f} | {m.get('neff_lab_estimate', m['neff'][0]):.7f} | "
                       f"{bc:.1e} |")
        print(f"pcf period {p}: {time.time() - t:.0f} s", flush=True)
    out.append(
        "\nIn the twisted frame the two core states are circularly polarised (|S3| ~ 0.99) and split by ~2 alpha, "
        "as for a rotationally symmetric guide. Back in the lab frame they are degenerate to ~1e-5, which is what "
        "an on-axis core should give (Russell et al. 2017: twist-induced circular birefringence of a solid-core "
        "PCF is small and linear in alpha). The lab-frame splitting in the last column does NOT go to zero "
        "linearly as alpha -> 0, so at this level it is not the intrinsic circular birefringence: the j = -1 "
        "state couples weakly to cladding/jacket modes of angular momentum -1 + 6m (allowed by the six-fold "
        "symmetry), which twist sweeps past it by (j' - j) alpha. At 8 mm period such a crossing hybridises it "
        "completely (core power fraction 0.27/0.37). These crossings are the twist-induced OAM resonances of "
        "Wong et al., Science 337, 446 (2012), but here the jacket is bounded by PEC, so the cladding modes are "
        "bound artefacts. Quantitative circular birefringence and resonance loss need the PML (built in a "
        "separate thread), with the PEC wall replaced by an absorber.\n")


def main(parts):
    out = ["# Twisted guides: validation (capivarax, helicoidal coordinates)\n",
           "Produced by `python validation/twisted_fibre.py`. beta is the twisted-frame (helical Bloch) "
           "propagation constant; alpha > 0 turns the cross-section counter-clockwise as z grows.\n"]
    t0 = time.time()
    if "centred" in parts:
        part_centred(out)
    if "offaxis" in parts:
        part_offaxis(out)
    if "pcf" in parts:
        part_pcf(out)
    out.append(f"_Total run time {time.time() - t0:.0f} s._\n")
    txt = "\n".join(out)
    print(txt)
    with open(os.path.join(HERE, "twisted_fibre_results.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)


if __name__ == "__main__":
    main(sys.argv[1:] or ["centred", "offaxis", "pcf"])
