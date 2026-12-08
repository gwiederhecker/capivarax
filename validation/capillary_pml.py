"""Anti-resonant capillary (single thin silica ring in air) with a rectangular PML: FEM vs exact.

The exact complex effective indices come from :mod:`capivarax.analytic` (vector multilayer
cylinder: J in the air core, J/Y in the ring, outgoing H^(1) outside).  The FEM uses the
Cartesian PML of ``geometry.pml`` on a square domain around the circular structure.

Studies (lambda = 1.55 um, core radius 10 um, wall 0.5 um, n = 1.45, quarter domain for HE11):

1. PML thickness d, with the default grazing-incidence strength (``n_transverse: auto``) and
   with the textbook normal-incidence strength (``n_transverse = n_background = 1``), for the
   rectangular frame (square domain) and the circular annulus (circular domain of the same
   radius, quarter disk);
2. PML profile order and target reflection;
3. mesh size and element degree;
4. full domain: HE11, TE01, TM01, HE21 against the exact values, rectangular and circular PML.

Run:  python validation/capillary_pml.py   -> validation/capillary_pml_results.md + PNG
"""

import copy
import os
import sys
import time
import warnings

import numpy as np

from capivarax.analytic import capillary_modes
from capivarax.runner import build_problem
from capivarax.symmetry import apply_symmetry

warnings.simplefilter("ignore")
WL, A, T, NG = 1.55, 10.0, 0.5, 1.45
EXACT = capillary_modes(WL, A, T, NG)
HERE = os.path.dirname(os.path.abspath(__file__))

BASE = {
    "materials": {"define": {"glass": {"optical": {"type": "isotropic", "n": NG}},
                             "air": {"optical": {"type": "isotropic", "n": 1.0}}}},
    "geometry": {
        "domain": {"shape": "rectangle", "center": [0, 0], "width": 32, "height": 32, "material": "air"},
        "regions": [
            {"name": "ring", "shape": "circle", "center": [0, 0], "radius": A + T, "material": "glass",
             "mesh_size": 0.12, "edge_mesh_size": 0.12, "edge_distance": 1.0},
            {"name": "core", "shape": "circle", "center": [0, 0], "radius": A, "material": "air"},
        ],
        "pml": {"thickness": 3.0, "order": 2, "reflection": 1e-8},
        "symmetry": {"x": "pec", "y": "pmc"},
        "mesh": {"size": 0.45, "order": 2},
    },
    "wavelength": WL,
    "solver": {"element": {"family": "N1curl", "degree": 2}},
}


def case(d=3.0, gap=2.5, h=0.45, hr=0.12, degree=2, order=2, R=1e-8, n_t="auto", full=False, shape="rectangular"):
    cfg = copy.deepcopy(BASE)
    g = cfg["geometry"]
    W = 2 * (A + T + gap + d)
    if shape == "circular":
        g["domain"] = {"shape": "circle", "center": [0, 0], "radius": W / 2, "material": "air"}
    else:
        g["domain"]["width"] = g["domain"]["height"] = W
    g["pml"] = {"shape": shape, "thickness": d, "order": order, "reflection": R, "n_transverse": n_t}
    g["mesh"]["size"] = h
    g["regions"][0].update(mesh_size=hr, edge_mesh_size=hr)
    cfg["solver"]["element"]["degree"] = degree
    if full:
        g.pop("symmetry")
    cfg, _ = apply_symmetry(cfg)
    t0 = time.time()
    s = build_problem(cfg, ".")
    ndof = s.V.dofmap.index_map.size_global
    return s, ndof, t0


def he11(**kw):
    s, ndof, t0 = case(**kw)
    ex = EXACT["HE11"]["neff"]
    modes = s.solve_wavelength(WL, 8, ex.real)
    m = min(modes, key=lambda m: abs(m.neff - ex))
    return m.neff, ndof, time.time() - t0, s.transform.sigma0


def fmt_row(label, ne, ndof, dt, sig):
    ex = EXACT["HE11"]["neff"]
    return (f"| {label} | {ndof} | {ne.real:.9f} | {ne.imag:.5e} | {ne.real - ex.real:+.1e} | "
            f"{(ne.imag - ex.imag) / ex.imag * 100:+.3f} | {sig:.3g} | {dt:.1f} |")


HDR = ("| case | dofs | Re n_eff | Im n_eff | Re error | Im rel. error (%) | sigma0 | time (s) |\n"
       "|---|---|---|---|---|---|---|---|")


def main():
    out = [f"### Anti-resonant capillary: a = {A} um, t = {T} um, n = {NG}, lambda = {WL} um\n",
           "Exact (multilayer determinant, `capivarax.analytic`):\n",
           "| mode | n_eff | loss (dB/m) |", "|---|---|---|"]
    for k, v in EXACT.items():
        out.append(f"| {k} | {v['neff'].real:.10f} + {v['neff'].imag:.6e} i | {v['loss_dB_per_m']:.2f} |")
    curves = {}

    out += ["", "#### 1. PML thickness d (gap ring-to-PML 2.5 um, h_air 0.45, h_ring 0.12, N1curl k=2, "
            "quarter domain, R = 1e-8, order 2). Rectangular: square domain of side 2(a + t + gap + d); "
            "circular: disk of that diameter.", "", HDR]
    for shape, n_t, tag in (("rectangular", "auto", "rectangular, auto (grazing)"),
                            ("rectangular", 1.0, "rectangular, n_t = 1 (normal incidence)"),
                            ("circular", "auto", "circular, auto (grazing)"),
                            ("circular", 1.0, "circular, n_t = 1 (normal incidence)")):
        errs = []
        for d in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
            ne, nd, dt, sig = he11(d=d, n_t=n_t, shape=shape)
            out.append(fmt_row(f"{tag}, d = {d}", ne, nd, dt, sig))
            errs.append((d, abs((ne.imag - EXACT["HE11"]["neff"].imag) / EXACT["HE11"]["neff"].imag)))
            print(out[-1], flush=True)
        curves[tag] = errs

    out += ["", "#### 2. Profile order and target reflection (d = 3)", "", HDR]
    for order, R in ((1, 1e-8), (2, 1e-4), (2, 1e-6), (2, 1e-12), (3, 1e-8)):
        ne, nd, dt, sig = he11(order=order, R=R)
        out.append(fmt_row(f"order {order}, R = {R:g}", ne, nd, dt, sig))
        print(out[-1], flush=True)

    out += ["", "#### 3. Mesh and element degree (d = 3, auto)", "", HDR]
    for h, hr, k in ((0.9, 0.25, 2), (0.6, 0.18, 2), (0.45, 0.12, 2), (0.3, 0.08, 2), (0.9, 0.25, 1),
                     (0.45, 0.12, 1), (0.3, 0.06, 1), (0.9, 0.25, 3), (0.6, 0.18, 3)):
        ne, nd, dt, sig = he11(h=h, hr=hr, degree=k)
        out.append(fmt_row(f"h_air {h}, h_ring {hr}, k = {k}", ne, nd, dt, sig))
        print(out[-1], flush=True)

    for shape in ("rectangular", "circular"):
        out += ["", f"#### 4{'a' if shape == 'rectangular' else 'b'}. Full domain (no symmetry), {shape} PML, d = 3, "
                "auto: first core modes", "",
                "| mode | n_eff FEM | n_eff exact | Re error | Im rel. error (%) |", "|---|---|---|---|---|"]
        s, nd, t0 = case(full=True, shape=shape)
        modes = s.solve_wavelength(WL, 16, 0.997)
        for lab, v in EXACT.items():
            ex = v["neff"]
            m = min(modes, key=lambda m: abs(m.neff - ex))
            out.append(f"| {lab} | {m.neff.real:.9f} + {m.neff.imag:.5e} i | {ex.real:.9f} + {ex.imag:.5e} i | "
                       f"{m.neff.real - ex.real:+.1e} | {(m.neff.imag - ex.imag) / ex.imag * 100:+.3f} |")
            print(out[-1], flush=True)
        out.append(f"\n({nd} dofs, {time.time() - t0:.1f} s, 16 modes requested about n = 0.997.)")

    with open(os.path.join(HERE, "capillary_pml_results.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for tag, e in curves.items():
            d, er = np.array(e).T
            ax.semilogy(d, er * 100, ("o-" if tag.startswith("rect") else "s--"), label=tag)
        ax.set_xlabel("PML thickness d (um)")
        ax.set_ylabel("|Im n_eff error| (%)")
        ax.set_title("Capillary HE11 leakage vs PML thickness")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "capillary_pml.png"), dpi=150)
    except Exception as exc:  # pragma: no cover
        print("plot skipped:", exc, file=sys.stderr)


if __name__ == "__main__":
    main()
