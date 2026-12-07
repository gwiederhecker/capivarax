"""h-convergence of TE0 for the Si wire (500x220, SiO2) and the x-cut TFLN ridge examples.

Run:  python validation/convergence.py   (prints a markdown table)
"""

import copy
import os
import time

import numpy as np
import yaml

from brillouinx.runner import build_problem

HERE = os.path.dirname(os.path.abspath(__file__))


def te0(cfg, family, degree, scale):
    c = copy.deepcopy(cfg)
    c["solver"]["element"] = {"family": family, "degree": degree}
    c["geometry"]["mesh"]["size"] *= scale
    for r in c["geometry"]["regions"]:
        if r.get("mesh_size"):
            r["mesh_size"] *= scale
    t = time.time()
    s = build_problem(c, os.path.join(HERE, "..", "examples"))
    md = s.solve_wavelength(1.55, 1)[0]
    ndof = s.V.dofmap.index_map.size_global * s.V.dofmap.index_map_bs
    return md.neff.real, ndof, time.time() - t


def main():
    for ex in ("si_wire.yaml", "tfln_ridge_xcut.yaml"):
        with open(os.path.join(HERE, "..", "examples", ex)) as fh:
            cfg = yaml.safe_load(fh)
        cfg["wavelength"] = 1.55
        print(f"\n### {cfg['name']}\n")
        print("| element | mesh scale | dofs | n_eff (TE0) | time (s) |")
        print("|---|---|---|---|---|")
        for fam, deg in (("N1curl", 1), ("N1curl", 2), ("N2curl", 2), ("N1curl", 3)):
            vals = []
            for sc in (2.0, 1.0, 0.5):
                if deg == 3 and sc < 1.0:
                    continue
                n, nd, t = te0(cfg, fam, deg, sc)
                vals.append(n)
                print(f"| {fam} k={deg} | {sc} | {nd} | {n:.8f} | {t:.1f} |")
            if len(vals) == 3:
                d1, d2 = vals[0] - vals[1], vals[1] - vals[2]
                p = np.log2(abs(d1 / d2)) if d2 != 0 else float("nan")
                rich = vals[2] - d2 / (2**p - 1) if np.isfinite(p) and p > 0 else float("nan")
                print(f"| {fam} k={deg} | observed order {p:.2f} | | Richardson {rich:.8f} | |")


if __name__ == "__main__":
    main()
