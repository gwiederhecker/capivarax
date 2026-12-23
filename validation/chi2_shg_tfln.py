"""SHG in published x-cut thin-film LiNbO3 waveguides against capivarax (results: chi2_shg_tfln_results.md).

    python chi2_shg_tfln.py [workers]

The papers do not state every dimension: what is assumed is scanned.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from capivarax.builder import Model, rect, ridge
from capivarax.materials import builtin_library
from capivarax.runner import run

LN = {k: v for k, v in builtin_library()["LiNbO3"].to_dict().items() if k in ("optical", "crystal_class", "orientations")}


def model(width, film, etch, side, d33, wl, h, modes=6, W=9.0, H=6.0):
    """Top width, film, etch (um), sidewall angle (deg), d33 (pm/V), fundamental (um), mesh size in the film."""
    m = Model("tfln shg")
    m.domain(rect(W, H), "Air")
    m.layer("box", -H / 2, 0, "SiO2")
    m.define_material("LN", {**LN, "nonlinear": {"point_group": "3m", "d_pm_per_V": {"d22": 2.2, "d31": -4.6, "d33": d33}}})
    if film - etch > 1e-9:
        m.layer("slab", 0, film - etch, "LN", mesh_size=h, orientation="x-cut-y-prop")
    m.add("core", ridge(width, etch, sidewall_deg=side, base_y=film - etch), "LN", mesh_size=h, orientation="x-cut-y-prop")
    m.mesh(size=0.35)
    m.set(physics="chi2", wavelength=wl, solver={"num_modes": modes}, chi2={"process": "shg"})
    return m


JANKOWSKI = dict(width=1.85, film=0.7, etch=0.35, d33=-20.5, wl=2.05, h=0.09, modes=4)
WANG = dict(width=1.44, film=0.6, side=60, d33=-25, wl=1.55, h=0.07)
CASES = [(f"Jankowski 2020, sidewall {s} deg", dict(JANKOWSKI, side=s)) for s in (45, 60, 75, 90)]
CASES += [("Jankowski 2020, 60 deg, mesh / 1.5", dict(JANKOWSKI, side=60, h=0.06)),
          ("Jankowski 2020, 60 deg, 12 x 8 um domain", dict(JANKOWSKI, side=60, W=12.0, H=8.0))]
CASES += [(f"Wang 2018, etch {e} um", dict(WANG, etch=e)) for e in (0.30, 0.35, 0.40, 0.60)]
CASES += [("Zhao 2020, 1.2 um top width", dict(width=1.2, film=0.3, etch=0.05, side=75, d33=-25, wl=1.56, h=0.06, modes=4))]


def solve(case):
    r = run(model(**case[1]).to_dict(), write=False)
    best = [c for c in r["chi2"]["couplings"] if c["modes"][0] == c["modes"][1] == 0]
    return case[0], max(best, key=lambda c: c["kappa_per_sqrtW_cm"])


if __name__ == "__main__":
    print(f"{'case':44s} {'eta %/(W cm2)':>14s} {'period um':>10s} {'A_eff um2':>10s} {'GVM fs/mm':>10s}")
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 1) as pool:
        for name, c in pool.map(solve, CASES):
            print(f"{name:44s} {c['eta_qpm_percent_per_W_cm2']:14.0f} {c['qpm_period_um']:10.3f} "
                  f"{c['effective_area_um2']:10.3f} {c['group_velocity_mismatch_fs_per_mm'][0]:10.1f}")
