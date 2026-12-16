"""Cylindrical (axisymmetric) coordinates: the "infinite cylinder" benchmarks, optics and mechanics.

A cylinder that is infinite and uniform along its axis has modes ``f(r) exp(i m phi)`` with no axial
variation.  In the meridional cross-section (mesh ``x = r``, ``y`` = axial) it is a strip of any
height ``H``; the conditions on the top and bottom planes select the axially uniform fields:

* optics, PEC top/bottom -> TM (``E = E_y``), PMC top/bottom -> TE (``H = H_y``);
* mechanics, ``symmetric`` (``u_y = 0``) -> plane strain, ``antisymmetric`` (``u_r = u_phi = 0``) ->
  anti-plane shear.

``H`` is small, so modes with axial variation are far above the ones sought.  Exact solutions are in
:mod:`capivarax.axisym_analytic`.

Optics (fixed wavelength 1.55 um, eigenvalue: the azimuthal order m, real or complex):

O1. glass cylinder n = 2, radius a = 3 um, air gap, PEC walls at r = 1 and r = 5 um: every order of
    the first four modes, TM and TE, P2 and P3.
O2. same cylinder including the axis (r from 0): order, group index (vs the exact d nu / dk0) and
    resonant wavelengths of the integer orders m = 20, 21 (fixed-beta driver, solver.azimuthal_order).
O3. open cylinder (n = 1.8, a = 2 um) with a radial PML: complex m (radiation loss), TM and TE.
O4. anisotropic: z-cut LiNbO3 cylinder (optic axis along the rotation axis, lab frame: TM sees n_e,
    TE n_o), and a cylinder whose optic axis is azimuthal (tensor_frame: local, the crystal axes
    co-rotating with phi: TE sees n_o radially and n_e azimuthally, order scaled by n_e/n_o).

Mechanics (given integer m, eigenvalue: frequency):

M1. free silica rod, a = 0.5 um (the 1 um rod of validation/silica_rod_acoustic.py), plane strain
    m = 0..3 and anti-plane m = 0, 1, 4, P2 and P3; the rod contains the axis (regularity conditions
    applied automatically per m).
M2. hexagonal CdS rod with the c axis along the rotation axis (Bond-rotated from the crystal frame):
    plane strain is the isotropic problem with (c11, c66), anti-plane with c44.
M3. silica rod in an unbounded Si3N4 matrix with a radial PML: complex frequency of anti-plane modes.

Run:  python validation/cylindrical_resonators.py  -> validation/cylindrical_resonators_results.md + PNG
"""

import os
import time
import warnings

import numpy as np

from capivarax.axisym_analytic import (cylinder_optical_det, cylinder_order_complex, cylinder_orders,
                                       cylinder_resonance_k0, rod_antiplane_frequencies, rod_antiplane_leaky,
                                       rod_plane_strain_frequencies)
from capivarax.elastic_analytic import IsotropicElastic
from capivarax.materials import load_library
from capivarax.runner import run

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
WL = 1.55
K0 = 2 * np.pi / WL
LIB = load_library(["builtin", "numbat"])
lines: list[str] = []
plot: dict[str, list] = {}


def log(s=""):
    print(s)
    lines.append(s)


def iso(name):
    m = LIB[name]
    return IsotropicElastic.from_voigt(np.asarray(m.stiffness), m.density)


# ------------------------------------------------------------------------------------------ optics
def optical_cfg(r0, a, r1, H, n_core, pol, degree=2, h=0.05, pml=None, n_target=1.85, core_mat=None,
                frame="lab", orientation=None, R=None):
    mats = {"G": {"optical": {"type": "isotropic", "n": n_core}}, "V": {"optical": {"type": "isotropic", "n": 1.0}}}
    core = {"name": "core", "shape": "rectangle", "center": [(r0 + a) / 2, H / 2], "width": a - r0, "height": H,
            "material": core_mat or "G"}
    if orientation is not None:
        core["orientation"] = orientation
    geo = {"coordinates": {"system": "cylindrical", "reference_radius": R or a, "tensor_frame": frame},
           "domain": {"shape": "rectangle", "center": [(r0 + r1) / 2, H / 2], "width": r1 - r0, "height": H,
                      "material": "V"},
           "regions": [core], "mesh": {"size": h}}
    if pml:
        geo["pml"] = {"thickness": pml, "sides": ["right"]}
    bnd = {"default": "pec"} if pol == "TM" else {"default": "pec", "top": "pmc", "bottom": "pmc"}
    return {"materials": {"library": ["builtin"], "define": mats}, "geometry": geo, "wavelength": WL,
            "solver": {"num_modes": 4, "n_target": n_target, "element": {"degree": degree}, "boundary": bnd},
            "output": {"group_index": True}}


def o1():
    log("## O1. Closed cylinder, real azimuthal order at fixed wavelength\n")
    log("n = 2 glass, a = 3 um, PEC walls at r = 1 and 5 um, H = 0.2 um, mesh h = 0.05 um, lambda = 1.55 um.\n")
    log("| pol | degree | m (FEM) | m (exact) | abs. error | TE fraction |")
    log("|---|---|---|---|---|---|")
    worst = {}
    for pol in ("TM", "TE"):
        ex = cylinder_orders(K0, [3.0], [2.0, 1.0], pol, 1.0, 5.0, 5, 2.0 * K0 * 3.0 * 1.05)
        for deg in (2, 3):
            res = run(optical_cfg(1.0, 3.0, 5.0, 0.2, 2.0, pol, deg), write=False)
            for md in res["solves"][0]["modes"]:
                m = md["azimuthal_order"][0]
                e = ex[np.argmin(abs(ex - m))]
                worst[(pol, deg)] = max(worst.get((pol, deg), 0), abs(m - e))
                plot.setdefault(f"O1 {pol} P{deg}", []).append((m, abs(m - e) / e))
                log(f"| {pol} | P{deg} | {m:.10f} | {e:.10f} | {abs(m - e):.1e} | {md['te_fraction']:.3f} |")
    log("")
    return worst


def o2():
    log("## O2. Cylinder including the axis: order, group index, integer-m resonances\n")
    a, R1, H = 3.0, 5.0, 0.2
    res = run(optical_cfg(0.0, a, R1, H, 2.0, "TM", 3), write=False)
    md = res["solves"][0]["modes"][0]
    m = md["azimuthal_order"][0]
    from scipy.optimize import brentq

    def nu_at(k0):
        return brentq(lambda nu: cylinder_optical_det(nu, k0, [a], [2.0, 1.0], "TM", None, R1).real, m - 0.05, m + 0.05,
                      xtol=1e-14)
    e = nu_at(K0)
    dk = 1e-5
    ng = (nu_at(K0 + dk) - nu_at(K0 - dk)) / (2 * dk) / a
    log(f"TM, P3, domain 0 < r < 5 um (PEC at the axis): m = {m:.10f}, exact {e:.10f} (error {abs(m - e):.1e}); "
        f"group index at R = 3 um {md['group_index']:.8f}, exact {ng:.8f} (error {abs(md['group_index'] - ng):.1e}); "
        f"FSR {md['fsr_GHz']:.2f} GHz.\n")
    cfg = optical_cfg(0.0, a, R1, H, 2.0, "TM", 3)
    cfg["solver"].update(driver="fixed_beta", azimuthal_order=[20, 21], material_wavelength=WL)
    r2 = run(cfg, write=False)
    log("| m | resonant wavelength FEM (um) | exact (um) | rel. error |")
    log("|---|---|---|---|")
    worst = abs(m - e)
    for s in r2["solves"]:
        mm = int(round(s["azimuthal_order"]))
        k = s["modes"][0]["k0_per_um"]
        exk = cylinder_resonance_k0(mm, [a], [2.0, 1.0], "TM", None, R1, k * 0.995, k * 1.005, 200)
        ek = exk[np.argmin(abs(exk - k))]
        log(f"| {mm} | {2 * np.pi / k:.10f} | {2 * np.pi / ek:.10f} | {abs(k - ek) / ek:.1e} |")
    log("")
    return worst, abs(md["group_index"] - ng)


def o3():
    log("## O3. Open cylinder with a radial PML: complex azimuthal order\n")
    log("n = 1.8, a = 2 um, PEC at r = 0.5 um, air to r = 4 um, PML 4 < r < 5 um (sides: [right]), "
        "H = 0.1 um, h = 0.05 um. Exact: outgoing H^(1)_nu of complex order (mpmath). Only the whispering-"
        "gallery modes (small pml_energy_fraction) are listed.\n")
    log("| pol | degree | m (FEM) | m (exact) | rel. error Re | rel. error Im | Q (FEM) |")
    log("|---|---|---|---|---|---|---|")
    worst = 0.0
    for pol in ("TM", "TE"):
        for deg in (2, 3):
            cfg = optical_cfg(0.5, 2.0, 5.0, 0.1, 1.8, pol, deg, pml=1.0, n_target=1.6)
            cfg["solver"]["num_modes"] = 6
            res = run(cfg, write=False)
            for md in res["solves"][0]["modes"]:
                if md["pml_energy_fraction"] > 0.1:
                    continue
                m = complex(*md["azimuthal_order"])
                e = cylinder_order_complex(m, K0, [2.0], [1.8, 1.0], pol, 0.5)
                er, ei = abs(m.real - e.real) / e.real, abs(m.imag - e.imag) / abs(e.imag)
                worst = max(worst, er, ei)
                plot.setdefault(f"O3 {pol} P{deg}", []).append((m.real, ei))
                log(f"| {pol} | P{deg} | {m.real:.8f}{m.imag:+.3e}i | {e.real:.8f}{e.imag:+.3e}i | {er:.1e} | {ei:.1e} | "
                    f"{md['quality_factor']:.4g} |")
    log("")
    return worst


def o4():
    log("## O4. Anisotropic cylinders (permittivity transforms)\n")
    eps = LIB["LiNbO3"].eps_crystal(WL).real
    no, ne = np.sqrt(eps[0, 0]), np.sqrt(eps[2, 2])
    log(f"LiNbO3 at 1.55 um: n_o = {no:.6f}, n_e = {ne:.6f}; a = 3 um, PEC at 1 and 5 um, P3.\n")
    log("| case | pol | m (FEM) | m (exact) | abs. error |")
    log("|---|---|---|---|---|")
    worst = 0.0
    cases = [("z-cut (optic axis along the rotation axis y), lab frame", "z-cut-x-prop", "lab", (no, ne, no)),
             ("optic axis azimuthal (local z = phi), tensor_frame local", None, "local", (no, no, ne))]
    for label, ori, frame, trip in cases:
        for pol in ("TM", "TE"):
            ex = cylinder_orders(K0, [3.0], [trip, 1.0], pol, 1.0, 5.0, 5, max(trip) * K0 * 3.0 * 1.05)
            cfg = optical_cfg(1.0, 3.0, 5.0, 0.2, 2.0, pol, 3, core_mat="LiNbO3", frame=frame, orientation=ori,
                              n_target=2.1)
            res = run(cfg, write=False)
            md = res["solves"][0]["modes"][0]
            m = md["azimuthal_order"][0]
            e = ex[np.argmin(abs(ex - m))]
            worst = max(worst, abs(m - e))
            log(f"| {label} | {pol} | {m:.10f} | {e:.10f} | {abs(m - e):.1e} |")
    try:
        run(optical_cfg(1.0, 3.0, 5.0, 0.2, 2.0, "TM", 2, core_mat="LiNbO3", orientation="x-cut-y-prop"), write=False)
        log("\nx-cut LiNbO3 in the lab frame: NOT refused (unexpected)")
    except ValueError as err:
        log(f"\nx-cut LiNbO3 in the lab frame is refused (not axisymmetric): `{str(err)[:110]}...`")
    log("")
    return worst


# --------------------------------------------------------------------------------------- mechanics
def rod_cfg(material, a, H, orders, kind, degree=2, h=0.02, orientation=None, matrix=None, gap=0.0, pml=None,
            ft=None):
    r1 = a + gap + (pml or 0.0)
    if matrix is None:
        dom = {"shape": "rectangle", "center": [a / 2, H / 2], "width": a, "height": H, "material": material}
        regs = []
        if orientation is not None:
            dom["orientation"] = orientation
    else:
        dom = {"shape": "rectangle", "center": [r1 / 2, H / 2], "width": r1, "height": H, "material": matrix}
        regs = [{"name": "rod", "shape": "rectangle", "center": [a / 2, H / 2], "width": a, "height": H,
                 "material": material}]
    geo = {"coordinates": {"system": "cylindrical", "reference_radius": a}, "domain": dom, "regions": regs,
           "mesh": {"size": h}}
    if pml:
        geo["pml"] = {"thickness": pml, "sides": ["right"]}
    s = {"num_modes": 6, "element": {"degree": degree}, "boundary": {"default": "free", "top": kind, "bottom": kind}}
    if ft:
        s["frequency_target_GHz"] = ft
    return {"physics": "acoustic", "materials": {"library": ["builtin", "numbat"]}, "geometry": geo,
            "azimuthal_order": orders, "solver": s}


def m1():
    log("## M1. Free silica rod (a = 0.5 um), k_axis = 0\n")
    log("SiO2_2013_Laude, strip 0 < r < 0.5 um, H = 0.05 um, h = 0.02 um. Zero-frequency rigid motions "
        "(m = 0 rotation, m = 1 translation, m = 0 axial translation) are found and left out.\n")
    mat = iso("SiO2_2013_Laude")
    log("| family | degree | m | f FEM (GHz) | f exact (GHz) | rel. error |")
    log("|---|---|---|---|---|---|")
    worst = {}
    for kind, orders in (("symmetric", [0, 1, 2, 3]), ("antisymmetric", [0, 1, 4])):
        for deg in (2, 3):
            res = run(rod_cfg("SiO2_2013_Laude", 0.5, 0.05, orders, kind, deg), write=False)
            for s in res["solves"]:
                n = int(s["azimuthal_order"])
                ex = (rod_plane_strain_frequencies(n, 0.5e-6, mat, 30e9) if kind == "symmetric"
                      else rod_antiplane_frequencies(n, 0.5e-6, mat, 8)) / 1e9
                for md in s["modes"]:
                    f = md["frequency_GHz"]
                    if f < 1e-3:
                        continue
                    e = ex[np.argmin(abs(ex - f))]
                    rel = abs(f - e) / e
                    fam = "plane strain" if kind == "symmetric" else "anti-plane"
                    worst[(fam, deg)] = max(worst.get((fam, deg), 0), rel)
                    plot.setdefault(f"M1 {fam} P{deg}", []).append((f, rel))
                    log(f"| {fam} | P{deg} | {n} | {f:.9f} | {e:.9f} | {rel:.1e} |")
    log("")
    return worst


def m2():
    log("## M2. Hexagonal CdS rod, c axis along the rotation axis (Bond transform)\n")
    C = np.asarray(LIB["CdS_1973_Auld"].stiffness)
    rho = LIB["CdS_1973_Auld"].density
    inplane = IsotropicElastic(C[0, 0], C[5, 5], rho)  # c11 = c12 + 2 c66 (transversely isotropic)
    anti = IsotropicElastic(C[0, 0], C[3, 3], rho)
    log("Crystal c axis rotated onto the lab y (rotation axis): orientation {lab_axes: {y: Z, z: X}}. Plane "
        "strain = isotropic with (c11, c66), anti-plane = shear c44. P3, h = 0.02 um.\n")
    log("| family | m | f FEM (GHz) | f exact (GHz) | rel. error |")
    log("|---|---|---|---|---|")
    worst = 0.0
    ori = {"lab_axes": {"y": "Z", "z": "X"}}
    for kind, orders in (("symmetric", [0, 2]), ("antisymmetric", [1, 3])):
        res = run(rod_cfg("CdS_1973_Auld", 0.5, 0.05, orders, kind, 3, orientation=ori), write=False)
        for s in res["solves"]:
            n = int(s["azimuthal_order"])
            ex = (rod_plane_strain_frequencies(n, 0.5e-6, inplane, 20e9) if kind == "symmetric"
                  else rod_antiplane_frequencies(n, 0.5e-6, anti, 8)) / 1e9
            for md in s["modes"][:4]:
                f = md["frequency_GHz"]
                if f < 1e-3:
                    continue
                e = ex[np.argmin(abs(ex - f))]
                worst = max(worst, abs(f - e) / e)
                log(f"| {'plane strain' if kind == 'symmetric' else 'anti-plane'} | {n} | {f:.9f} | {e:.9f} | "
                    f"{abs(f - e) / e:.1e} |")
    try:
        run(rod_cfg("CdS_1973_Auld", 0.5, 0.05, [1], "symmetric", 2), write=False)
        log("\nCdS with the c axis along z (not the rotation axis): NOT refused (unexpected)")
    except ValueError as err:
        log(f"\nCdS with its c axis along z (perpendicular to the rotation axis) is refused: `{str(err)[:100]}...`")
    log("")
    return worst


def m3():
    log("## M3. Leaky anti-plane modes: silica rod in an unbounded Si3N4 matrix (radial PML)\n")
    log("a = 0.5 um SiO2_2013_Laude in Si3N4_2014_Wolff to r = 2 um, PML 2 < r < 3 um, antisymmetric top/bottom, "
        "frequency_target_GHz = 6. Exact: J_m / H^(1)_m matching, complex Omega.\n")
    core, matrix = iso("SiO2_2013_Laude"), iso("Si3N4_2014_Wolff")
    log("| degree | m | Omega/2pi FEM (GHz) | exact (GHz) | rel. error Re | rel. error Im | Q |")
    log("|---|---|---|---|---|---|---|")
    worst = 0.0
    for deg in (2, 3):
        res = run(rod_cfg("SiO2_2013_Laude", 0.5, 0.05, [1, 3], "antisymmetric", deg, h=0.03,
                          matrix="Si3N4_2014_Wolff", gap=1.5, pml=1.0, ft=6.0), write=False)
        for s in res["solves"]:
            n = int(s["azimuthal_order"])
            for md in s["modes"]:
                if md["pml_energy_fraction"] > 0.5:
                    continue
                w = 2 * np.pi * 1e9 * complex(md["frequency_GHz"], md["frequency_imag_GHz"])
                e = rod_antiplane_leaky(n, 0.5e-6, core, matrix, w)
                er, ei = abs(w.real - e.real) / e.real, abs(w.imag - e.imag) / abs(e.imag)
                if er > 1e-2:
                    continue  # PML (continuum) mode: no exact partner nearby
                worst = max(worst, er, ei)
                log(f"| P{deg} | {n} | {w.real / 2 / np.pi / 1e9:.8f}{w.imag / 2 / np.pi / 1e9:+.6f}i | "
                    f"{e.real / 2 / np.pi / 1e9:.8f}{e.imag / 2 / np.pi / 1e9:+.6f}i | {er:.1e} | {ei:.1e} | "
                    f"{md['quality_factor']:.3g} |")
    log("")
    return worst


def figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for k, (key, pts) in enumerate(sorted((k, v) for k, v in plot.items() if k.startswith("O"))):
        x, y = np.array(pts).T
        axs[0].semilogy(x, np.maximum(y, 1e-14), "os^vDx"[k % 6], label=key, ms=5, mfc="none" if "P2" in key else None)
    axs[0].set_xlabel("azimuthal order Re m")
    axs[0].set_ylabel("relative error (Im part for O3)")
    axs[0].set_title("optics: m at 1.55 um vs exact")
    axs[0].legend(fontsize=7)
    for k, (key, pts) in enumerate(sorted((k, v) for k, v in plot.items() if k.startswith("M"))):
        x, y = np.array(pts).T
        axs[1].semilogy(x, np.maximum(y, 1e-14), "os^v"[k % 4], label=key, ms=5, mfc="none" if "P2" in key else None)
    axs[1].set_xlabel("frequency (GHz)")
    axs[1].set_ylabel("relative error")
    axs[1].set_title("mechanics: f at integer m vs exact (silica rod)")
    axs[1].legend(fontsize=7)
    fig.savefig(path, dpi=130)


def main():
    t0 = time.time()
    log("# Cylindrical coordinates: infinite-cylinder benchmarks\n")
    log("Generated by validation/cylindrical_resonators.py.\n")
    w1 = o1()
    w2, dng = o2()
    w3 = o3()
    w4 = o4()
    v1 = m1()
    v2 = m2()
    v3 = m3()
    log("## Summary\n")
    log("| benchmark | worst error |")
    log("|---|---|")
    for (pol, deg), v in w1.items():
        log(f"| O1 closed cylinder {pol} P{deg}, abs. error in m | {v:.1e} |")
    log(f"| O2 axis included, abs. error in m / in n_g | {w2:.1e} / {dng:.1e} |")
    log(f"| O3 open cylinder (PML), rel. error Re/Im m | {w3:.1e} |")
    log(f"| O4 anisotropic LiNbO3 (lab and local frame), abs. error in m | {w4:.1e} |")
    for (fam, deg), v in v1.items():
        log(f"| M1 silica rod {fam} P{deg}, rel. error in f | {v:.1e} |")
    log(f"| M2 hexagonal CdS rod (Bond-rotated), rel. error in f | {v2:.1e} |")
    log(f"| M3 leaky rod in matrix (PML), rel. error Re/Im Omega | {v3:.1e} |")
    log(f"\nTotal time {time.time() - t0:.0f} s.")
    with open(os.path.join(HERE, "cylindrical_resonators_results.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    figure(os.path.join(HERE, "cylindrical_resonators.png"))


if __name__ == "__main__":
    main()
