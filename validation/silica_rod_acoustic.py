"""Elastic modes of a 1 um diameter silica rod in vacuum: FEM vs exact Pochhammer-Chree dispersion.

Material: NumBAT's ``SiO2_2013_Laude`` (c11 = 78, c12 = 16, c44 = 31 GPa, rho = 2203 kg/m^3),
exactly isotropic (c11 - c12 = 2 c44).  Exact frequencies from :mod:`capivarax.elastic_analytic`
(3x3 traction determinant for each azimuthal order n; n = 0 splits into longitudinal L and
torsional T).

Studies:

1. dispersion f(q) of every mode below F_MAX for q = 0.25 ... 12 /um, FEM (P2, h = 0.05 um,
   quadratic geometry) vs exact, per family (L, T, F = n1, n2 ... n8); every FEM mode is matched to
   the nearest exact root of the order the solver assigns it (``azimuthal_order``), and every
   exact root below F_MAX is checked to have a FEM partner (twice for n >= 1);
2. group velocity (Hellmann-Feynman) vs the exact d Omega/dq (central difference of the root);
3. mesh size and element degree at q = 4 /um and q = 11 /um (q = 2 beta of backward SBS at
   1.55 um in a silica nanowire is ~ 11 /um).

Run:  python validation/silica_rod_acoustic.py   -> validation/silica_rod_acoustic_results.md + PNG
"""

import os
import time
import warnings

import numpy as np

from capivarax.elastic_analytic import IsotropicElastic, rod_frequencies
from capivarax.runner import build_elastic_problem

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
A = 0.5  # um
F_MAX = 10.0  # GHz
MAT = IsotropicElastic(78e9, 31e9, 2203.0)
FAM = {"L": (0, "L"), "T": (0, "T"), "F": (1, "auto"), **{f"n{n}": (n, "auto") for n in range(2, 9)}}


def cfg(h=0.05, degree=2, order=2):
    return {
        "physics": "acoustic",
        "materials": {"library": ["builtin", "numbat"]},
        "geometry": {
            "domain": {"shape": "rectangle", "center": [0, 0], "width": 1.2, "height": 1.2, "material": "Vacuum"},
            "regions": [{"name": "rod", "shape": "circle", "center": [0, 0], "radius": A, "material": "SiO2_2013_Laude"}],
            "mesh": {"size": h, "order": order},
        },
        "solver": {"element": {"degree": degree}},
    }


_cache = {}


def exact(q, fam):
    key = (round(q, 10), fam)
    if key not in _cache:
        n, f = FAM[fam]
        _cache[key] = rod_frequencies(q * 1e6, n, A * 1e-6, MAT, 2 * np.pi * (F_MAX * 1.3) * 1e9, f) / 2 / np.pi / 1e9
    return _cache[key]


def exact_vg(q, fam, f0, dq=1e-4):
    """d Omega / dq of the exact branch through (q, f0), m/s."""
    fp, fm = exact_near(q + dq, fam, f0), exact_near(q - dq, fam, f0)
    return 2 * np.pi * 1e9 * (fp - fm) / (2 * dq * 1e6)


def exact_near(q, fam, f0):
    n, f = FAM[fam]
    r = rod_frequencies(q * 1e6, n, A * 1e-6, MAT, 2 * np.pi * (f0 * 1.05 + 0.05) * 1e9, f) / 2 / np.pi / 1e9
    return r[np.argmin(abs(r - f0))]


def modes_below(solver, q, fmax):
    """All modes below fmax (GHz): ask for more until the highest returned exceeds fmax."""
    k = 16
    while True:
        ms = solver.solve_wavenumber(q, k)
        if (ms and ms[-1].frequency_GHz > fmax) or k >= 256:
            return [m for m in ms if m.frequency_GHz <= fmax]
        k *= 2


def main():
    lines = []
    P = lines.append
    P(f"### Silica rod in vacuum, diameter {2 * A} um: FEM vs Pochhammer-Chree")
    P("")
    P(f"SiO2_2013_Laude (NumBAT): c11 = 78 GPa, c12 = 16 GPa, c44 = 31 GPa, rho = 2203 kg/m^3; "
      f"c_L = {MAT.c_long:.1f} m/s, c_T = {MAT.c_shear:.1f} m/s, sqrt(E/rho) = {MAT.c_bar:.1f} m/s.")
    P("")

    # ---------------------------------------------------------------- 1, 2. dispersion
    t0 = time.time()
    solver = build_elastic_problem(cfg())
    qs = np.round(np.arange(0.25, 12.0001, 0.25), 6)
    fem_pts = []  # (q, f, fam, n_est, vg)
    for q in qs:
        for md in modes_below(solver, q, F_MAX):
            p = solver.mode_properties(md)
            fem_pts.append((q, p["frequency_GHz"], p["family"], p["azimuthal_order"], p["group_velocity_m_per_s"]))
    t_fem = time.time() - t0
    err = {k: [] for k in FAM}
    worst = {}
    unmatched = []
    vg_err = {k: [] for k in FAM}
    for q, f, fam, nest, vg in fem_pts:
        if fam not in FAM:
            unmatched.append((q, f, fam, nest))
            continue
        ex = exact(q, fam)
        if len(ex) == 0:
            unmatched.append((q, f, fam, nest))
            continue
        k = int(np.argmin(abs(ex - f)))
        err[fam].append(abs(f - ex[k]) / ex[k])
        worst.setdefault(fam, (0, None))
        if err[fam][-1] > worst[fam][0]:
            worst[fam] = (err[fam][-1], (q, f, ex[k], nest))
    # group velocity on a subset (every 4th q) to keep the run short
    for q, f, fam, nest, vg in fem_pts:
        if fam in FAM and abs(q / 1.0 - round(q)) < 1e-9 and f > 0.05:
            ve = exact_vg(q, fam, f)
            vg_err[fam].append(abs(vg - ve) / MAT.c_shear)
    # completeness: each exact root below F_MAX must appear (1x for n = 0, 2x for n >= 1)
    missing = []
    for q in qs:
        fq = [p for p in fem_pts if p[0] == q]
        for fam, (n, _) in FAM.items():
            for fe in exact(q, fam):
                if fe > F_MAX * 0.999 or fe < 1e-3:
                    continue
                hits = [p for p in fq if p[2] == fam and abs(p[1] - fe) / fe < 1e-3]
                if len(hits) < (1 if n == 0 else 2):
                    missing.append((q, fam, fe, len(hits)))

    P(f"#### 1. Dispersion, q = {qs[0]} ... {qs[-1]} /um ({len(qs)} points), all modes below {F_MAX} GHz")
    P("")
    P(f"P2 Lagrange, h = 0.05 um, quadratic geometry, {solver.num_dofs()} dofs; "
      f"{len(fem_pts)} FEM eigenpairs in {t_fem:.1f} s.")
    P("")
    P("| family | azimuthal order | FEM modes matched | max rel. error f | median rel. error f | max abs(v_g error) / c_T |")
    P("|---|---|---|---|---|---|")
    for fam, (n, _) in FAM.items():
        e = np.array(err[fam])
        v = np.array(vg_err[fam])
        if e.size == 0:
            continue
        P(f"| {fam} | {n} | {e.size} | {e.max():.2e} | {np.median(e):.2e} | "
          f"{(np.nanmax(v) if v.size else float('nan')):.2e} |")
    P("")
    P("Worst case per family (q, f_FEM, f_exact, azimuthal order): " + "; ".join(
        f"{k} q={w[1][0]} {w[1][1]:.5f}/{w[1][2]:.5f} n={w[1][3]:.3f}" for k, w in worst.items() if w[1]))
    P("")
    P(f"Unclassified FEM modes (azimuthal order not an integer): {len(unmatched)}. "
      f"Exact roots below {F_MAX} GHz without a FEM partner (rel. 1e-3; both members of each n >= 1 pair): "
      f"{len(missing)}.")
    if unmatched:
        P("")
        P("Unclassified: " + ", ".join(f"q={u[0]} f={u[1]:.4f} n~{u[3]:.2f}" for u in unmatched[:10]))
    if missing:
        P("")
        P("Missing: " + ", ".join(f"q={m[0]} {m[1]} f={m[2]:.4f} (found {m[3]})" for m in missing[:10]))
    P("")
    lo = [p for p in fem_pts if p[0] == qs[0]]
    fl = [p[1] for p in lo if p[2] == "L"][0]
    ff = [p[1] for p in lo if p[2] == "F"][0]
    q0 = qs[0] * 1e6
    P(f"Long-wave limits at q = {qs[0]} /um: L(0,1) phase velocity {2 * np.pi * fl * 1e9 / q0:.1f} m/s "
      f"(thin rod sqrt(E/rho) = {MAT.c_bar:.1f}); F(1,1) {ff:.5f} GHz vs Euler-Bernoulli "
      f"{MAT.c_bar * (A * 1e-6 / 2) * q0 ** 2 / 2 / np.pi / 1e9:.5f} GHz (Euler-Bernoulli omits rotary inertia and "
      f"shear, an O((q a)^2) correction at q a = {q0 * A * 1e-6:.3f}; the exact root agrees with the FEM).")
    P("")

    # ---------------------------------------------------------------- 3. convergence
    P("#### 2. Mesh size and element degree (first 8 distinct modes; max rel. error over them)")
    P("")
    P("| q (1/um) | degree | h (um) | dofs | max rel. error | time (s) |")
    P("|---|---|---|---|---|---|")
    for q in (4.0, 11.0):
        for deg in (1, 2, 3):
            for h in (0.1, 0.05, 0.025):
                ts = time.time()
                s = build_elastic_problem(cfg(h=h, degree=deg))
                ms = s.solve_wavenumber(q, 14)
                es = []
                for md in ms:
                    p = s.mode_properties(md)
                    if p["family"] in FAM and len(exact(q, p["family"])):
                        ex = exact(q, p["family"])
                        es.append(abs(p["frequency_GHz"] - ex[np.argmin(abs(ex - p["frequency_GHz"]))]) / p["frequency_GHz"])
                P(f"| {q} | {deg} | {h} | {s.num_dofs()} | {max(es):.2e} | {time.time() - ts:.1f} |")
    P("")
    P("Geometry is quadratic (gmsh order 2) throughout. The torsional T(0,1) branch, u_theta = r, is exactly "
      "representable, so its error is at round-off level.")

    # ---------------------------------------------------------------- plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    colors = {"L": "C0", "T": "C3", "F": "C2", "n2": "C1", "n3": "C4", "n4": "C5", "n5": "C6", "n6": "C7", "n7": "C8",
              "n8": "C9"}
    qd = np.linspace(0.05, 12.0, 240)
    for fam, (n, _) in FAM.items():
        if n > 4:
            continue  # keep the plot readable: n <= 4 drawn, all orders compared in the table
        br = [exact(q, fam) for q in qd]
        kmax = max(len(b) for b in br)
        for k in range(kmax):
            fk = np.array([b[k] if len(b) > k else np.nan for b in br])
            fk[fk > F_MAX] = np.nan
            ax[0].plot(qd, fk, "-", color=colors[fam], lw=1, label=f"{fam} exact" if k == 0 else None)
    for fam in FAM:
        if FAM[fam][0] > 4:
            continue
        pts = np.array([(p[0], p[1]) for p in fem_pts if p[2] == fam])
        if len(pts):
            ax[0].plot(pts[:, 0], pts[:, 1], "o", ms=3.5, mfc="none", color=colors[fam], label=f"{fam} FEM")
    ax[0].plot(qd, MAT.c_shear * qd * 1e6 / 2 / np.pi / 1e9, "k:", lw=0.8)
    ax[0].plot(qd, MAT.c_long * qd * 1e6 / 2 / np.pi / 1e9, "k--", lw=0.8)
    ax[0].set_xlim(0, 12)
    ax[0].set_ylim(0, F_MAX)
    ax[0].set_xlabel("axial wavenumber q (1/um)")
    ax[0].set_ylabel("frequency (GHz)")
    ax[0].set_title("1 um silica rod: FEM (circles) vs Pochhammer-Chree (lines), n <= 4")
    ax[0].legend(fontsize=7, ncol=2, loc="upper left")
    for fam in FAM:
        pts = []
        for q, f, fm, nest, vg in fem_pts:
            if fm == fam:
                ex = exact(q, fam)
                pts.append((q, abs(f - ex[np.argmin(abs(ex - f))]) / f))
        if pts:
            pts = np.array(pts)
            ax[1].semilogy(pts[:, 0], np.maximum(pts[:, 1], 1e-16), "o", ms=3, color=colors[fam], label=fam)
    ax[1].set_xlabel("q (1/um)")
    ax[1].set_ylabel("|f_FEM - f_exact| / f_exact")
    ax[1].set_title("relative frequency error (P2, h = 0.05 um)")
    ax[1].legend(fontsize=8)
    ax[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "silica_rod_acoustic.png"), dpi=130)

    txt = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "silica_rod_acoustic_results.md"), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
