"""Acoustic PML benchmark: leaky modes of an anti-resonant silica capillary in a faster solid.

A thin silica ring (SiO2_2013_Laude, v_s = 3751 m/s, v_l = 5950 m/s; inner radius a = 5 um,
thickness t) is embedded in Si3N4 (Si3N4_2014_Wolff, isotropic, v_s = 6090 m/s, v_l = 10846 m/s),
which also fills the core.  Core-guided modes travel faster than the shear waves of the cladding,
so they leak through the slow wall, which confines them by anti-resonant reflection: the elastic
analogue of the air-core mode of an anti-resonant fibre (validation/capillary_pml.py).

Reference: the exact leaky modes of the three-layer cylinder (capivarax.elastic_layers: J in the
core, J/Y in the ring, outgoing H^(1) in the unbounded cladding), at real q with complex Omega.
FEM: circular (or rectangular) PML, complex Omega at real q.  Matching is by azimuthal order and
nearest complex frequency.

    python validation/capillary_acoustic_pml.py [--quick]

writes validation/capillary_acoustic_pml.png and prints the tables of
validation/acoustic_anisotropy_pml_results.md.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from capivarax.elastic import ElasticModeSolver, ElasticSettings
from capivarax.elastic_layers import Layer, find_mode
from capivarax.geometry import Geometry, build_mesh
from capivarax.materials import load_library

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = load_library(["builtin", "numbat"])
CORE, WALL = "Si3N4_2014_Wolff", "SiO2_2013_Laude"
A, Q = 5.0, 4.0  # um, 1/um
TWO_PI = 2 * np.pi


def layers(t: float) -> list[Layer]:
    n, s = LIB[CORE], LIB[WALL]
    return [Layer(np.asarray(n.stiffness), n.density, A * 1e-6),
            Layer(np.asarray(s.stiffness), s.density, (A + t) * 1e-6),
            Layer(np.asarray(n.stiffness), n.density, None)]


def exact(guess_GHz: complex, n: int, t: float, q: float = Q) -> complex:
    """Exact complex frequency (GHz) of the n-family leaky mode near ``guess_GHz``."""
    return find_mode(TWO_PI * guess_GHz * 1e9, q * 1e6, n, layers(t)) / TWO_PI / 1e9


# starting points at t = 0.3 um (from a scan of the characteristic determinant)
MODES = {"F (n=1)": (1, 3.914412545 - 0.001875j), "T (n=0)": (0, 3.949369092 - 0.01233j),
         "L (n=0)": (0, 3.982572219 - 0.001677j), "n=2": (2, 3.968780006 - 0.006405j)}


def fem(t: float, target_GHz: float, shape: str = "circular", h: float = 0.4, h_ring: float = 0.08, degree: int = 2,
        gap: float = 2.0, d: float = 4.0, k_transverse=None, num_modes: int = 30):
    R = A + t + gap + d
    dom = ({"shape": "circle", "center": [0, 0], "radius": R} if shape == "circular"
           else {"shape": "rectangle", "center": [0, 0], "width": 2 * R, "height": 2 * R})
    pml = {"shape": shape, "thickness": d}
    if k_transverse is not None:
        pml["k_transverse"] = k_transverse
    g = Geometry.from_dict({
        "domain": {**dom, "material": CORE},
        "regions": [{"name": "ring", "shape": "circle", "center": [0, 0], "radius": A + t, "material": WALL,
                     "mesh_size": h_ring, "edge_mesh_size": h_ring, "edge_distance": 1.0},
                    {"name": "core", "shape": "circle", "center": [0, 0], "radius": A, "material": CORE}],
        "pml": pml, "mesh": {"size": h, "order": 2}})
    t0 = time.time()
    s = ElasticModeSolver(build_mesh(g), LIB, ElasticSettings(degree=degree, frequency_target_GHz=target_GHz))
    modes = s.solve_wavenumber(Q, num_modes)
    props = [s.mode_properties(m) for m in modes]
    return s, modes, props, time.time() - t0


def match(modes, props, n: int, ref: complex):
    cand = [(m, p) for m, p in zip(modes, props) if abs(p["azimuthal_order"] - n) < 0.2]
    if not cand:
        return complex("nan"), {"loss_dB_per_cm": float("nan"), "group_velocity_m_per_s": float("nan")}
    m, p = min(cand, key=lambda mp: abs(mp[0].omega_complex / TWO_PI / 1e9 - ref))
    return complex(m.omega_complex) / TWO_PI / 1e9, p


def errors(f: complex, ref: complex) -> tuple[float, float]:
    return abs(f.real - ref.real) / ref.real, abs(f.imag - ref.imag) / abs(ref.imag)


def main(quick: bool = False):
    t = 0.3
    ref = {k: exact(g, n, t) for k, (n, g) in MODES.items()}
    print(f"## Exact leaky modes, a = {A} um, t = {t} um, q = {Q}/um\n")
    print("| mode | f (GHz) | Im f (GHz) | Q | loss (dB/cm) |")
    print("|---|---|---|---|---|")
    vg = {}
    for k, (n, _) in MODES.items():
        r = ref[k]
        # group velocity of the exact mode, d Re Omega / dq by central differences in q
        dq = 1e-4
        fp = exact(r, n, t, Q + dq)
        fm = exact(r, n, t, Q - dq)
        vg[k] = ((fp - fm) / (2 * dq * 1e6) * TWO_PI * 1e9).real
        alpha = -TWO_PI * r.imag * 1e9 / vg[k]
        print(f"| {k} | {r.real:.9f} | {r.imag:.6e} | {r.real / (-2 * r.imag):.0f} | {20 / np.log(10) * alpha / 100:.2f} |")

    configs = [("circular PML, P2", dict()), ("circular PML, P3", dict(degree=3)),
               ("rectangular PML, P2", dict(shape="rectangular")),
               ("circular, P2, PML 2 um", dict(d=2.0)),
               ("circular, P2, k_t = Omega/v_s (normal incidence)", dict(k_transverse="naive"))]
    if quick:
        configs = configs[:1]
    print("\n## FEM vs exact at t = 0.3 um (relative errors of Re f and Im f)\n")
    print("| configuration | dofs | time (s) | " + " | ".join(f"{k} Re / Im" for k in MODES) + " | loss F (dB/cm) FEM / exact |")
    print("|---|---|---|" + "---|" * (len(MODES) + 1))
    table = {}
    for name, kw in configs:
        kw = dict(kw)
        if kw.get("k_transverse") == "naive":
            kw["k_transverse"] = TWO_PI * 3.95e9 / 6089.5 * 1e-6  # Omega_target / v_s (1/um)
        s, modes, props, dt = fem(t, 3.95, **kw)
        row = []
        for k, (n, _) in MODES.items():
            f, p = match(modes, props, n, ref[k])
            row.append(errors(f, ref[k]))
            if k.startswith("F"):
                lossF = p["loss_dB_per_cm"]
                vgF = p["group_velocity_m_per_s"]
        table[name] = row
        alphaF = -TWO_PI * ref["F (n=1)"].imag * 1e9 / vg["F (n=1)"]
        print(f"| {name} | {s.num_dofs()} | {dt:.0f} | " + " | ".join(f"{a:.1e} / {b:.1e}" for a, b in row)
              + f" | {lossF:.3f} / {20 / np.log(10) * alphaF / 100:.3f} (v_g {vgF:.1f} / {vg['F (n=1)']:.1f} m/s) |")

    # anti-resonance: quality factor against the wall thickness (exact curve, FEM points)
    ts = np.round(np.arange(0.05, 0.62, 0.01), 3)
    curves = {}
    for k in ("F (n=1)", "L (n=0)"):
        n, g = MODES[k]
        w, vals = ref[k], {}
        for tt in ts[ts >= t]:
            w = exact(w, n, tt)
            vals[tt] = w
        w = ref[k]
        for tt in ts[ts < t][::-1]:
            w = exact(w, n, tt)
            vals[tt] = w
        curves[k] = np.array([vals[tt] for tt in ts])
    t_fem = [0.15, 0.45] if quick else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    pts = {k: [] for k in curves}
    print("\n## Quality factor against wall thickness (FEM circular PML P2 vs exact)\n")
    print("| t (um) | " + " | ".join(f"{k}: Q FEM / exact, Re err" for k in curves) + " |")
    print("|---|" + "---|" * len(curves))
    for tt in t_fem:
        refs = {k: curves[k][np.argmin(abs(ts - tt))] for k in curves}
        s, modes, props, dt = fem(tt, float(np.mean([r.real for r in refs.values()])), num_modes=30)
        cells = []
        for k, r in refs.items():
            f, p = match(modes, props, MODES[k][0], r)
            pts[k].append((tt, f))
            cells.append(f"{f.real / (-2 * f.imag):.0f} / {r.real / (-2 * r.imag):.0f}, {abs(f.real - r.real) / r.real:.1e}")
        print(f"| {tt} | " + " | ".join(cells) + " |")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cols = {"F (n=1)": "C0", "L (n=0)": "C3"}
    for k, c in curves.items():
        ax[0].semilogy(ts, c.real / (-2 * c.imag), color=cols[k], label=f"{k} exact")
        if pts[k]:
            tt, ff = zip(*pts[k])
            ff = np.array(ff)
            ax[0].semilogy(tt, ff.real / (-2 * ff.imag), "o", mfc="none", color=cols[k], label=f"{k} FEM + PML")
    ax[0].set_xlabel("silica wall thickness t (um)")
    ax[0].set_ylabel("quality factor Re f / (-2 Im f)")
    ax[0].set_title(f"anti-resonant capillary, a = {A} um, q = {Q}/um")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    names = list(table)
    x = np.arange(len(MODES))
    w = 0.8 / max(len(names), 1)
    for i, nm in enumerate(names):
        ax[1].bar(x + i * w, [r[1] for r in table[nm]], w, label=nm)
    ax[1].set_yscale("log")
    ax[1].set_xticks(x + 0.4 - w / 2)
    ax[1].set_xticklabels(list(MODES))
    ax[1].set_ylabel("relative error of Im f (t = 0.3 um)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join(HERE, "capillary_acoustic_pml.png")
    fig.savefig(out, dpi=130)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
