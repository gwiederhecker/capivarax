"""Anisotropic elastic solver benchmarks against independent references.

1. Hexagonal CdS rod (CdS_1973_Auld, c-axis along the rod axis, radius 0.5 um, free surface): exact
   modes of a transversely isotropic cylinder (capivarax.elastic_layers, Mirsky's partial waves:
   two coupled quasi-P/quasi-SV waves + one SH wave per azimuthal order).  Every FEM mode below
   the cutoff is matched by azimuthal order to the nearest exact root.
2. Cubic silicon rods (Si_2016_Smith: c11 165.6, c12 63.9, c44 79.5 GPa) along [100], [110] and
   [111]: in the long-wave limit the extensional mode travels at sqrt(E/rho) with Young's modulus
   along the axis 1/E = s11 - 2 (s11 - s12 - s44/2)(l^2 m^2 + m^2 n^2 + n^2 l^2) (s = C^-1, the
   classical compliance formula; independent of the Bond-matrix rotation used by the solver).  The
   [110] and [111] rods are anisotropic in the lab frame in the most general way the solver sees
   (C_lab full, with extension-twist coupling in [111]).  v(q)^2 is extrapolated to q -> 0 from two
   small q (Richardson, error O(q^4 a^4)).

    python validation/anisotropic_rod_acoustic.py

writes validation/anisotropic_rod_acoustic.png and prints the tables of
validation/acoustic_anisotropy_pml_results.md.
"""

from __future__ import annotations

import os

import numpy as np

from capivarax.elastic import ElasticModeSolver, ElasticSettings
from capivarax.elastic_layers import Layer, find_mode
from capivarax.geometry import Geometry, build_mesh
from capivarax.materials import load_library
from capivarax.rotations import axis_angle

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = load_library(["builtin", "numbat"])
A = 0.5  # um


def rod(material: str, h: float, degree: int, orientation=None) -> ElasticModeSolver:
    r = {"name": "rod", "shape": "circle", "center": [0, 0], "radius": A, "material": material}
    if orientation is not None:
        r["orientation"] = orientation
    g = Geometry.from_dict({"domain": {"shape": "rectangle", "width": 1.2, "height": 1.2, "material": "Vacuum"},
                            "regions": [r], "mesh": {"size": h, "order": 2}})
    return ElasticModeSolver(build_mesh(g), LIB, ElasticSettings(degree=degree))


def cds_table(q_values, h=0.05, degree=2, num_modes=14):
    m = LIB["CdS_1973_Auld"]
    lay = [Layer(np.asarray(m.stiffness), m.density, A * 1e-6)]
    s = rod("CdS_1973_Auld", h, degree)
    out = []
    for q in q_values:
        for md in s.solve_wavenumber(q, num_modes):
            p = s.mode_properties(md)
            n = int(round(p["azimuthal_order"]))
            w = find_mode(md.omega, q * 1e6, n, lay).real
            out.append((q, n, p["family"], md.frequency_GHz, w / 2 / np.pi / 1e9))
    return s, out


def axis_to_z(d) -> dict:
    """Orientation putting crystal direction ``d`` along the lab z axis (R d = z)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    ax = np.cross(d, z)
    if np.linalg.norm(ax) < 1e-12:
        return {"axis_angle": {"axis": [0, 0, 1], "angle_deg": 0.0}}
    ang = np.degrees(np.arccos(np.clip(d @ z, -1, 1)))
    R = axis_angle(ax / np.linalg.norm(ax), ang)
    assert np.allclose(R @ d, z)
    return {"axis_angle": {"axis": (ax / np.linalg.norm(ax)).tolist(), "angle_deg": float(ang)}}


def young(C, d) -> float:
    S = np.linalg.inv(np.asarray(C, float))
    l, m, n = np.asarray(d, float) / np.linalg.norm(d)
    return 1.0 / (S[0, 0] - 2 * (S[0, 0] - S[0, 1] - 0.5 * S[3, 3]) * (l * l * m * m + m * m * n * n + n * n * l * l))


def extensional_velocity(s: ElasticModeSolver, q: float) -> float:
    modes = s.solve_wavenumber(q, 8)
    props = [s.mode_properties(m) for m in modes]
    i = int(np.argmax([p["axial_fraction"] for p in props]))
    return props[i]["phase_velocity_m_per_s"]


def main():
    print("## 1. Hexagonal CdS rod (c-axis = rod axis), a = 0.5 um, q = 6/um\n")
    print("| family | n | FEM P2 (GHz) | FEM P3 (GHz) | exact (GHz) | rel. err P2 | rel. err P3 |")
    print("|---|---|---|---|---|---|---|")
    _, t2 = cds_table([6.0], degree=2)
    _, t3 = cds_table([6.0], degree=3)
    for a, b in zip(t2, t3):
        print(f"| {a[2]} | {a[1]} | {a[3]:.9f} | {b[3]:.9f} | {b[4]:.9f} | {abs(a[3] - a[4]) / a[4]:.1e} | "
              f"{abs(b[3] - b[4]) / b[4]:.1e} |")
    qs = np.arange(1.0, 12.01, 1.0)
    _, disp = cds_table(qs, degree=3, num_modes=12)
    err = max(abs(r[3] - r[4]) / r[4] for r in disp)
    print(f"\nDispersion q = 1..12 /um, 12 modes each, P3: {len(disp)} modes, max relative error {err:.1e}")

    print("\n## 2. Silicon rods along [100], [110], [111]: long-wave extensional velocity vs Young's modulus\n")
    print("| axis | E (GPa), compliance formula | sqrt(E/rho) (m/s) | FEM v(q->0) (m/s) | rel. err |")
    print("|---|---|---|---|---|")
    si = LIB["Si_2016_Smith"]
    rows = []
    for d in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
        E = young(si.stiffness, d)
        v_ref = np.sqrt(E / si.density)
        s = rod("Si_2016_Smith", 0.08, 3, axis_to_z(d))
        q1, q2 = 0.1, 0.2
        v1, v2 = extensional_velocity(s, q1), extensional_velocity(s, q2)
        v0 = np.sqrt((q2**2 * v1**2 - q1**2 * v2**2) / (q2**2 - q1**2))
        rows.append((d, E, v_ref, v0))
        print(f"| [{''.join(map(str, d))}] | {E / 1e9:.3f} | {v_ref:.3f} | {v0:.3f} | {abs(v0 - v_ref) / v_ref:.1e} |")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    d = np.array([(r[0], r[1], r[3], r[4]) for r in disp])
    for n, c in zip(range(0, 5), ["C3", "C0", "C2", "C1", "C4"]):
        k = d[:, 1] == n
        ax[0].plot(d[k, 0], d[k, 3], "-", color=c, lw=0, marker=".", ms=10, alpha=0.35)
        ax[0].plot(d[k, 0], d[k, 2], "o", mfc="none", color=c, label=f"n = {n}")
    ax[0].set_xlabel("q (1/um)")
    ax[0].set_ylabel("frequency (GHz)")
    ax[0].set_title("CdS rod, c-axis on axis: FEM (o) vs exact (dots)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].semilogy(d[:, 0], np.abs(d[:, 2] - d[:, 3]) / d[:, 3], "o", mfc="none")
    ax[1].set_xlabel("q (1/um)")
    ax[1].set_ylabel("relative error (P3, h = 0.05 um)")
    ax[1].set_title("CdS rod: |f_FEM - f_exact| / f_exact")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(HERE, "anisotropic_rod_acoustic.png")
    fig.savefig(out, dpi=130)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
