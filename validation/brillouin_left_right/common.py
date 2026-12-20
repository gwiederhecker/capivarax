"""Shared pieces of the Brillouin loss / leaky-mode comparison (cases 1-3 in this folder).

Three ways of getting the gain spectrum G(f) from one optical force and one acoustic operator:

* ``lorentzian``  energy-normalised overlap |a_m|^2 / int rho |u_m|^2 with a Lorentzian of the mode's
                  total Q (the formula capivarax had before; exact for a Hermitian problem with a
                  uniform loss tangent, up to O(1/Q) in the line shape);
* ``modal``       left/right (bi-orthogonal) expansion: complex residue conj(a_m) a~_m / (y_m^T M u_m)
                  with y_m the mode at -q (Treyssede and Laguerre, JASA 133, 3827 (2013), transposed to
                  fixed wavenumber), complex eigenvalues in the denominators;
* ``driven``      the driven acoustic problem solved at every frequency (no modes, no normalisation):
                  the reference.
"""

from __future__ import annotations

import json
import time

import numpy as np

from capivarax.materials.library import load_library


def materials() -> dict:
    """Inline materials for the LiNbO3 cases: optics from the built-in library (Zelmon Sellmeier, SiO2),
    elastic / photoelastic / viscosity tensors from the NumBAT data files shipped with capivarax."""
    lib = load_library(["builtin", "numbat"])
    ln_o, ln_a = lib["LiNbO3"].to_dict(), lib["LiNbO3aniso_2021_Steel"].to_dict()
    si_o, si_a = lib["SiO2"].to_dict(), lib["SiO2_2013_Laude"].to_dict()
    return {
        "LN": {"crystal_class": ln_o.get("crystal_class"), "optical": ln_o["optical"], "acoustic": ln_a["acoustic"]},
        "Silica": {"crystal_class": "isotropic", "optical": si_o["optical"], "acoustic": si_a["acoustic"]},
    }


def compare(b, res, f_lo: float, f_hi: float, points: int = 121, label: str = "", fields: bool = False,
            lines: bool = True) -> dict:
    """Spectra on the driven grid (uniform, plus clusters on the lines unless ``lines=False``: a band
    of overlapping leaky lines needs no clusters) and summary numbers."""
    an = res["analysis"]
    f = b.driven_grid(res, f_lo, f_hi, points) if lines else np.linspace(f_lo, f_hi, points)
    gh = np.nan_to_num(np.real(an["gain_complex_per_W_per_m"]))
    k = int(np.argmax(gh))
    t0 = time.time()
    d = b.driven(f, res, fields_at=[an["frequency_GHz"][k]] if fields else None)
    t_driven = time.time() - t0
    G_d = d["gain_per_W_per_m"]
    G_m = b.modal_spectrum(f, res)
    G_l = b.spectrum(f, res["couplings"])
    ip = int(np.argmax(G_d))

    def rel(G):
        return float(np.abs(G - G_d).max() / G_d.max())

    c = res["couplings"][[c["acoustic_mode"] for c in res["couplings"]].index(an["index"][k])]
    out = {
        "label": label,
        "q_per_um": res["q"],
        "num_acoustic_modes": len(an["index"]),
        "left_vectors": an["left_vectors"],
        "gram_offdiagonal_max": an["gram_offdiagonal_max"],
        "unpaired_modes": an["unpaired"],
        "driven_points": int(len(f)), "driven_seconds": t_driven,
        "strongest_mode": {
            "acoustic_mode": int(an["index"][k]),
            "frequency_GHz": float(an["frequency_GHz"][k]),
            "linewidth_MHz": float(an["linewidth_MHz"][k]),
            "quality_factor": float(an["quality_factor"][k]),
            "gain_peak_lorentzian_per_W_per_m": c["gain_peak_per_W_per_m"],
            "gain_biorthogonal_per_W_per_m": c["gain_biorthogonal_per_W_per_m"],
            "residue_ratio": c["residue_ratio"],
            "fano_asymmetry": c["fano_asymmetry"],
        },
        "driven_peak": {"frequency_GHz": float(f[ip]), "gain_per_W_per_m": float(G_d[ip])},
        "modal_at_driven_peak_per_W_per_m": float(G_m[ip]),
        "lorentzian_at_driven_peak_per_W_per_m": float(G_l[ip]),
        "max_abs_difference_over_driven_peak": {"modal": rel(G_m), "lorentzian": rel(G_l)},
    }
    return {"summary": out, "f": f, "driven": G_d, "modal": G_m, "lorentzian": G_l, "fields": d["fields"], "k": k}


def plot(cmp: dict, path: str, title: str, zoom: tuple[float, float] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f, Gd, Gm, Gl = cmp["f"], cmp["driven"], cmp["modal"], cmp["lorentzian"]
    fig, axes = plt.subplots(2, 2 if zoom else 1, figsize=(11 if zoom else 6.5, 6.2), sharex="col",
                             gridspec_kw={"height_ratios": [3, 1.4]}, squeeze=False)
    spans = [(f.min(), f.max())] + ([zoom] if zoom else [])
    for j, (lo, hi) in enumerate(spans):
        m = (f >= lo) & (f <= hi)
        ax, ax2 = axes[0, j], axes[1, j]
        ax.plot(f[m], Gl[m], "-", color="#9aa0a6", lw=1.6, label="Lorentzian, energy norm")
        ax.plot(f[m], Gm[m], "-", color="#1a73e8", lw=1.6, label="modal, left/right")
        ax.plot(f[m], Gd[m], "o", color="#202124", ms=2.6, label="driven problem")
        ax.set_ylabel("G (1/(W m))")
        ax.grid(alpha=0.25)
        if j == 0:
            ax.legend(frameon=False, fontsize=9)
        ax2.plot(f[m], (Gl[m] - Gd[m]) / Gd.max(), "-", color="#9aa0a6", lw=1.4)
        ax2.plot(f[m], (Gm[m] - Gd[m]) / Gd.max(), "-", color="#1a73e8", lw=1.4)
        ax2.axhline(0, color="#202124", lw=0.6)
        ax2.set_ylabel("(G - G_driven) / max G_driven")
        ax2.set_xlabel("frequency (GHz)")
        ax2.grid(alpha=0.25)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save(summary: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, default=float)


def report(s: dict) -> None:
    m = s["strongest_mode"]
    print(f"== {s['label']}")
    print(f"   q = {s['q_per_um']:.5f} 1/um, {s['num_acoustic_modes']} acoustic modes, left vectors: {s['left_vectors']}")
    print(f"   strongest mode {m['acoustic_mode']}: f = {m['frequency_GHz']:.5f} GHz, linewidth {m['linewidth_MHz']:.3f} MHz, "
          f"Q = {m['quality_factor']:.1f}")
    print(f"   peak gain  Lorentzian/energy norm {m['gain_peak_lorentzian_per_W_per_m']:.5g}   "
          f"left/right {m['gain_biorthogonal_per_W_per_m'][0]:.5g} (+ {m['gain_biorthogonal_per_W_per_m'][1]:.3g} i)   "
          f"driven {s['driven_peak']['gain_per_W_per_m']:.5g} 1/(W m) at {s['driven_peak']['frequency_GHz']:.5f} GHz")
    print(f"   residue ratio {m['residue_ratio']}, max |dG|/G_peak: modal {s['max_abs_difference_over_driven_peak']['modal']:.2e}, "
          f"Lorentzian {s['max_abs_difference_over_driven_peak']['lorentzian']:.2e}")
