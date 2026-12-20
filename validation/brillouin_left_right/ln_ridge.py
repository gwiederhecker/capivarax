"""Thin-film LiNbO3 ridge with a 200 nm residual slab on a silica substrate, acoustic PML on the
sides and below: geometry and driver of cases 2 (z-cut) and 3 (x-cut, rotated).

The ridge guides light but not sound: silica is acoustically slower than LiNbO3, and the slab carries
sound sideways, so every acoustic mode phase-matched to backward SBS radiates.  ``geometry.pml`` acts
on the acoustic problem only (the optical modes are guided), and the loss is radiation (PML) plus the
viscosity tensors of both materials.
"""

from __future__ import annotations

import os
import time

import numpy as np

from capivarax.builder import Model, box, ridge

from common import compare, materials, plot, report, save

FILM = 0.6          # um, LiNbO3 film thickness
SLAB = 0.2          # um, residual slab after the etch
WIDTH = 1.0         # um, ridge top width
SIDEWALL = 70.0     # degrees
HALF_WIDTH = 2.5    # um, physical half-width of the acoustic domain (to the inner edge of the PML)
DEPTH = 1.5         # um, physical substrate depth

HERE = os.path.dirname(os.path.abspath(__file__))


def model(name: str, orientation, h_solid: float = 0.07, h_core: float = 0.05, pml: float = 1.0, pad: float = 0.0,
          degree: int = 2, half_width: float = HALF_WIDTH, depth: float = DEPTH) -> Model:
    """``h_solid``: element size in the silica and the slab (the radiated shear waves have a
    transverse wavelength of about 0.3 um at 16 GHz); ``h_core``: in the ridge and slab.
    ``pad`` enlarges the physical domain and ``pml`` is the layer thickness (PML check)."""
    m = Model(name)
    mats = materials()
    m.define_material("LN", mats["LN"])
    m.define_material("Silica", mats["Silica"])
    xw, yb = half_width + pad + pml, -(depth + pad + pml)
    m.domain(box(-xw, yb, xw, 1.3), "Air")
    m.layer("substrate", yb, 0.0, "Silica", mesh_size=h_solid)
    m.layer("slab", 0.0, SLAB, "LN", orientation=orientation, mesh_size=h_core)
    m.add("ridge", ridge(WIDTH, FILM - SLAB, SIDEWALL, base_y=SLAB), "LN", orientation=orientation, mesh_size=h_core)
    # acoustic PML (physics: brillouin applies geometry.pml to the elastic problem only); the top is air (void)
    m.pml(pml, sides=["left", "right", "bottom"], order=2, reflection=1e-8)
    m.mesh(size=0.25)
    m.set(physics="brillouin", wavelength=1.55,
          solver={"num_modes": 2, "element": {"family": "N1curl", "degree": 2}},
          acoustic_solver={"num_modes": 60, "element": {"degree": degree}, "frequency_target_GHz": 9.0},
          brillouin={"scattering": "backward", "pump_mode": 0, "stokes_mode": 0,
                     "mechanical_q": None, "viscosity": True, "driven": True})
    return m


def top_modes(res, n: int = 6) -> list[dict]:
    an = res["analysis"]
    order = np.argsort(-np.nan_to_num(np.abs(an["gain_complex_per_W_per_m"])))[:n]
    out = []
    for k in order:
        c = res["couplings"][[c["acoustic_mode"] for c in res["couplings"]].index(an["index"][k])]
        out.append({"acoustic_mode": c["acoustic_mode"], "frequency_GHz": c["frequency_GHz"],
                    "frequency_imag_GHz": c["frequency_imag_GHz"], "quality_factor": c["mechanical_q_total"],
                    "pml_energy_fraction": res["acoustic"][k].properties.get("pml_energy_fraction"),
                    "gain_peak_lorentzian_per_W_per_m": c["gain_peak_per_W_per_m"],
                    "gain_biorthogonal_per_W_per_m": c["gain_biorthogonal_per_W_per_m"],
                    "residue_ratio": c["residue_ratio"], "fano_asymmetry": c["fano_asymmetry"]})
    return out


def run_case(tag: str, title: str, orientation, windows: list[dict], scan=(4.0, 22.0, 91), check: bool = True,
             **mesh) -> dict:
    """``windows``: ``{"name", "target_GHz", "num_modes", "f": (lo, hi), "points", "lines"}``: one acoustic
    eigen-solve (modes nearest the target; the PML strength follows the target) and one comparison each."""
    t0 = time.time()
    m = model(title, orientation, **mesh)
    for w in m.check():
        print("warning:", w)
    m.plot(os.path.join(HERE, f"{tag}_geometry.png"))
    m.save(os.path.join(HERE, f"{tag}.yaml"))  # the same problem for `capivarax run`
    b = m.brillouin()
    out = {"title": title, "orientation": orientation, "mesh": b.acoustic.info(), "windows": {}}
    print(b.acoustic)
    first = None
    for w in windows:
        res = b.run(frequency_target_GHz=w["target_GHz"], num_acoustic=w["num_modes"])
        first = first or res
        if "optical" not in out:
            out["optical"] = {"pump_neff": float(res["pump"].neff.real), "te_fraction": float(res["pump"].properties["te_fraction"]),
                              "q_per_um": float(res["q"]),
                              "stokes": "z-mirror image" if b.optical.solver.z_mirror_symmetric(1.55) else "backward eigenproblem"}
        lo, hi = w["f"]
        c = compare(b, res, lo, hi, w.get("points", 61), f"{title}: {w['name']}", lines=w.get("lines", True))
        report(c["summary"])
        s = c["summary"]
        an = res["analysis"]
        s["mode_window_GHz"] = [float(an["frequency_GHz"].min()), float(an["frequency_GHz"].max())]
        s["top_modes"] = top_modes(res)
        s["spectrum"] = {"frequency_GHz": c["f"].tolist(), "driven": c["driven"].tolist(), "modal": c["modal"].tolist(),
                         "lorentzian": c["lorentzian"].tolist()}
        out["windows"][w["name"]] = s
        plot(c, os.path.join(HERE, f"{tag}_{w['name']}.png"), f"{title}\n{w['name']}: {w['num_modes']} modes near {w['target_GHz']} GHz")
        w["_res"] = res
        print(f"   [{time.time() - t0:.0f} s]")
    # overview: the driven problem over the whole band (PML strength of the last window's target)
    if scan:
        f = np.linspace(*scan)
        d = b.driven(f, windows[-1]["_res"])
        out["scan"] = {"frequency_GHz": f.tolist(), "driven": d["gain_per_W_per_m"].tolist(), "pml_target_GHz": windows[-1]["target_GHz"]}
        _plot_scan(out, os.path.join(HERE, f"{tag}_scan.png"), title)
        print(f"   scan done [{time.time() - t0:.0f} s]")
    # PML / truncation check: thicker layer and larger physical domain (new mesh), driven problem at the same
    # frequencies; the modal numbers of the first window show which normalisation depends on the truncation
    if check:
        m2 = model(title + " (PML check)", orientation, pml=1.5, pad=0.75, **mesh)
        b2 = m2.brillouin()
        out["pml_check"] = {"pml_um": 1.5, "pad_um": 0.75, "mesh": b2.acoustic.info(), "windows": {}}
        for i, w in enumerate(windows):
            res2 = b2.run(frequency_target_GHz=w["target_GHz"], num_acoustic=w["num_modes"] if i == 0 else 6)
            fw = np.array(out["windows"][w["name"]]["spectrum"]["frequency_GHz"])
            Gd = np.array(out["windows"][w["name"]]["spectrum"]["driven"])
            sel = np.unique(np.linspace(0, len(fw) - 1, 25).astype(int))
            sel = np.unique(np.append(sel, int(np.argmax(Gd))))
            d2 = b2.driven(fw[sel], res2)["gain_per_W_per_m"]
            rec = {"frequency_GHz": fw[sel].tolist(), "driven": d2.tolist(),
                   "max_abs_difference_over_peak": float(np.abs(d2 - Gd[sel]).max() / Gd.max())}
            if i == 0:
                rec["top_modes"] = top_modes(res2, 3)
            out["pml_check"]["windows"][w["name"]] = rec
            print(f"   PML check {w['name']}: driven changes by {rec['max_abs_difference_over_peak']:.2e} of the peak")
    for w in windows:
        w.pop("_res", None)
    out["elapsed_s"] = time.time() - t0
    save(out, os.path.join(HERE, f"{tag}.json"))
    return out


def _plot_scan(out: dict, path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.semilogy(out["scan"]["frequency_GHz"], out["scan"]["driven"], "-", color="#202124", lw=1.2, label="driven problem (coarse scan)")
    for name, s in out["windows"].items():
        sp = s["spectrum"]
        ax.semilogy(sp["frequency_GHz"], sp["modal"], "-", color="#1a73e8", lw=1.4, label="modal, left/right" if name == list(out["windows"])[0] else None)
        ax.semilogy(sp["frequency_GHz"], sp["lorentzian"], "-", color="#9aa0a6", lw=1.4, label="Lorentzian, energy norm" if name == list(out["windows"])[0] else None)
        ax.semilogy(sp["frequency_GHz"], sp["driven"], ".", color="#202124", ms=3)
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel("G (1/(W m))")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
