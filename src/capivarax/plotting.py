"""Quick-look plots of sampled mode fields (``fields_*.npz`` written by the runner)."""

from __future__ import annotations

import numpy as np


def plot_mode(npz_path: str, out_png: str | None = None, title: str = ""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(npz_path)
    x, y = d["x"], d["y"]
    ext = [x[0], x[-1], y[0], y[-1]]
    if "Ephi" in d.files:  # cylindrical components (r, phi, z): S_phi = 0.5 Re(E_z H_r* - E_r H_z*)
        comps = [("|Er|", np.abs(d["Er"])), ("|Ephi|", np.abs(d["Ephi"])), ("|Ez|", np.abs(d["Ez"])),
                 ("Sphi", 0.5 * np.real(d["Ez"] * np.conj(d["Hr"]) - d["Er"] * np.conj(d["Hz"])))]
    else:
        comps = [("|Ex|", np.abs(d["Ex"])), ("|Ey|", np.abs(d["Ey"])), ("|Ez|", np.abs(d["Ez"])),
                 ("Sz", 0.5 * np.real(d["Ex"] * np.conj(d["Hy"]) - d["Ey"] * np.conj(d["Hx"])))]
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6), constrained_layout=True)
    tags = d["region_tag"]
    for ax, (lab, f) in zip(axs, comps):
        im = ax.imshow(f, origin="lower", extent=ext, cmap="inferno", aspect="equal")
        ax.contour(x, y, tags, levels=np.unique(tags)[:-1] + 0.5, colors="w", linewidths=0.5)
        ax.set_title(lab)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(title)
    if out_png:
        fig.savefig(out_png, dpi=110)
    return fig
