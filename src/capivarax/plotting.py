"""Plots: quick look at sampled mode fields (``fields_*.npz``) and the live-API helpers (mesh, dofs,
matrix sparsity, FEM fields, sweeps).  matplotlib is imported only when a function is called."""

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


# ============================================================================ live-API helpers
# Used by capivarax.api (MeshData.plot, DofInfo.plot, Matrices.spy, mode.plot, SweepResult.plot).
# Each takes an optional matplotlib ``ax`` and ``path`` (save a PNG) and returns the axes; the
# backend is left alone (inline in Jupyter / VS Code) unless only a file is wanted.

def _axes(ax, path, figsize=(7, 5)):
    import matplotlib

    if ax is None and path is not None:
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    return ax


def _finish(ax, path, dpi=130):
    if path:
        ax.figure.savefig(path, dpi=dpi)
    return ax


def _aspect(points) -> tuple[float, float]:
    p = np.asarray(points)
    w, h = np.ptp(p[:, 0]) or 1.0, np.ptp(p[:, 1]) or 1.0
    return (7.5, max(2.5, min(9.0, 7.0 * h / w)) + 0.5)


def plot_mesh(mesh, ax=None, color_by: str | None = "region", path: str | None = None, edges: bool = True,
              lw: float = 0.25, legend: bool = True, title: str | None = None):
    """Triangles of a :class:`capivarax.api.MeshData` (or a ``mesh_arrays`` dict) coloured by
    ``"region"``, ``"material"``, ``"size"`` (longest edge, um), ``"quality"`` or ``None``."""
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    if isinstance(mesh, dict):  # builder.mesh_arrays() / capivarax mesh output
        pts, tri, tags = mesh["points"], mesh["triangles"], mesh["cell_tags"]
        regions = list(zip([str(s) for s in mesh["region_names"]], [int(t) for t in mesh["region_tags"]],
                           [str(s) for s in mesh["region_materials"]]))
        h = np.linalg.norm(pts[tri] - pts[np.roll(tri, -1, axis=1)], axis=2).max(axis=1)
        qual = None
    else:
        pts, tri, tags, regions = mesh.points, mesh.triangles, mesh.cell_tags, mesh.regions
        h = mesh.cell_sizes()
        qual = mesh.quality() if color_by == "quality" else None
    ax = _axes(ax, path, _aspect(pts))
    import matplotlib.pyplot as plt

    polys = np.asarray(pts)[np.asarray(tri)]
    pc = PolyCollection(polys, edgecolors="k" if edges else "face", linewidths=lw if edges else 0)
    handles = []
    if color_by in ("region", "material"):
        keys = [r[0] for r in regions] if color_by == "region" else list(dict.fromkeys(r[2] for r in regions))
        cmap = plt.get_cmap("tab10" if len(keys) <= 10 else "tab20")
        col = {k: cmap(i % cmap.N) for i, k in enumerate(keys)}
        by_tag = {t: col[n if color_by == "region" else m] for n, t, m in regions}
        pc.set_facecolor([by_tag.get(int(t), (0.8, 0.8, 0.8, 1)) for t in tags])
        counts = {n: int((np.asarray(tags) == t).sum()) for n, t, _ in regions}
        if color_by == "region":
            handles = [Patch(color=col[n], label=f"{n} ({m}, {counts[n]})") for n, t, m in regions]
        else:
            handles = [Patch(color=col[k], label=k) for k in keys]
    elif color_by in ("size", "quality"):
        vals = h if color_by == "size" else qual
        pc.set_array(np.asarray(vals))
        pc.set_cmap("viridis")
        ax.figure.colorbar(pc, ax=ax, shrink=0.85, label="longest edge (um)" if color_by == "size" else "quality")
    else:
        pc.set_facecolor("none")
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title(title if title is not None else f"{len(tri)} triangles, h {h.min():.3g}..{h.max():.3g} um")
    if legend and handles:
        ax.legend(handles=handles, fontsize=7, loc="upper right", framealpha=0.85)
    return _finish(ax, path)


def plot_dofs(dofs, mesh=None, ax=None, path: str | None = None, size: float = 4.0, which: str | None = None):
    """Dof positions (vertex, edge midpoint or cell centroid) coloured by subspace; constrained dofs
    (Dirichlet) drawn as black crosses.  ``which`` restricts to one subspace label."""
    ax = _axes(ax, path, _aspect(dofs.coords))
    import matplotlib.pyplot as plt

    if mesh is not None:
        plot_mesh(mesh, ax=ax, color_by=None, legend=False, lw=0.2, title="")
    cmap = plt.get_cmap("tab10")
    for k, lab in enumerate(dofs.labels):
        if which and lab != which:
            continue
        sel = dofs.space_index == k
        ax.scatter(*dofs.coords[sel & ~dofs.constrained].T, s=size, color=cmap(k), label=f"{lab} ({int(sel.sum())})")
    con = dofs.constrained if not which else dofs.constrained & (dofs.space_index == dofs.labels.index(which))
    if con.any():
        ax.scatter(*dofs.coords[con].T, s=size * 3, marker="x", color="k", lw=0.6, label=f"constrained ({int(con.sum())})")
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(f"{dofs.n} dofs")
    return _finish(ax, path)


def plot_spy(A, ax=None, path: str | None = None, title: str = "", markersize: float = 0.3, **kw):
    """Sparsity pattern of a (scipy) sparse matrix."""
    ax = _axes(ax, path, (5.5, 5.5))
    ax.spy(A, markersize=markersize, **kw)
    ax.set_title(f"{title}  {A.shape[0]}x{A.shape[1]}, nnz {A.nnz}".strip())
    return _finish(ax, path)


def _field_values(ff, component: str | None, part: str, vals: dict) -> tuple[np.ndarray, str]:
    lab = [c[len(ff.fields[0]):] for c in ff.components[:3]]
    if component is None:
        component = "|E|" if "E" in ff.fields else ("|u|" if "u" in ff.fields else ff.components[0])
    c = component
    if c.startswith("|") and c.endswith("|") and c[1:-1] in ff.fields:
        f = c[1:-1]
        return np.sqrt(sum(np.abs(vals[f + s]) ** 2 for s in lab)), c
    if c in ("Sz", "Sphi", "S"):  # power flux along the guide (phi in cylindrical coordinates)
        if "Ephi" in vals:
            return 0.5 * np.real(vals["Ez"] * np.conj(vals["Hr"]) - vals["Er"] * np.conj(vals["Hz"])), "S_phi"
        return 0.5 * np.real(vals["Ex"] * np.conj(vals["Hy"]) - vals["Ey"] * np.conj(vals["Hx"])), "S_z"
    if c not in vals:
        raise KeyError(f"component {c!r}; available: {ff.components} and |E|, |H|, |u|, Sz")
    v = vals[c]
    fn = {"real": np.real, "imag": np.imag, "abs": np.abs, "phase": np.angle}[part]
    return fn(v), f"{part}({c})" if part != "abs" else f"|{c}|"


def plot_field(ff, component: str | None = None, part: str = "abs", ax=None, path: str | None = None,
               level: int | None = None, cmap: str | None = None, outlines: bool = True, colorbar: bool = True,
               title: str | None = None, **kw):
    """Map of a :class:`capivarax.femfield.FEMField` on its own triangulation (no grid resampling).

    ``component``: ``"Ex"``, ``"Hz"``, ``"uy"``, ... (``part`` = ``abs``, ``real``, ``imag``,
    ``phase``) or a derived quantity: ``"|E|"``, ``"|H|"``, ``"|u|"``, ``"Sz"`` (power flux)."""
    from matplotlib.tri import Triangulation

    from .meshfields import region_edges

    x, y, tri, vals = ff.refine(level)
    data, lab = _field_values(ff, component, part, vals)
    ax = _axes(ax, path, _aspect(np.c_[x, y]))
    diverging = part in ("real", "imag") or lab in ("S_z", "S_phi")
    cm = cmap or ("RdBu_r" if diverging and lab not in ("S_z", "S_phi") else "inferno")
    vmax = np.nanmax(np.abs(data)) if diverging and cm == "RdBu_r" else None
    im = ax.tripcolor(Triangulation(x, y, tri), data, shading="gouraud", cmap=cm,
                      vmin=-vmax if vmax else None, vmax=vmax, **kw)
    if outlines and "mesh_nodes" in ff.data:
        seg = region_edges(ff.data["mesh_nodes"], np.asarray(ff.data["mesh_cells"])[:, :3], ff.cell_tag)
        from matplotlib.collections import LineCollection

        ax.add_collection(LineCollection(seg, colors="w" if cm == "inferno" else "k", linewidths=0.6))
    ax.set_aspect("equal")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    if colorbar:
        ax.figure.colorbar(im, ax=ax, shrink=0.85)
    m = ff.meta
    if title is None:
        title = lab
        idx = m.get("mode", m.get("acoustic_mode"))
        if "neff" in m:
            title += f"   mode {idx}, n_eff = {m['neff'][0]:.6f}"
        elif "frequency_GHz" in m:
            title += f"   mode {idx}, f = {m['frequency_GHz']:.5g} GHz"
    ax.set_title(title)
    return _finish(ax, path)


def plot_sweep(res, x: str, y, by: str | None = None, ax=None, path: str | None = None, marker: str = "o", **kw):
    """Column(s) ``y`` of a :class:`capivarax.api.SweepResult` against ``x``, one line per ``by`` value."""
    ax = _axes(ax, path, (6.5, 4.5))
    ys = [y] if isinstance(y, str) else list(y)
    X = res[x]
    groups = [(None, np.ones(len(res), bool))]
    if by is not None:
        B = res[by]
        groups = [(b, B == b) for b in dict.fromkeys(B.tolist())]
    for yy in ys:
        Y = res[yy]
        for b, sel in groups:
            order = np.argsort(X[sel], kind="stable")
            lab = yy if b is None else (f"{by} = {b:g}" if isinstance(b, float) else f"{by} = {b}")
            if b is not None and len(ys) > 1:
                lab = f"{yy}, {lab}"
            ax.plot(X[sel][order], np.real(Y[sel][order]), marker=marker, label=lab, **kw)
    ax.set_xlabel(x)
    ax.set_ylabel(ys[0] if len(ys) == 1 else "")
    if by is not None or len(ys) > 1:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return _finish(ax, path)


#: colours and labels of the three gain methods (matplotlib and the UI use the same)
GAIN_STYLES = {"energy": ("#7f7f7f", "energy-normalised Lorentzians"),
               "modal": ("#1f77b4", "left/right modal sum"),
               "driven": ("#d62728", "driven problem")}


def plot_gain(g, ax=None, path: str | None = None, log: bool = False, lines: bool = True):
    """A :class:`capivarax.api.GainSpectrum`: every computed method (the one used thick, the others thin)
    and a marker per acoustic resonance at ``Re G^`` (left/right peak gain)."""
    ax = _axes(ax, path, (7, 4.5))
    order = [m for m in ("energy", "modal", "driven") if m in g.curves and m != g.method] + [g.method]
    for m in order:
        f, G = g.curves[m]
        col, lab = GAIN_STYLES[m]
        used = m == g.method
        ax.plot(f, G, color=col, lw=2.0 if used else 1.0, ls="-" if used or m != "energy" else "--",
                marker="." if m == "driven" and len(f) < 400 else None, ms=3,
                label=lab + (" (used)" if used else ""), zorder=3 if used else 2)
    if lines and g.lines:
        f0 = [ln["frequency_GHz"] for ln in g.lines if ln["gain_peak_per_W_per_m"] is not None]
        g0 = [ln["gain_peak_per_W_per_m"] for ln in g.lines if ln["gain_peak_per_W_per_m"] is not None]
        lo, hi = g.frequency_GHz.min(), g.frequency_GHz.max()
        keep = [(a, b) for a, b in zip(f0, g0) if lo <= a <= hi and b > 0]
        if keep:
            ax.plot(*zip(*keep), "o", ms=4, mfc="none", color="k", label="Re G^ per mode", zorder=4)
    if log:
        ax.set_yscale("log")
        top = max(float(np.max(G)) for _, G in g.curves.values())
        if top > 0:
            ax.set_ylim(top * 1e-6, top * 2)
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel("gain (1/(W m))")
    ax.set_title(f"Brillouin gain, {g.method}" + (f" ({len(g.warnings)} warning(s))" if g.warnings else ""))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return _finish(ax, path)
