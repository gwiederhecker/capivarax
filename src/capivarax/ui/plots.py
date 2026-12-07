"""Plotly figures for the UI (no Panel import): geometry, mesh, fields, dispersion, crystal axes."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import plotly.graph_objects as go

from .model import C_UM_THZ, field_quantity

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC", "#EECA3B"]

LABELS = {
    "wavelength_um": "wavelength (µm)",
    "frequency_THz": "frequency (THz)",
    "neff": "n<sub>eff</sub>",
    "neff_imag": "Im n<sub>eff</sub>",
    "group_index": "n<sub>g</sub>",
    "beta2_ps2_per_km": "β<sub>2</sub> (ps²/km)",
    "beta3_ps3_per_km": "β<sub>3</sub> (ps³/km)",
    "beta4_ps4_per_km": "β<sub>4</sub> (ps⁴/km)",
    "D_ps_per_nm_km": "D (ps/(nm·km))",
    "gamma_per_W_per_m": "γ (1/(W·m))",
    "loss_dB_per_cm": "loss (dB/cm)",
    "effective_area_um2": "A<sub>eff</sub> (µm²)",
    "te_fraction": "TE fraction",
    "longitudinal_fraction": "|E<sub>z</sub>|² fraction",
    "beta1_s_per_m": "β<sub>1</sub> (s/m)",
    "beta_per_m": "β (1/m)",
    "overlap_with_previous": "overlap with previous point",
}


def label(key: str) -> str:
    return LABELS.get(key, key)


def _layout(fig: go.Figure, title: str = "", equal: bool = False, height: int = 520) -> go.Figure:
    fig.update_layout(title=title, template="plotly_white", height=height, margin=dict(l=60, r=20, t=50, b=50),
                      legend=dict(orientation="v", x=1.02, y=1))
    if equal:
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


# ----------------------------------------------------------------------------- geometry
def shape_outline(s: dict[str, Any], n: int = 120) -> np.ndarray:
    """Closed outline (N x 2) of a geometry shape, as the input describes it (um)."""
    c = np.asarray(s.get("center", [0.0, 0.0]), float)
    kind = s.get("shape")
    if kind == "rectangle":
        w, h = float(s["width"]) / 2, float(s["height"]) / 2
        pts = [(-w, -h), (w, -h), (w, h), (-w, h)]
        return np.array(pts + pts[:1]) + c
    if kind in ("circle", "ellipse"):
        rx = float(s.get("radius", s.get("rx", 0)))
        ry = float(s.get("radius", s.get("ry", 0)))
        t = np.linspace(0, 2 * np.pi, n)
        return np.c_[c[0] + rx * np.cos(t), c[1] + ry * np.sin(t)]
    if kind == "trapezoid":
        wt, wb, h = float(s["top_width"]) / 2, float(s["bottom_width"]) / 2, float(s["height"]) / 2
        pts = [(-wb, -h), (wb, -h), (wt, h), (-wt, h)]
        return np.array(pts + pts[:1]) + c
    if kind == "polygon":
        p = np.asarray(s["points"], float)
        return np.vstack([p, p[:1]])
    raise ValueError(f"unknown shape {kind!r}")


def material_colors(names: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in names:
        if n not in out:
            out[n] = PALETTE[len(out) % len(PALETTE)]
    return out


def geometry_figure(cfg: dict[str, Any], highlight: str | None = None) -> go.Figure:
    """Regions drawn in input order (later regions on top, as the mesher resolves overlaps)."""
    from .model import region_list

    regs = region_list(cfg)
    cols = material_colors([r.get("material", "?") for r in regs])
    fig = go.Figure()
    shown: set[str] = set()
    for r in regs:
        try:
            xy = shape_outline(r)
        except (KeyError, ValueError, TypeError):
            continue
        mat = r.get("material", "?")
        hl = r["name"] == highlight
        fig.add_trace(go.Scatter(
            x=xy[:, 0], y=xy[:, 1], fill="toself", mode="lines", fillcolor=cols[mat], opacity=0.55 if not hl else 0.9,
            line=dict(color="black" if hl else cols[mat], width=3 if hl else 1),
            name=mat, legendgroup=mat, showlegend=mat not in shown,
            hovertemplate=f"{r['name']}<br>{mat}<br>orientation: {r.get('orientation', '-')}<extra></extra>",
        ))
        shown.add(mat)
    fig.update_xaxes(title="x (µm)")
    fig.update_yaxes(title="y (µm), wafer normal")
    return _layout(fig, cfg.get("name", ""), equal=True)


# ----------------------------------------------------------------------------- mesh
def mesh_figure(m: dict[str, np.ndarray], title: str = "") -> go.Figure:
    p, t, tags = m["points"], m["triangles"], m["cell_tags"]
    names = dict(zip(m["region_tags"].tolist(), m["region_names"].tolist()))
    mats = dict(zip(m["region_tags"].tolist(), m["region_materials"].tolist()))
    cols = material_colors([mats[k] for k in sorted(mats)])
    fig = go.Figure()
    for tag in sorted(np.unique(tags).tolist()):
        tt = t[tags == tag]
        e = np.sort(np.vstack([tt[:, [0, 1]], tt[:, [1, 2]], tt[:, [2, 0]]]), axis=1)
        e = np.unique(e, axis=0)
        xs = np.c_[p[e[:, 0], 0], p[e[:, 1], 0], np.full(len(e), np.nan)].ravel()
        ys = np.c_[p[e[:, 0], 1], p[e[:, 1], 1], np.full(len(e), np.nan)].ravel()
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(width=0.7, color=cols[mats[tag]]),
                                   name=f"{names[tag]} ({mats[tag]}): {len(tt)} cells", hoverinfo="skip"))
    fig.update_xaxes(title="x (µm)")
    fig.update_yaxes(title="y (µm)")
    return _layout(fig, title or f"{len(t)} triangles, {len(p)} nodes", equal=True, height=600)


# ----------------------------------------------------------------------------- fields
def _region_edges(f: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Boundary segments between sampled region tags (pixel edges), as NaN-separated polylines."""
    tags, x, y = f["region_tag"], f["x"], f["y"]
    xs, ys = [], []
    dx = np.diff(x).mean() / 2 if len(x) > 1 else 0
    dy = np.diff(y).mean() / 2 if len(y) > 1 else 0
    vi, vj = np.nonzero(tags[:, 1:] != tags[:, :-1])
    for i, j in zip(vi, vj):
        xm = (x[j] + x[j + 1]) / 2
        xs += [xm, xm, np.nan]
        ys += [y[i] - dy, y[i] + dy, np.nan]
    hi, hj = np.nonzero(tags[1:, :] != tags[:-1, :])
    for i, j in zip(hi, hj):
        ym = (y[i] + y[i + 1]) / 2
        xs += [x[j] - dx, x[j] + dx, np.nan]
        ys += [ym, ym, np.nan]
    return np.array(xs), np.array(ys)


def field_figure(f: dict[str, np.ndarray], quantity: str = "|E|^2", part: str = "abs", title: str = "",
                 arrows: bool = False, outlines: bool = True, arrow_stride: int = 8) -> go.Figure:
    z = field_quantity(f, quantity, part)
    diverging = quantity in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz") and part in ("real", "imag", "aligned")
    if diverging:
        lim = np.nanmax(np.abs(z)) or 1.0
        cs, zmin, zmax = "RdBu_r", -lim, lim
    elif part == "phase" and quantity in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        cs, zmin, zmax = "Twilight", -np.pi, np.pi
    else:
        cs, zmin, zmax = "Inferno", None, None
    name = quantity if quantity.startswith("|") or quantity == "Sz" else (
        f"Re {quantity}·e^(-iφ0)" if part == "aligned" else f"{part} {quantity}")
    fig = go.Figure(go.Heatmap(x=f["x"], y=f["y"], z=z, colorscale=cs, zmin=zmin, zmax=zmax,
                               colorbar=dict(title=name), hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>%{z:.4g}<extra></extra>"))
    if outlines and "region_tag" in f:
        xs, ys = _region_edges(f)
        if len(xs):
            fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color="white" if not diverging else "black", width=1),
                                       hoverinfo="skip", showlegend=False))
    if arrows:
        s = max(int(arrow_stride), 1)
        X, Y = np.meshgrid(f["x"][::s], f["y"][::s])
        # One phase for both transverse components (taken where |Et| peaks), so the arrows show E_t's real shape.
        Ex, Ey = np.nan_to_num(f["Ex"]), np.nan_to_num(f["Ey"])
        k = np.argmax(np.abs(Ex) ** 2 + np.abs(Ey) ** 2)
        ref = Ex.ravel()[k] if abs(Ex.ravel()[k]) >= abs(Ey.ravel()[k]) else Ey.ravel()[k]
        ph = np.conj(ref) / abs(ref) if abs(ref) > 0 else 1.0
        U, V = np.real(f["Ex"][::s, ::s] * ph), np.real(f["Ey"][::s, ::s] * ph)
        mag = np.nanmax(np.hypot(U, V)) or 1.0
        L = 0.9 * s * (f["x"][1] - f["x"][0]) / mag
        xs, ys = [], []
        for x0, y0, u, v in zip(X.ravel(), Y.ravel(), U.ravel(), V.ravel()):
            if not np.isfinite(u) or np.hypot(u, v) < 0.05 * mag:
                continue
            x1, y1 = x0 + L * u, y0 + L * v
            # shaft + two head strokes
            ang = np.arctan2(v, u)
            h = 0.3 * L * np.hypot(u, v)
            xs += [x0, x1, np.nan, x1, x1 - h * np.cos(ang - 0.4), np.nan, x1, x1 - h * np.cos(ang + 0.4), np.nan]
            ys += [y0, y1, np.nan, y1, y1 - h * np.sin(ang - 0.4), np.nan, y1, y1 - h * np.sin(ang + 0.4), np.nan]
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color="cyan", width=1.2), name="E<sub>t</sub> (phase-aligned)",
                                   hoverinfo="skip"))
    fig.update_xaxes(title="x (µm)", range=[f["x"][0], f["x"][-1]])
    fig.update_yaxes(title="y (µm)", range=[f["y"][0], f["y"][-1]])
    return _layout(fig, title, equal=True, height=560)


def field_components_figure(f: dict[str, np.ndarray], title: str = "") -> go.Figure:
    """|Ex|, |Ey|, |Ez| and Sz side by side, sharing axes."""
    from plotly.subplots import make_subplots

    names = ["|Ex|", "|Ey|", "|Ez|", "Sz"]
    fig = make_subplots(rows=1, cols=4, subplot_titles=names, shared_yaxes=True, horizontal_spacing=0.03)
    for i, q in enumerate(names):
        z = field_quantity(f, q[1:3] if q.startswith("|E") and len(q) == 4 else q, "abs")
        fig.add_trace(go.Heatmap(x=f["x"], y=f["y"], z=z, colorscale="Inferno", showscale=False), row=1, col=i + 1)
        fig.update_yaxes(scaleanchor=f"x{i + 1}" if i else "x", row=1, col=i + 1)
    fig.update_layout(title=title, template="plotly_white", height=330, margin=dict(l=40, r=10, t=60, b=30))
    return fig


# ----------------------------------------------------------------------------- dispersion
def dispersion_figure(series: dict[str, dict[str, np.ndarray]], y: str, x: str = "wavelength_um",
                      branches: list[str] | None = None, title: str = "") -> go.Figure:
    fig = go.Figure()
    for i, (b, d) in enumerate(series.items()):
        if branches is not None and b not in branches:
            continue
        if y not in d or x not in d:
            continue
        xv, yv = d[x], d[y]
        o = np.argsort(xv)
        name = b if not b.isdigit() else f"mode {b}"
        fig.add_trace(go.Scatter(x=xv[o], y=yv[o], mode="lines+markers", name=name,
                                 line=dict(color=PALETTE[i % len(PALETTE)]), marker=dict(size=5)))
    if y in ("beta2_ps2_per_km", "D_ps_per_nm_km", "beta3_ps3_per_km", "beta4_ps4_per_km"):
        fig.add_hline(y=0, line=dict(color="grey", width=1, dash="dot"))
    fig.update_xaxes(title=label(x))
    fig.update_yaxes(title=label(y))
    if x == "frequency_THz":  # secondary wavelength ticks on top would need a second axis; keep a hint in hover
        fig.update_traces(hovertemplate="f=%{x:.4f} THz (λ=%{customdata:.5f} µm)<br>%{y:.6g}<extra></extra>")
        for tr in fig.data:
            tr.customdata = C_UM_THZ / np.asarray(tr.x)
    return _layout(fig, title, height=480)


def dint_figure(res: dict[str, Any]) -> go.Figure:
    mu = np.asarray(res["mu"], float)
    fig = go.Figure()
    if res.get("Dint_over_2pi_GHz_exact") is not None:
        fig.add_trace(go.Scatter(x=mu, y=np.asarray(res["Dint_over_2pi_GHz_exact"], float), mode="markers",
                                 name="exact (from sweep)"))
    if res.get("Dint_over_2pi_GHz_taylor") is not None:
        fig.add_trace(go.Scatter(x=mu, y=np.asarray(res["Dint_over_2pi_GHz_taylor"], float), mode="lines",
                                 name="Taylor (D2, D3)"))
    fig.add_hline(y=0, line=dict(color="grey", width=1, dash="dot"))
    fig.update_xaxes(title="relative mode number µ")
    fig.update_yaxes(title="D<sub>int</sub>/2π (GHz)")
    t = []
    for k, unit in (("FSR_GHz", "GHz"), ("D2_over_2pi_Hz", "Hz"), ("pump_wavelength_um", "µm")):
        if res.get(k) is not None:
            t.append(f"{k.replace('_over_2pi', '/2π').split('_')[0]} = {float(res[k]):.5g} {unit}")
    return _layout(fig, "Integrated dispersion · " + ", ".join(t), height=480)


# ----------------------------------------------------------------------------- crystal axes
def axes_figure(R: np.ndarray, title: str = "") -> go.Figure:
    """Crystal axes X, Y, Z (columns of R) drawn in the lab frame (x, y = wafer normal, z = propagation)."""
    fig = go.Figure()
    lab = np.eye(3)
    for i, (n, c) in enumerate(zip("xyz", ("#999", "#999", "#999"))):
        v = lab[:, i] * 1.25
        fig.add_trace(go.Scatter3d(x=[0, v[0]], y=[0, v[2]], z=[0, v[1]], mode="lines+text", text=["", f"lab {n}"],
                                   line=dict(color=c, width=3, dash="dash"), showlegend=False, hoverinfo="skip"))
    for i, (n, c) in enumerate(zip("XYZ", ("#E45756", "#54A24B", "#4C78A8"))):
        v = R[:, i]
        # plot coordinates: (lab x, lab z, lab y) so the wafer normal y points up
        fig.add_trace(go.Scatter3d(x=[0, v[0]], y=[0, v[2]], z=[0, v[1]], mode="lines+text",
                                   text=["", f"crystal {n}" + (" (c-axis)" if n == "Z" else "")],
                                   line=dict(color=c, width=8), name=f"crystal {n} = ({v[0]:+.3f}, {v[1]:+.3f}, {v[2]:+.3f})"))
        fig.add_trace(go.Cone(x=[v[0]], y=[v[2]], z=[v[1]], u=[v[0]], v=[v[2]], w=[v[1]], sizemode="absolute", sizeref=0.18,
                              anchor="tip", colorscale=[[0, c], [1, c]], showscale=False, hoverinfo="skip"))
    # wafer plane (y = 0)
    s = 1.1
    fig.add_trace(go.Mesh3d(x=[-s, s, s, -s], y=[-s, -s, s, s], z=[0, 0, 0, 0], i=[0, 0], j=[1, 2], k=[2, 3],
                            color="lightgrey", opacity=0.25, hoverinfo="skip", showlegend=False))
    fig.update_layout(scene=dict(xaxis_title="x", yaxis_title="z (propagation)", zaxis_title="y (wafer normal)",
                                 aspectmode="cube", xaxis=dict(range=[-1.3, 1.3]), yaxis=dict(range=[-1.3, 1.3]),
                                 zaxis=dict(range=[-1.3, 1.3]), camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9))),
                      title=title, height=460, margin=dict(l=0, r=0, t=40, b=0), legend=dict(x=0, y=0))
    return fig


def _eps_pair(material, w: float, orientation: Any):
    try:
        return material.eps_crystal(w), material.eps_lab(w, orientation)
    except Exception:  # noqa: BLE001 - outside a tabulated range etc.
        return None


def index_figure(material, wl_range: tuple[float, float], orientation: Any = None, n: int = 200) -> go.Figure:
    """Principal refractive indices of a material (crystal frame) and the lab-frame diagonal, versus wavelength."""
    lo, hi = wl_range
    wls = np.linspace(lo, hi, n)

    crys, labd = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vals = [_eps_pair(material, float(w), orientation) for w in wls]
    for v in vals:
        if v is None:
            crys.append([np.nan] * 3)
            labd.append([np.nan] * 3)
            continue
        ec, el = v
        crys.append(np.sqrt(np.diag(ec)).real)
        labd.append(np.sqrt(np.diag(el)).real)
    crys, labd = np.array(crys), np.array(labd)
    fig = go.Figure()
    for i, n_ in enumerate("XYZ"):
        fig.add_trace(go.Scatter(x=wls, y=crys[:, i], name=f"n_{n_} (crystal)", line=dict(color=PALETTE[i])))
    for i, n_ in enumerate("xyz"):
        fig.add_trace(go.Scatter(x=wls, y=labd[:, i], name=f"√ε_{n_}{n_} (lab)", line=dict(color=PALETTE[i], dash="dot")))
    fig.update_xaxes(title="wavelength (µm)")
    fig.update_yaxes(title="refractive index")
    return _layout(fig, material.name, height=360)
