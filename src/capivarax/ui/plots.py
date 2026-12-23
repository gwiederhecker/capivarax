"""Plotly figures for the UI (no Panel import): geometry, mesh, fields, dispersion, crystal axes."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import plotly.graph_objects as go

from .model import C_UM_THZ, field_quantity, frame_of, poynting, roles

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC", "#EECA3B"]

LABELS = {
    "wavelength_um": "wavelength (µm)",
    "frequency_GHz": "frequency (GHz)",
    "phase_velocity_m_per_s": "phase velocity (m/s)",
    "group_velocity_m_per_s": "group velocity (m/s)",
    "q_per_um": "q (1/µm)",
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
    "angular_momentum_jz": "⟨J<sub>z</sub>⟩ (total angular momentum)",
    "circular_polarisation": "circular polarisation S<sub>3</sub>",
    "neff_lab_estimate": "n<sub>eff</sub> lab frame, (β − jα)/k<sub>0</sub>",
    "longitudinal_fraction": "|E<sub>z</sub>|² fraction",
    "beta1_s_per_m": "β<sub>1</sub> (s/m)",
    "beta_per_m": "β (1/m)",
    "overlap_with_previous": "overlap with previous point",
    "quality_factor": "quality factor Re Ω / (−2 Im Ω)",
    "frequency_imag_GHz": "Im frequency (GHz)",
    "pml_energy_fraction": "energy fraction in the PML",
}


def label(key: str) -> str:
    return LABELS.get(key, key)


FONT = "Inter, 'Segoe UI', system-ui, -apple-system, Helvetica, Arial, sans-serif"
GRID = "#e9ecf1"
INK = "#1f2d3d"


def _layout(fig: go.Figure, title: str = "", equal: bool = False, height: int = 520) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=INK), x=0.01, xanchor="left"),
        template="plotly_white", height=height, margin=dict(l=64, r=16, t=44 if title else 16, b=48),
        font=dict(family=FONT, size=12, color=INK), paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="v", x=1.02, y=1, font=dict(size=11), bgcolor="rgba(255,255,255,0.7)"),
        hoverlabel=dict(font=dict(family=FONT, size=12)), colorway=PALETTE,
    )
    fig.update_xaxes(showline=True, linecolor="#b8c0cc", mirror=True, ticks="outside", tickcolor="#b8c0cc",
                     gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showline=True, linecolor="#b8c0cc", mirror=True, ticks="outside", tickcolor="#b8c0cc",
                     gridcolor=GRID, zeroline=False)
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
    if kind == "hole_lattice":
        from ..geometry import _lattice_radius, lattice_sites

        r = _lattice_radius(s)
        t = np.linspace(0, 2 * np.pi, max(n // 3, 24))
        parts = []
        for x, y in lattice_sites(s):
            parts += [np.c_[x + r * np.cos(t), y + r * np.sin(t)], np.full((1, 2), np.nan)]
        return np.vstack(parts[:-1]) if parts else np.zeros((0, 2))
    raise ValueError(f"unknown shape {kind!r}")


def material_colors(names: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in names:
        if n not in out:
            out[n] = PALETTE[len(out) % len(PALETTE)]
    return out


def geometry_figure(cfg: dict[str, Any], highlight: str | None = None, height: int = 460,
                    void_materials: set[str] | None = None) -> go.Figure:
    """Regions drawn in input order (later regions on top, as the mesher resolves overlaps).

    Regions whose material is in ``void_materials`` (no elastic data: left out of a mechanical
    solve) are drawn grey and hatched as "no material".
    """
    from .model import region_list

    regs = region_list(cfg)
    void_materials = set(void_materials or ())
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
        void = mat in void_materials
        kw: dict[str, Any] = dict(fillcolor=cols[mat], opacity=0.55 if not hl else 0.9,
                                  line=dict(color="black" if hl else cols[mat], width=3 if hl else 1), name=mat)
        if void:
            kw = dict(fillcolor=VOID_FILL, opacity=1.0, line=dict(color="black" if hl else VOID_HATCH, width=3 if hl else 1),
                      fillpattern=dict(shape="/", fgcolor=VOID_HATCH, bgcolor=VOID_FILL, size=9, solidity=0.12),
                      name=f"{mat}: {VOID_NAME}")
        fig.add_trace(go.Scatter(
            x=xy[:, 0], y=xy[:, 1], fill="toself", mode="lines", legendgroup=mat, showlegend=mat not in shown,
            hovertemplate=f"{r['name']}<br>{mat}" + (f"<br>{VOID_NAME}" if void else "")
                          + f"<br>orientation: {r.get('orientation', '-')}<extra></extra>", **kw))
        shown.add(mat)
    sym = (cfg.get("geometry") or {}).get("symmetry") or {}
    dom = (cfg.get("geometry") or {}).get("domain") or {}
    if sym and dom.get("shape") in ("rectangle", "circle"):
        cx, cy = [float(v) for v in dom.get("center", [0.0, 0.0])]
        if dom["shape"] == "circle":
            w = h = 2 * float(dom["radius"])
        else:
            w, h = float(dom["width"]), float(dom["height"])
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        veil = dict(fillcolor="rgba(255,255,255,0.72)", line=dict(width=0), layer="above")
        if sym.get("x"):
            fig.add_shape(type="rect", x0=x0, x1=cx, y0=y0, y1=y1, **veil)
            fig.add_shape(type="line", x0=cx, x1=cx, y0=y0, y1=y1, line=dict(color="#d62728", width=2, dash="dash"))
            fig.add_annotation(x=cx, y=y1, text=f"{str(sym['x']).upper()} wall", showarrow=False, yshift=10,
                               font=dict(color="#d62728", size=11))
        if sym.get("y"):
            fig.add_shape(type="rect", x0=cx if sym.get("x") else x0, x1=x1, y0=y0, y1=cy, **veil)
            fig.add_shape(type="line", x0=x0, x1=x1, y0=cy, y1=cy, line=dict(color="#d62728", width=2, dash="dash"))
            fig.add_annotation(x=x1, y=cy, text=f"{str(sym['y']).upper()} wall", showarrow=False, xshift=-34, yshift=9,
                               font=dict(color="#d62728", size=11))
    tw = (cfg.get("geometry") or {}).get("twist")
    if tw:
        from ..transforms import twist_rate

        try:
            a = twist_rate(tw)
        except ValueError:
            a = 0.0
        if a:
            cx, cy = [float(v) for v in tw.get("center", [0.0, 0.0])]
            fig.add_trace(go.Scatter(x=[cx], y=[cy], mode="markers", marker=dict(symbol="circle-x", size=14, color="#d62728",
                                     line=dict(width=2, color="#d62728")), name="twist axis", showlegend=False,
                                     hovertemplate=f"twist axis<br>α = {a * 1e3:.4g} rad/mm<extra></extra>"))
            fig.add_annotation(x=0.01, y=0.99, xref="paper", yref="paper", xanchor="left", yanchor="top",
                               text=f"{'↺ right' if a > 0 else '↻ left'}-handed twist, period {abs(2 * np.pi / a) / 1e3:.3g} mm"
                                    " (● axis)", showarrow=False, bgcolor="rgba(255,255,255,0.8)",
                               font=dict(color="#d62728", size=12))
    pml = (cfg.get("geometry") or {}).get("pml") or {}
    circ = str(pml.get("shape", "rectangular")).lower() == "circular" if pml else False
    if pml and circ and pml.get("thickness") and dom.get("shape") in ("rectangle", "circle"):
        cx, cy = [float(v) for v in (pml.get("center") or dom.get("center", [0.0, 0.0]))]
        d = float(pml["thickness"])
        if dom["shape"] == "circle":
            r_out = float(dom["radius"])
        else:
            r_out = min(float(dom["width"]), float(dom["height"])) / 2
        r0 = float(pml.get("inner_radius") or (r_out - d))
        r1 = r0 + d if dom["shape"] == "rectangle" else r_out
        if dom["shape"] == "rectangle":  # layer = everything beyond r0: shade the frame up to the edges
            w, h = float(dom["width"]), float(dom["height"])
            dcx, dcy = [float(v) for v in dom.get("center", [0.0, 0.0])]
            r1 = float(np.hypot(w, h))
            outer_x = [dcx - w / 2, dcx + w / 2, dcx + w / 2, dcx - w / 2, dcx - w / 2]
            outer_y = [dcy - h / 2, dcy - h / 2, dcy + h / 2, dcy + h / 2, dcy - h / 2]
        else:
            t = np.linspace(0, 2 * np.pi, 181)
            outer_x, outer_y = list(cx + r1 * np.cos(t)), list(cy + r1 * np.sin(t))
        t = np.linspace(2 * np.pi, 0, 181)
        xs = list(outer_x) + [None] + list(cx + r0 * np.cos(t))
        ys = list(outer_y) + [None] + list(cy + r0 * np.sin(t))
        fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="lines", fillcolor="rgba(120,120,120,0.28)",
                                 line=dict(width=1, color="rgba(90,90,90,0.6)", dash="dot"), name="PML",
                                 hovertemplate=f"circular PML r > {r0:g} µm<extra></extra>"))
    elif pml and dom.get("shape") == "rectangle" and pml.get("thickness"):
        cx, cy = [float(v) for v in dom.get("center", [0.0, 0.0])]
        w, h, d = float(dom["width"]), float(dom["height"]), float(pml["thickness"])
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        sides = pml.get("sides") or ["left", "right", "bottom", "top"]
        if sym.get("x"):
            sides = [sd for sd in sides if sd != "left"]
        if sym.get("y"):
            sides = [sd for sd in sides if sd != "bottom"]
        frame = dict(fillcolor="rgba(120,120,120,0.28)", line=dict(width=0), layer="above")
        boxes = {"left": (x0, x0 + d, y0, y1), "right": (x1 - d, x1, y0, y1),
                 "bottom": (x0, x1, y0, y0 + d), "top": (x0, x1, y1 - d, y1)}
        for sd in sides:
            bx0, bx1, by0, by1 = boxes[sd]
            fig.add_shape(type="rect", x0=bx0, x1=bx1, y0=by0, y1=by1, **frame)
        if sides:
            fig.add_annotation(x=x1 - d / 2 if "right" in sides else x0 + d / 2, y=cy + h / 4, text="PML", textangle=-90,
                               showarrow=False, font=dict(color="#444", size=11))
    coords = cylindrical_spec(cfg)
    if coords is not None:
        ax = float(coords.get("axis", 0.0))
        xs = [float(v) for v in fig.data[0].x if v is not None] if fig.data else [0.0, 1.0]
        ys = [float(v) for v in fig.data[0].y if v is not None] if fig.data else [0.0, 1.0]
        y0, y1 = min(ys), max(ys)
        pad = 0.08 * (y1 - y0 or 1.0)
        if ax >= min(xs) - 0.3 * (max(xs) - min(xs)):  # axis near the domain: draw it
            fig.add_shape(type="line", x0=ax, x1=ax, y0=y0 - pad, y1=y1 + pad,
                          line=dict(color="#1f5fbf", width=2, dash="dashdot"))
            fig.add_annotation(x=ax, y=y1 + pad, text="rotation axis (r = 0)", showarrow=False, xanchor="left",
                               xshift=4, font=dict(color="#1f5fbf", size=11))
        else:  # far away (a large ring): only say where it is
            fig.add_annotation(x=min(xs), y=0.5 * (y0 + y1), text=f"← rotation axis at x = {ax:g} µm", showarrow=False,
                               xanchor="right", xshift=-6, font=dict(color="#1f5fbf", size=11), textangle=-90)
        R = coords.get("reference_radius")
        try:  # resolved value (default: outer radius of the regions)
            from ..geometry import Geometry

            R = Geometry.from_dict(cfg["geometry"]).coordinates["reference_radius"]
        except Exception:  # noqa: BLE001
            pass
        if isinstance(R, (int, float)):
            fig.add_shape(type="line", x0=ax + R, x1=ax + R, y0=y0, y1=y1, line=dict(color="#1f5fbf", width=1, dash="dot"))
            fig.add_annotation(x=ax + R, y=y0, text=f"R_ref = {R:g} µm", showarrow=False, yshift=-10,
                               font=dict(color="#1f5fbf", size=11))
        fig.add_annotation(x=0.01, y=0.99, xref="paper", yref="paper", xanchor="left", yanchor="top",
                           text="cylindrical: meridional cross-section, fields ~ exp(i m φ)", showarrow=False,
                           bgcolor="rgba(255,255,255,0.8)", font=dict(color="#1f5fbf", size=12))
        fig.update_xaxes(title=f"x (µm) = r + {ax:g} (radial)" if ax else "x = r (µm), radial")
        fig.update_yaxes(title="y (µm), along the rotation axis")
    else:
        fig.update_xaxes(title="x (µm)")
        fig.update_yaxes(title="y (µm), wafer normal")
    return _layout(fig, cfg.get("name", ""), equal=True, height=height)


def cylindrical_spec(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """``geometry.coordinates`` as a dict when cylindrical (no validation), else ``None``."""
    c = (cfg.get("geometry") or {}).get("coordinates")
    if isinstance(c, str):
        c = {"system": c}
    if isinstance(c, dict) and str(c.get("system", "cartesian")).lower() == "cylindrical":
        return c
    return None


# ----------------------------------------------------------------------------- mesh
def mesh_figure(m: dict[str, np.ndarray], title: str = "", void_materials: set[str] | None = None) -> go.Figure:
    p, t, tags = m["points"], m["triangles"], m["cell_tags"]
    names = dict(zip(m["region_tags"].tolist(), m["region_names"].tolist()))
    mats = dict(zip(m["region_tags"].tolist(), m["region_materials"].tolist()))
    cols = material_colors([mats[k] for k in sorted(mats)])
    void_materials = set(void_materials or ())
    fig = go.Figure()
    for tag in sorted(np.unique(tags).tolist()):
        tt = t[tags == tag]
        void = mats[tag] in void_materials
        if void:
            hx, hy = hatch_segments(p[tt][..., :2], max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) / 70)
            fig.add_trace(go.Scattergl(x=hx, y=hy, mode="lines", line=dict(width=1, color=VOID_HATCH),
                                       hoverinfo="skip", legendgroup=f"v{tag}", showlegend=False))
        e = np.sort(np.vstack([tt[:, [0, 1]], tt[:, [1, 2]], tt[:, [2, 0]]]), axis=1)
        e = np.unique(e, axis=0)
        xs = np.c_[p[e[:, 0], 0], p[e[:, 1], 0], np.full(len(e), np.nan)].ravel()
        ys = np.c_[p[e[:, 0], 1], p[e[:, 1], 1], np.full(len(e), np.nan)].ravel()
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines",
                                   line=dict(width=0.7, color="#c3c8d0" if void else cols[mats[tag]]),
                                   legendgroup=f"v{tag}" if void else None,
                                   name=f"{names[tag]} ({mats[tag]}{', ' + VOID_NAME if void else ''}): {len(tt)} cells",
                                   hoverinfo="skip"))
    fig.update_xaxes(title="x (µm)")
    fig.update_yaxes(title="y (µm)")
    return _layout(fig, title or f"{len(t)} triangles, {len(p)} nodes", equal=True, height=600)


# ----------------------------------------------------------------------------- fields
_COMPONENT_RE = __import__("re").compile(r"^[EH](x|y|z|r|phi)$")


def axis_names(f: dict[str, Any]) -> tuple[str, str, str, str]:
    """(x title, y title, x hover name, y hover name) of a field map: x, y or, for fields in
    cylindrical components, r and z (the rotation axis)."""
    if frame_of(f) == "cylindrical":
        a = float(np.real(f.get("cyl_axis", 0.0))) if "cyl_axis" in f else 0.0
        xt = "r (µm)" if abs(a) < 1e-12 else f"x = r + {a:g} (µm)"
        return xt, "z (µm), rotation axis", ("r" if abs(a) < 1e-12 else "x"), "z"
    return "x (µm)", "y (µm)", "x", "y"


def _is_component(q: str) -> bool:
    return bool(_COMPONENT_RE.match(q))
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
    diverging = _is_component(quantity) and part in ("real", "imag", "aligned")
    if diverging:
        lim = np.nanmax(np.abs(z)) or 1.0
        cs, zmin, zmax = "RdBu_r", -lim, lim
    elif part == "phase" and _is_component(quantity):
        cs, zmin, zmax = "Twilight", -np.pi, np.pi
    else:
        cs, zmin, zmax = "Inferno", None, None
    name = quantity if quantity.startswith("|") or quantity in ("Sz", "Sphi") else (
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
        k1, k2, _ = roles("E", frame_of(f))
        Ex, Ey = np.nan_to_num(f[k1]), np.nan_to_num(f[k2])
        k = np.argmax(np.abs(Ex) ** 2 + np.abs(Ey) ** 2)
        ref = Ex.ravel()[k] if abs(Ex.ravel()[k]) >= abs(Ey.ravel()[k]) else Ey.ravel()[k]
        ph = np.conj(ref) / abs(ref) if abs(ref) > 0 else 1.0
        U, V = np.real(f[k1][::s, ::s] * ph), np.real(f[k2][::s, ::s] * ph)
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
    xt, yt, _, _ = axis_names(f)
    fig.update_xaxes(title=xt, range=[f["x"][0], f["x"][-1]])
    fig.update_yaxes(title=yt, range=[f["y"][0], f["y"][-1]])
    return _layout(fig, title, equal=True, height=560)


def field_components_figure(f: dict[str, np.ndarray], title: str = "") -> go.Figure:
    """|Ex|, |Ey|, |Ez| and Sz side by side (|Er|, |Ephi|, |Ez|, Sphi in cylindrical coordinates), sharing axes."""
    from plotly.subplots import make_subplots

    names = component_names(f)
    fig = make_subplots(rows=1, cols=4, subplot_titles=names, shared_yaxes=True, horizontal_spacing=0.03)
    for i, q in enumerate(names):
        z = field_quantity(f, q[1:-1] if q.startswith("|") else q, "abs")
        fig.add_trace(go.Heatmap(x=f["x"], y=f["y"], z=z, colorscale="Inferno", showscale=False), row=1, col=i + 1)
        fig.update_yaxes(scaleanchor=f"x{i + 1}" if i else "x", row=1, col=i + 1)
    fig.update_layout(title=title, template="plotly_white", height=330, margin=dict(l=40, r=10, t=60, b=30))
    return fig


def component_names(f: dict[str, Any]) -> list[str]:
    """Titles of the component overview: |E| of each component and the Poynting flux."""
    fr = frame_of(f)
    E = ["Er", "Ephi", "Ez"] if fr == "cylindrical" else ["Ex", "Ey", "Ez"]
    return [f"|{c}|" for c in E] + ["Sphi" if fr == "cylindrical" else "Sz"]


COLORMAPS = ["Inferno", "Viridis", "Magma", "Turbo", "Cividis", "Greys", "Hot", "RdBu_r", "PuOr", "Twilight"]


def image_figure(f: dict[str, np.ndarray], z: np.ndarray, label: str = "", title: str = "", cmap: str | None = None,
                 scale: str = "linear", zmin: float | None = None, zmax: float | None = None, symmetric: bool = False,
                 normalise: bool = False, db_floor: float = -40.0, smooth: bool = False, outlines: bool = True,
                 arrows: bool = False, arrow_stride: int = 8, window: tuple | None = None,
                 arrow_keys: tuple[str, str] | None = None,
                 cut_x: float | None = None, cut_y: float | None = None, height: int = 560) -> go.Figure:
    """A real 2D map on the sampled grid with full control of the colour scale.

    ``scale``: ``linear`` or ``dB`` (10 log10 of |z| relative to its peak, floored at ``db_floor``).
    ``symmetric`` centres the range on zero; ``zmin``/``zmax`` override the automatic range;
    ``normalise`` divides by the peak of |z|.  ``window = (x0, x1, y0, y1)`` sets the view.
    """
    z = np.real(np.asarray(z)).astype(float)
    peak = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 0.0
    signed = np.nanmin(z) < -1e-12 * (peak or 1.0) if peak else False
    if scale == "dB":
        with np.errstate(divide="ignore", invalid="ignore"):
            z = 10 * np.log10(np.abs(z) / (peak or 1.0))
        z = np.maximum(z, db_floor)
        label = f"{label} (dB re peak)"
        lo, hi, signed = db_floor, 0.0, False
    else:
        if normalise and peak:
            z = z / peak
            label = f"{label} / peak"
            peak = 1.0
        if symmetric or (signed and zmin is None and zmax is None):
            lo, hi = -peak, peak
        else:
            lo, hi = (float(np.nanmin(z)), float(np.nanmax(z))) if peak else (0.0, 1.0)
    if zmin is not None:
        lo = float(zmin)
    if zmax is not None:
        hi = float(zmax)
    if cmap is None or cmap == "auto":
        cmap = "RdBu_r" if (signed or symmetric) and scale != "dB" else "Inferno"
    dark = cmap in ("Inferno", "Magma", "Viridis", "Turbo", "Cividis", "Hot", "Twilight")
    fig = go.Figure(go.Heatmap(
        x=f["x"], y=f["y"], z=z, colorscale=cmap, zmin=lo, zmax=hi, zsmooth="best" if smooth else False,
        colorbar=dict(title=dict(text=label, side="right"), thickness=14, len=0.9, outlinewidth=0),
        hovertemplate=f"{axis_names(f)[2]} = %{{x:.4f}} µm<br>{axis_names(f)[3]} = %{{y:.4f}} µm<br>%{{z:.5g}}<extra></extra>"))
    if outlines and "region_tag" in f:
        xs, ys = _region_edges(f)
        if len(xs):
            fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                       line=dict(color="rgba(255,255,255,0.85)" if dark else "rgba(0,0,0,0.7)", width=1)))
    if arrows:
        xs, ys = _arrow_segments(f, arrow_stride, arrow_keys)
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color="#39d5ff" if dark else "#0b6", width=1.2),
                                   name="transverse field", hoverinfo="skip", showlegend=False))
    for val, axis in ((cut_x, "x"), (cut_y, "y")):
        if val is not None:
            kw = dict(line=dict(color="#7CFC00" if dark else "#d62728", width=1, dash="dot"))
            fig.add_vline(x=val, **kw) if axis == "x" else fig.add_hline(y=val, **kw)
    x0, x1, y0, y1 = f["x"][0], f["x"][-1], f["y"][0], f["y"][-1]
    if window:
        wx0, wx1, wy0, wy1 = window
        x0, x1 = (wx0 if wx0 is not None else x0), (wx1 if wx1 is not None else x1)
        y0, y1 = (wy0 if wy0 is not None else y0), (wy1 if wy1 is not None else y1)
    xt, yt, _, _ = axis_names(f)
    fig.update_xaxes(title=xt, range=[x0, x1], constrain="domain")
    fig.update_yaxes(title=yt, range=[y0, y1], constrain="domain")
    return _layout(fig, title, equal=True, height=height)


def _arrow_segments(f: dict[str, np.ndarray], stride: int = 8, keys: tuple[str, str] | str | None = None) -> tuple[list, list]:
    """Line segments (NaN separated) for arrows of a phase-aligned field in the mesh plane (E by
    default, ``keys = "u"`` for elastic modes, or two component names)."""
    if keys is None or isinstance(keys, str):
        keys = roles(keys or "E", frame_of(f))[:2]
    s = max(int(stride), 1)
    X, Y = np.meshgrid(f["x"][::s], f["y"][::s])
    # One phase for both transverse components (taken where |Et| peaks), so the arrows show E_t's real shape.
    Ex, Ey = np.nan_to_num(f[keys[0]]), np.nan_to_num(f[keys[1]])
    k = np.argmax(np.abs(Ex) ** 2 + np.abs(Ey) ** 2)
    ref = Ex.ravel()[k] if abs(Ex.ravel()[k]) >= abs(Ey.ravel()[k]) else Ey.ravel()[k]
    ph = np.conj(ref) / abs(ref) if abs(ref) > 0 else 1.0
    U, V = np.real(f[keys[0]][::s, ::s] * ph), np.real(f[keys[1]][::s, ::s] * ph)
    mag = np.nanmax(np.hypot(U, V)) or 1.0
    L = 0.9 * s * (f["x"][1] - f["x"][0]) / mag
    xs, ys = [], []
    for x0, y0, u, v in zip(X.ravel(), Y.ravel(), U.ravel(), V.ravel()):
        if not np.isfinite(u) or np.hypot(u, v) < 0.05 * mag:
            continue
        x1, y1 = x0 + L * u, y0 + L * v
        ang = np.arctan2(v, u)
        h = 0.3 * L * np.hypot(u, v)
        xs += [x0, x1, np.nan, x1, x1 - h * np.cos(ang - 0.4), np.nan, x1, x1 - h * np.cos(ang + 0.4), np.nan]
        ys += [y0, y1, np.nan, y1, y1 - h * np.sin(ang - 0.4), np.nan, y1, y1 - h * np.sin(ang + 0.4), np.nan]
    return xs, ys


def cuts_figure(f: dict[str, np.ndarray], z: np.ndarray, cut_x: float | None, cut_y: float | None, label: str = "",
                height: int = 280) -> go.Figure:
    """Line cuts of a map: along x at y = cut_y and along y at x = cut_x (nearest grid line)."""
    from plotly.subplots import make_subplots

    z = np.real(np.asarray(z)).astype(float)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09)
    if cut_y is not None:
        j = int(np.argmin(np.abs(f["y"] - cut_y)))
        fig.add_trace(go.Scatter(x=f["x"], y=z[j, :], mode="lines", line=dict(color=PALETTE[0], width=2),
                                 name=f"{axis_names(f)[3]} = {f['y'][j]:.4g} µm"), row=1, col=1)
        _mark_interfaces(fig, f["x"], f.get("region_tag")[j, :] if "region_tag" in f else None, 1)
    if cut_x is not None:
        i = int(np.argmin(np.abs(f["x"] - cut_x)))
        fig.add_trace(go.Scatter(x=f["y"], y=z[:, i], mode="lines", line=dict(color=PALETTE[1], width=2),
                                 name=f"{axis_names(f)[2]} = {f['x'][i]:.4g} µm"), row=1, col=2)
        _mark_interfaces(fig, f["y"], f.get("region_tag")[:, i] if "region_tag" in f else None, 2)
    xt, yt, _, _ = axis_names(f)
    fig.update_xaxes(title=xt, row=1, col=1)
    fig.update_xaxes(title=yt, row=1, col=2)
    fig.update_yaxes(title=label, row=1, col=1)
    _layout(fig, "", height=height)
    fig.update_layout(legend=dict(orientation="h", x=0, y=1.14), margin=dict(t=34))
    return fig


def _mark_interfaces(fig: go.Figure, coord: np.ndarray, tags: np.ndarray | None, col: int) -> None:
    if tags is None:
        return
    for k in np.nonzero(tags[1:] != tags[:-1])[0][:40]:
        fig.add_vline(x=0.5 * (coord[k] + coord[k + 1]), line=dict(color="#aab2bd", width=1, dash="dot"), row=1, col=col)


def sweep_figure(rows: list[dict[str, Any]], x: str, y: str, by: str | None = None, title: str = "",
                 height: int = 520) -> go.Figure:
    """Curves of ``y`` against ``x`` from a long table, one curve per value of ``by``."""
    fig = go.Figure()
    groups: dict[Any, list[tuple[float, float]]] = {}
    for r in rows:
        if r.get(x) is None or r.get(y) is None:
            continue
        groups.setdefault(r.get(by) if by else "", []).append((float(r[x]), float(r[y])))
    keys = sorted(groups, key=lambda k: (isinstance(k, str), k))
    many = len(keys) > 10
    for i, k in enumerate(keys):
        pts = sorted(groups[k])
        if many:  # sequential colours for a family of curves
            t = i / max(len(keys) - 1, 1)
            color = f"hsl({int(255 - 215 * t)}, 70%, {int(38 + 14 * t)}%)"
        else:
            color = PALETTE[i % len(PALETTE)]
        name = "" if not by else (f"{label(by)} = {k:g}" if isinstance(k, (int, float)) else str(k))
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2), marker=dict(size=5), showlegend=bool(by)))
    if y in ("beta2_ps2_per_km", "D_ps_per_nm_km", "beta3_ps3_per_km", "beta4_ps4_per_km"):
        fig.add_hline(y=0, line=dict(color="grey", width=1, dash="dot"))
    fig.update_xaxes(title=label(x))
    fig.update_yaxes(title=label(y))
    return _layout(fig, title, height=height)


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
        # customdata per point: [solve, mode, tracked, wavelength], so a click can find the point's fields
        nan = np.full(len(xv), np.nan)
        cd = np.column_stack([d.get("_solve", nan), d.get("_mode", nan), d.get("_tracked", nan),
                              d.get("wavelength_um", nan)])[o]
        hx = ("f = %{x:.4f} THz (λ = %{customdata[3]:.5f} µm)" if x == "frequency_THz" else "λ = %{x:.5f} µm")
        fig.add_trace(go.Scatter(x=xv[o], y=yv[o], mode="lines+markers", name=name, customdata=cd,
                                 hovertemplate=hx + "<br>%{y:.6g}<extra>" + name + "</extra>",
                                 line=dict(color=PALETTE[i % len(PALETTE)]), marker=dict(size=5)))
    if y in ("beta2_ps2_per_km", "D_ps_per_nm_km", "beta3_ps3_per_km", "beta4_ps4_per_km"):
        fig.add_hline(y=0, line=dict(color="grey", width=1, dash="dot"))
    fig.update_xaxes(title=label(x))
    fig.update_yaxes(title=label(y))
    return _layout(fig, title, height=480)


FAMILY_COLORS = {"L": "#1f77b4", "T": "#d62728", "F": "#2ca02c", "n2": "#ff7f0e", "n3": "#9467bd", "n4": "#8c564b",
                 "mode": "#7f7f7f"}


def acoustic_dispersion_figure(rows: list[dict[str, Any]], y: str = "frequency_GHz", selected: int | None = None,
                               title: str = "", height: int = 480, x: str = "q_per_um") -> go.Figure:
    """Elastic modes against the axial wavenumber q (or ``x="azimuthal_order"`` in cylindrical
    coordinates), one colour per family (L, T, F, n2, ...)."""
    fig = go.Figure()
    xlab, xhov = ("azimuthal order m", "m = %{x:g}") if x == "azimuthal_order" else ("axial wavenumber q (1/µm)",
                                                                                      "q = %{x:.4g} /µm")
    fams = sorted({r.get("family") or "mode" for r in rows}, key=lambda k: list(FAMILY_COLORS).index(k)
                  if k in FAMILY_COLORS else 99)
    names = {"L": "L (n = 0)", "T": "T (n = 0, torsional)", "F": "F (n = 1, flexural)"}
    for fam in fams:
        sub = [(i, r) for i, r in enumerate(rows) if (r.get("family") or "mode") == fam and r.get(y) is not None]
        if not sub:
            continue
        fig.add_trace(go.Scatter(
            x=[r[x] for _, r in sub], y=[r[y] for _, r in sub], mode="markers",
            name=names.get(fam, f"n = {fam[1:]}" if fam.startswith("n") and fam[1:].isdigit() else fam),
            marker=dict(size=7, color=FAMILY_COLORS.get(fam, "#7f7f7f"), line=dict(width=0)),
            customdata=[[i, r["mode"], r.get("phase_velocity_m_per_s") or np.nan, r.get("group_velocity_m_per_s") or np.nan]
                        for i, r in sub],
            hovertemplate=xhov + "<br>%{y:.6g}<br>mode %{customdata[1]}<br>v_p = %{customdata[2]:.1f} m/s"
                          "<br>v_g = %{customdata[3]:.1f} m/s<extra></extra>"))
    if selected is not None and 0 <= selected < len(rows) and rows[selected].get(y) is not None:
        r = rows[selected]
        fig.add_trace(go.Scatter(x=[r[x]], y=[r[y]], mode="markers", name="selected", hoverinfo="skip",
                                 marker=dict(size=15, color="rgba(0,0,0,0)", line=dict(width=2, color=INK))))
    fig.update_xaxes(title=xlab)
    fig.update_yaxes(title=label(y), type="log" if y in ("quality_factor", "loss_dB_per_cm") else None)
    return _layout(fig, title, height=height)


def dint_figure(res: dict[str, Any], reference: dict[str, Any] | None = None) -> go.Figure:
    """D_int(mu), exact and Taylor; ``reference`` (e.g. the D_int the run saved, at its own pump)
    is drawn faintly underneath for comparison."""
    mu = np.asarray(res["mu"], float)
    fig = go.Figure()
    if reference is not None and reference.get("Dint_over_2pi_GHz_exact") is not None:
        pr = reference.get("pump_wavelength_um")
        fig.add_trace(go.Scatter(x=np.asarray(reference["mu"], float),
                                 y=np.asarray(reference["Dint_over_2pi_GHz_exact"], float), mode="markers",
                                 name="as run" + (f" (pump {float(pr):.5g} µm)" if pr is not None else ""),
                                 marker=dict(size=5, color="#c3cad5"), hoverinfo="skip"))
    if res.get("Dint_over_2pi_GHz_exact") is not None:
        fig.add_trace(go.Scatter(x=mu, y=np.asarray(res["Dint_over_2pi_GHz_exact"], float), mode="markers",
                                 name="exact (from sweep)", marker=dict(color=PALETTE[0]),
                                 hovertemplate="µ = %{x}<br>D<sub>int</sub>/2π = %{y:.5g} GHz<extra></extra>"))
    if res.get("Dint_over_2pi_GHz_taylor") is not None:
        fig.add_trace(go.Scatter(x=mu, y=np.asarray(res["Dint_over_2pi_GHz_taylor"], float), mode="lines",
                                 name="Taylor (D2, D3)", line=dict(color=PALETTE[1])))
    fig.add_hline(y=0, line=dict(color="grey", width=1, dash="dot"))
    fig.update_xaxes(title="relative mode number µ")
    fig.update_yaxes(title="D<sub>int</sub>/2π (GHz)")
    t = []
    for k, unit in (("FSR_GHz", "GHz"), ("D2_over_2pi_Hz", "Hz"), ("pump_wavelength_um", "µm")):
        if res.get(k) is not None:
            t.append(f"{k.replace('_over_2pi', '/2π').split('_')[0]} = {float(res[k]):.5g} {unit}")
    return _layout(fig, "Integrated dispersion · " + ", ".join(t), height=480)


def mark_pump(fig: go.Figure, pump_wavelength_um: float, x: str = "wavelength_um") -> go.Figure:
    """Dashed vertical line at the pump on a dispersion plot (wavelength or frequency axis)."""
    xv = float(pump_wavelength_um) if x == "wavelength_um" else C_UM_THZ / float(pump_wavelength_um)
    fig.add_vline(x=xv, line=dict(color="#e45756", width=1.5, dash="dash"),
                  annotation=dict(text="pump", font=dict(size=11, color="#e45756")), annotation_position="top")
    return fig


# ----------------------------------------------------------------------------- crystal axes
def axes_figure(R: np.ndarray, title: str = "", cylindrical: bool = False) -> go.Figure:
    """Crystal axes X, Y, Z (columns of R) drawn in the lab frame (x, y = wafer normal, z = propagation);
    ``cylindrical``: the same frame named as the local cylindrical one at φ = 0 (x = r, y = z axis, z = φ)."""
    fig = go.Figure()
    lab = np.eye(3)
    names = ("r", "z (axis)", "φ") if cylindrical else tuple("xyz")
    for i, (n, c) in enumerate(zip(names, ("#999", "#999", "#999"))):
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
    titles = (("r", "φ (at φ = 0)", "z (rotation axis)") if cylindrical
              else ("x", "z (propagation)", "y (wafer normal)"))
    fig.update_layout(scene=dict(xaxis_title=titles[0], yaxis_title=titles[1], zaxis_title=titles[2],
                                 aspectmode="cube", xaxis=dict(range=[-1.3, 1.3]), yaxis=dict(range=[-1.3, 1.3]),
                                 zaxis=dict(range=[-1.3, 1.3]), camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9))),
                      title=title, height=460, margin=dict(l=0, r=0, t=40, b=0), legend=dict(x=0, y=0))
    return fig


def _box_mesh(x0, x1, y0, y1, z0, z1, color, name, opacity=0.35):
    """A box as a Mesh3d in plot coordinates (lab x, lab z, lab y)."""
    X = [x0, x1, x1, x0, x0, x1, x1, x0]
    Y = [y0, y0, y1, y1, y0, y0, y1, y1]
    Z = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]
    # plot axes: (lab x, lab z, lab y), so the wafer normal / rotation axis points up
    return go.Mesh3d(x=X, y=Z, z=Y, i=i, j=j, k=k, color=color, opacity=opacity, name=name, showlegend=True,
                     hoverinfo="name", flatshading=True)


def _triad(fig, origin, R, scale, names, colors, legend, width=7, prefix="crystal", group_name=None):
    """Arrows along the columns of R (lab coordinates) from ``origin`` (lab), drawn in plot axes."""
    o = np.asarray(origin, float)
    for i, (n, c) in enumerate(zip(names, colors)):
        v = o + scale * np.asarray(R)[:, i]
        fig.add_trace(go.Scatter3d(x=[o[0], v[0]], y=[o[2], v[2]], z=[o[1], v[1]], mode="lines+text",
                                   text=["", n], textfont=dict(color=c, size=12), line=dict(color=c, width=width),
                                   name=group_name or f"{prefix} {n}", showlegend=legend and (group_name is None or i == 0),
                                   legendgroup=prefix if group_name else f"{prefix}{n}", hoverinfo="name"))
        d = v - o
        fig.add_trace(go.Cone(x=[v[0]], y=[v[2]], z=[v[1]], u=[d[0]], v=[d[2]], w=[d[1]], sizemode="absolute",
                              sizeref=0.25 * scale, anchor="tip", colorscale=[[0, c], [1, c]], showscale=False,
                              hoverinfo="skip", legendgroup=prefix if group_name else f"{prefix}{n}"))


CRYSTAL_COLORS = ("#E45756", "#54A24B", "#4C78A8")


def orientation_schematic(R: np.ndarray, cylindrical: dict[str, Any] | None = None, title: str = "") -> go.Figure:
    """The structure in 3D with the crystal axes (columns of R, lab frame) drawn on it.

    Cartesian: a straight waveguide along the propagation direction z, wafer normal y up.
    Cylindrical: a ring about the rotation axis (lab y, up), the phi = 0 meridional half-plane (the
    mesh cross-section, where the tensors are evaluated: lab x = r, y = z, z = phi) highlighted, the
    local (r, phi, z) frame there, and the crystal axes at four azimuths: the same everywhere for
    ``tensor_frame: lab`` (fixed crystal), turning with phi for ``local``.
    """
    fig = go.Figure()
    R = np.asarray(R, float)
    xyz = ("X", "Y", "Z (c)")
    if cylindrical is None:
        fig.add_trace(_box_mesh(-0.5, 0.5, -0.2, 0.2, -1.6, 1.6, "#9db4cc", "waveguide (core)"))
        fig.add_trace(_box_mesh(-1.6, 1.6, -0.75, -0.2, -1.6, 1.6, "#d9dee5", "substrate", opacity=0.18))
        # cross-section plane z = 0 (the mesh)
        fig.add_trace(go.Mesh3d(x=[-1.6, 1.6, 1.6, -1.6], y=[0, 0, 0, 0], z=[-0.75, -0.75, 0.75, 0.75], i=[0, 0],
                                j=[1, 2], k=[2, 3], color="#f2b134", opacity=0.18, name="cross-section (mesh) z = 0",
                                showlegend=True, hoverinfo="name"))
        _triad(fig, (-1.5, -0.75, -1.5), np.eye(3), 0.6, ("x", "y (wafer normal)", "z (propagation)"), ("#666",) * 3,
               True, width=3, prefix="lab", group_name="lab axes x, y, z")
        _triad(fig, (0, 0.2, 0), R, 1.0, xyz, CRYSTAL_COLORS, True)
        note = "Crystal axes on the straight guide: propagation along lab z, wafer normal y"
        rng = 1.7
    else:
        frame = str(cylindrical.get("tensor_frame", "lab")).lower()
        r0, w, h = 1.3, 0.35, 0.3
        ph = np.linspace(0, 2 * np.pi, 73)
        # ring: outer, inner, top, bottom surfaces as a swept rectangle
        corners = [(r0 - w / 2, -h / 2), (r0 + w / 2, -h / 2), (r0 + w / 2, h / 2), (r0 - w / 2, h / 2)]
        X, Y, Z = [], [], []
        for p in ph:
            for rr, yy in corners:
                X.append(rr * np.cos(p)); Y.append(yy); Z.append(rr * np.sin(p))
        I, J, K = [], [], []
        n = len(corners)
        for a in range(len(ph) - 1):
            for c in range(n):
                p0, p1 = a * n + c, a * n + (c + 1) % n
                q0, q1 = p0 + n, p1 + n
                I += [p0, p0]; J += [p1, q1]; K += [q1, q0]
        fig.add_trace(go.Mesh3d(x=X, y=Z, z=Y, i=I, j=J, k=K, color="#9db4cc", opacity=0.45, name="ring (body of revolution)",
                                showlegend=True, hoverinfo="name", flatshading=True))
        # rotation axis
        fig.add_trace(go.Scatter3d(x=[0, 0], y=[0, 0], z=[-0.9, 1.1], mode="lines+text", text=["", "rotation axis z"],
                                   line=dict(color="#555", width=4, dash="dash"), name="rotation axis (lab y = z)",
                                   showlegend=True, hoverinfo="name"))
        # phi = 0 meridional half-plane (lab z = 0, x >= 0): the mesh cross-section
        fig.add_trace(go.Mesh3d(x=[0, 2.0, 2.0, 0], y=[0, 0, 0, 0], z=[-0.6, -0.6, 0.6, 0.6], i=[0, 0], j=[1, 2],
                                k=[2, 3], color="#f2b134", opacity=0.4, showlegend=True, hoverinfo="name",
                                name="φ = 0 half-plane: mesh cross-section, tensors evaluated here"))
        # azimuth arrow (direction of +phi and of propagation for m > 0)
        pa = np.linspace(-0.35, 0.9, 30)
        fig.add_trace(go.Scatter3d(x=1.95 * np.cos(pa), y=1.95 * np.sin(pa), z=0 * pa + 0.45, mode="lines",
                                   line=dict(color="#f2b134", width=5), name="+φ (mode exp(imφ), m > 0)",
                                   showlegend=True, hoverinfo="name"))
        # local cylindrical frame at phi = 0: r = lab x, phi = lab z, z = lab y
        _triad(fig, (r0 + 0.45, -0.45, 0), np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float), 0.45,
               ("r", "φ", "z"), ("#333",) * 3, True, width=4, prefix="local", group_name="local (r, φ, z) at φ = 0")
        Rs = []
        for k, p in enumerate((0.0, np.pi / 2, np.pi, 3 * np.pi / 2)):
            c, s_ = np.cos(p), np.sin(p)
            Q = np.array([[c, 0, -s_], [0, 1, 0], [s_, 0, c]])  # rotation about the axis taking phi = 0 to phi
            Rk = Q @ R if frame == "local" else R
            Rs.append(Rk)
            _triad(fig, (r0 * c, 0, r0 * s_), Rk, 0.55 if k else 0.8, xyz, CRYSTAL_COLORS, k == 0,
                   width=7 if k == 0 else 4)
        note = ("Crystal fixed (tensor_frame: lab): the same axes at every φ, so they must be symmetric about the "
                "rotation axis" if frame != "local" else
                "Crystal co-rotating (tensor_frame: local): the axes turn with φ")
        rng = 1.75
    hide = dict(showticklabels=False, showgrid=False, zeroline=False, showbackground=False, title="")
    fig.update_layout(
        scene=dict(aspectmode="cube", xaxis=dict(range=[-rng, rng], **hide), yaxis=dict(range=[-rng, rng], **hide),
                   zaxis=dict(range=[-rng, rng], **hide), camera=dict(eye=dict(x=0.95, y=-1.15, z=0.7))),
        title=dict(text=(title + "<br>" if title else "") + f"<span style='font-size:11px'>{note}</span>"),
        height=520, margin=dict(l=0, r=0, t=60, b=0),
        legend=dict(x=0.0, xanchor="left", y=0.92, font=dict(size=10), bgcolor="rgba(255,255,255,0.8)"))
    fig.update_scenes(domain=dict(x=[0.3, 1.0], y=[0.0, 1.0]))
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


# ----------------------------------------------------------------------------- fields on the triangulation
VOID_FILL = "#e4e7ec"
VOID_HATCH = "#9aa3af"
VOID_NAME = "no material (void)"


def hatch_segments(tri_xy: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal hatch lines (x - y = const) clipped to the triangles ``tri_xy`` (V, 3, 2); NaN separated."""
    tri_xy = np.asarray(tri_xy, float)
    if len(tri_xy) == 0 or spacing <= 0:
        return np.zeros(0), np.zeros(0)
    s = tri_xy[..., 0] - tri_xy[..., 1]  # (V, 3)
    lo, hi = s.min(axis=1), s.max(axis=1)
    cs = np.arange(np.floor(lo.min() / spacing) * spacing, hi.max() + spacing, spacing)
    xs, ys = [], []
    for c in cs:
        k = np.nonzero((lo < c) & (hi > c))[0]
        if not len(k):
            continue
        T, S = tri_xy[k], s[k]
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            sa, sb = S[:, a], S[:, b]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (c - sa) / (sb - sa)
            ok = (t >= 0) & (t <= 1) & np.isfinite(t)
            p = T[:, a] + np.where(ok, t, np.nan)[:, None] * (T[:, b] - T[:, a])
            pts.append(p)
        P = np.stack(pts, axis=1)  # (n, 3, 2), two finite crossings per triangle
        fin = np.isfinite(P[..., 0])
        good = fin.sum(axis=1) >= 2
        P, fin = P[good], fin[good]
        order = np.argsort(~fin, axis=1, kind="stable")[:, :2]
        A = P[np.arange(len(P)), order[:, 0]]
        B = P[np.arange(len(P)), order[:, 1]]
        xs.append(np.c_[A[:, 0], B[:, 0], np.full(len(A), np.nan)].ravel())
        ys.append(np.c_[A[:, 1], B[:, 1], np.full(len(A), np.nan)].ravel())
    if not xs:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(xs), np.concatenate(ys)


def _segments_xy(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seg = np.asarray(seg, float).reshape(-1, 2, 2)
    n = len(seg)
    return (np.c_[seg[:, 0, 0], seg[:, 1, 0], np.full(n, np.nan)].ravel(),
            np.c_[seg[:, 0, 1], seg[:, 1, 1], np.full(n, np.nan)].ravel())


def colour_range(z: np.ndarray, scale: str = "linear", zmin: float | None = None, zmax: float | None = None,
                 symmetric: bool = False, normalise: bool = False, db_floor: float = -40.0,
                 label: str = "") -> tuple[np.ndarray, float, float, bool, str]:
    """Shared colour-scale logic of the grid and mesh maps: returns (z, lo, hi, signed, label)."""
    z = np.real(np.asarray(z)).astype(float)
    peak = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 0.0
    signed = bool(np.nanmin(z) < -1e-12 * (peak or 1.0)) if peak else False
    if scale == "dB":
        with np.errstate(divide="ignore", invalid="ignore"):
            z = 10 * np.log10(np.abs(z) / (peak or 1.0))
        z = np.maximum(z, db_floor)
        label = f"{label} (dB re peak)"
        lo, hi, signed = db_floor, 0.0, False
    else:
        if normalise and peak:
            z = z / peak
            label = f"{label} / peak"
            peak = 1.0
        if symmetric or (signed and zmin is None and zmax is None):
            lo, hi = -peak, peak
        else:
            lo, hi = (float(np.nanmin(z)), float(np.nanmax(z))) if peak else (0.0, 1.0)
    if zmin is not None:
        lo = float(zmin)
    if zmax is not None:
        hi = float(zmax)
    if hi <= lo:
        hi = lo + 1.0
    return z, float(lo), float(hi), signed, label


def mesh_map_figure(v: dict[str, np.ndarray], z: np.ndarray, label: str = "", title: str = "", cmap: str | None = None,
                    scale: str = "linear", zmin: float | None = None, zmax: float | None = None, symmetric: bool = False,
                    normalise: bool = False, db_floor: float = -40.0, flat: bool = False, outlines: bool = True,
                    show_void: bool = True, arrows: tuple[list, list] | None = None, window: tuple | None = None,
                    cut_x: float | None = None, cut_y: float | None = None, height: int = 560) -> go.Figure:
    """A colour map drawn directly on the FEM triangulation (no resampling).

    ``v`` is :func:`capivarax.ui.model.mesh_view` output and ``z`` one value per point.  Each
    sub-triangle is coloured by linear interpolation of its three point values (``flat``: one colour
    per sub-triangle, the mean).  Void cells (regions left out of the solve, no material) are drawn
    grey and hatched; ``arrows`` are ready-made line segments (x, y lists).
    """
    z, lo, hi, signed, label = colour_range(z, scale, zmin, zmax, symmetric, normalise, db_floor, label)
    if cmap is None or cmap == "auto":
        cmap = "RdBu_r" if (signed or symmetric) and scale != "dB" else "Inferno"
    dark = cmap in ("Inferno", "Magma", "Viridis", "Turbo", "Cividis", "Hot", "Twilight")
    x, y, tri = v["x"], v["y"], np.asarray(v["tri"])
    xt, yt, xn, yn = axis_names(v)
    hover = f"{xn} = %{{x:.4f}} µm<br>{yn} = %{{y:.4f}} µm<br>%{{intensity:.5g}}<extra></extra>"
    good = np.all(np.isfinite(z[tri]), axis=1)
    tri = tri[good]
    zz = np.where(np.isfinite(z), z, lo)
    ink = "#e8ecf2" if dark else "#333a44"  # scatter3d lines take no rgba
    lighting = dict(ambient=1.0, diffuse=0.0, specular=0.0, roughness=1.0, fresnel=0.0)
    fig = go.Figure()
    common = dict(colorscale=cmap, cmin=lo, cmax=hi, flatshading=True, lighting=lighting, showscale=True,
                  colorbar=dict(title=dict(text=label, side="right"), thickness=14, len=0.9, outlinewidth=0))
    if flat:
        fig.add_trace(go.Mesh3d(x=x, y=y, z=np.zeros_like(x), i=tri[:, 0], j=tri[:, 1], k=tri[:, 2],
                                intensity=zz[tri].mean(axis=1), intensitymode="cell", name=label,
                                hovertemplate=hover,
                                **common))
    else:
        fig.add_trace(go.Mesh3d(x=x, y=y, z=np.zeros_like(x), i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], intensity=zz,
                                name=label,
                                hovertemplate=hover,
                                **common))
    xr = [float(np.nanmin(x)), float(np.nanmax(x))]
    yr = [float(np.nanmin(y)), float(np.nanmax(y))]
    vo = np.asarray(v.get("void", np.zeros((0, 3, 2))), float)
    if len(vo):
        xr = [min(xr[0], float(vo[..., 0].min())), max(xr[1], float(vo[..., 0].max()))]
        yr = [min(yr[0], float(vo[..., 1].min())), max(yr[1], float(vo[..., 1].max()))]
    ed = np.asarray(v.get("edges", np.zeros((0, 2, 2))), float)
    if len(ed):
        xr = [min(xr[0], float(ed[..., 0].min())), max(xr[1], float(ed[..., 0].max()))]
        yr = [min(yr[0], float(ed[..., 1].min())), max(yr[1], float(ed[..., 1].max()))]
    lift = 1e-3 * max(xr[1] - xr[0], yr[1] - yr[0])
    if show_void and len(vo):
        n = len(vo)
        pv = vo.reshape(-1, 2)
        fig.add_trace(go.Mesh3d(x=pv[:, 0], y=pv[:, 1], z=np.zeros(len(pv)), i=np.arange(n) * 3, j=np.arange(n) * 3 + 1,
                                k=np.arange(n) * 3 + 2, color=VOID_FILL, flatshading=True, lighting=lighting,
                                name=VOID_NAME, showlegend=True, hovertemplate=f"{VOID_NAME}<extra></extra>"))
        hx, hy = hatch_segments(vo, max(xr[1] - xr[0], yr[1] - yr[0]) / 70)
        if len(hx):
            fig.add_trace(go.Scatter3d(x=hx, y=hy, z=np.full(len(hx), lift), mode="lines", hoverinfo="skip",
                                       line=dict(color=VOID_HATCH, width=1.5), name=VOID_NAME, showlegend=False))
    if outlines and len(ed):
        ex, ey = _segments_xy(ed)
        fig.add_trace(go.Scatter3d(x=ex, y=ey, z=np.full(len(ex), 2 * lift), mode="lines", hoverinfo="skip",
                                   line=dict(color=ink if not len(vo) else "#28303c", width=2),
                                   name="region boundaries", showlegend=False))
    if arrows is not None and len(arrows[0]):
        ax, ay = np.asarray(arrows[0], float), np.asarray(arrows[1], float)
        fig.add_trace(go.Scatter3d(x=ax, y=ay, z=np.full(len(ax), 3 * lift), mode="lines", hoverinfo="skip",
                                   line=dict(color="#39d5ff" if dark else "#0b6", width=2), showlegend=False))
    if window:
        wx0, wx1, wy0, wy1 = window
        xr = [wx0 if wx0 is not None else xr[0], wx1 if wx1 is not None else xr[1]]
        yr = [wy0 if wy0 is not None else yr[0], wy1 if wy1 is not None else yr[1]]
    for val, axis in ((cut_x, "x"), (cut_y, "y")):
        if val is not None:
            lx, ly = ([val, val], yr) if axis == "x" else (xr, [val, val])
            fig.add_trace(go.Scatter3d(x=lx, y=ly, z=[3 * lift] * 2, mode="lines", hoverinfo="skip", showlegend=False,
                                       line=dict(color="#7CFC00" if dark else "#d62728", width=2, dash="dot")))
    for tr in fig.data:  # scatter3d breaks lines only at None (NaN in typed arrays draws nothing)
        if tr.type == "scatter3d":
            tr.x = [None if not np.isfinite(a) else float(a) for a in tr.x]
            tr.y = [None if not np.isfinite(a) else float(a) for a in tr.y]
            tr.z = [None if a is None else float(b) for a, b in zip(tr.x, tr.z)]
    w, h = xr[1] - xr[0], yr[1] - yr[0]
    big = 2.1 if 0.6 < w / h < 1.6 else 1.7  # wide or tall sections: keep the box inside the pane
    ax = dict(showline=True, linecolor="#b8c0cc", mirror=True, ticks="outside", tickcolor="#b8c0cc", gridcolor=GRID,
              zeroline=False, showbackground=False, showspikes=False)
    fig.update_layout(scene=dict(
        xaxis=dict(title=xt, range=xr, tickangle=0, **ax), yaxis=dict(title=yt, range=yr, tickangle=0, **ax),
        zaxis=dict(visible=False, range=[-lift, 4 * lift]),
        aspectmode="manual", aspectratio=dict(x=big if w >= h else big * w / h, y=big * h / w if w >= h else big, z=0.01),
        camera=dict(eye=dict(x=0, y=0, z=1.6), up=dict(x=0, y=1, z=0), center=dict(x=0, y=0, z=0),
                    projection=dict(type="orthographic")),
        dragmode="pan"), scene_bgcolor="white")
    _layout(fig, title, height=height)
    fig.update_layout(margin=dict(l=8, r=8, t=44 if title else 8, b=8),
                      legend=dict(x=0.0, y=0.0, xanchor="left", yanchor="bottom", bgcolor="rgba(255,255,255,0.8)"))
    return fig


def mesh_components_figure(v: dict[str, np.ndarray], names: tuple[str, ...] | None = None,
                           title: str = "", height: int = 330) -> go.Figure:
    """Small maps of several quantities on the triangulation (one flat colour per sub-triangle);
    by default |E| of each component and the Poynting flux (:func:`component_names`)."""
    from plotly.subplots import make_subplots

    names = tuple(names or component_names(v))
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, horizontal_spacing=0.01,
                        specs=[[{"type": "scene"}] * len(names)])
    tri = np.asarray(v["tri"])
    x, y = v["x"], v["y"]
    w, h = np.ptp(x) or 1.0, np.ptp(y) or 1.0
    for c, q in enumerate(names):
        if q.startswith("|") and q.endswith("|"):
            z = np.abs(v[q[1:-1]])
        elif q in ("Sz", "Sphi"):
            z = poynting(v)
        else:
            z = np.real(v[q])
        zc = np.nan_to_num(np.real(z))[tri].mean(axis=1)
        fig.add_trace(go.Mesh3d(x=x, y=y, z=np.zeros_like(x), i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], intensity=zc,
                                intensitymode="cell", colorscale="Inferno", showscale=False, flatshading=True,
                                lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0), hoverinfo="skip"), row=1, col=c + 1)
        sc = "scene" if c == 0 else f"scene{c + 1}"
        fig.layout[sc].update(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                              aspectmode="manual", aspectratio=dict(x=2.2 if w >= h else 2.2 * w / h,
                                                                    y=2.2 * h / w if w >= h else 2.2, z=0.01),
                              camera=dict(eye=dict(x=0, y=0, z=1.6), up=dict(x=0, y=1, z=0),
                                          projection=dict(type="orthographic")), dragmode="pan")
    fig.update_layout(title=title, template="plotly_white", height=height, margin=dict(l=4, r=4, t=50, b=4),
                      font=dict(family=FONT, size=12, color=INK))
    return fig


def mesh_stats(v: dict[str, np.ndarray], z: np.ndarray) -> dict[str, float]:
    """Integral (exact for the piecewise-linear map), peak value and its location, on the triangulation."""
    x, y, tri = v["x"], v["y"], np.asarray(v["tri"])
    z = np.real(np.asarray(z, complex if np.iscomplexobj(z) else float)).astype(float)
    a = 0.5 * np.abs((x[tri[:, 1]] - x[tri[:, 0]]) * (y[tri[:, 2]] - y[tri[:, 0]])
                     - (x[tri[:, 2]] - x[tri[:, 0]]) * (y[tri[:, 1]] - y[tri[:, 0]]))
    zz = np.nan_to_num(z)
    k = int(np.argmax(np.abs(zz)))
    return {"integral": float((a * zz[tri].mean(axis=1)).sum()), "area": float(a.sum()), "peak": float(z[k]),
            "x_peak": float(x[k]), "y_peak": float(y[k]), "min": float(np.nanmin(z)), "max": float(np.nanmax(z)),
            "triangles": int(len(tri))}


BC_COLORS = {"free": "#2f7bd8", "fixed": "#d62728"}


def boundary_figure(m: dict[str, np.ndarray], solid_cell: np.ndarray, ends: np.ndarray, rows: list[dict[str, Any]],
                    title: str = "", height: int = 560) -> go.Figure:
    """Pick boundary segments: the solid surface, one coloured line per segment (blue free, red
    clamped) and a pick marker on every surface facet (``customdata`` = segment index).  Click a
    segment or drag a box / lasso over several."""
    p, t = m["points"][:, :2], m["triangles"]
    solid_cell = np.asarray(solid_cell, bool)
    fig = go.Figure()
    # solid cells: light mesh; void: hatched
    ts = t[solid_cell]
    if len(ts):
        e = np.unique(np.sort(np.vstack([ts[:, [0, 1]], ts[:, [1, 2]], ts[:, [2, 0]]]), axis=1), axis=0)
        xs, ys = _segments_xy(p[e])
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(width=0.6, color="#b9c6d6"), name="solid (mesh)",
                                   hoverinfo="skip"))
    tv = t[~solid_cell]
    if len(tv):
        hx, hy = hatch_segments(p[tv], max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) / 70)
        fig.add_trace(go.Scattergl(x=hx, y=hy, mode="lines", line=dict(width=1, color=VOID_HATCH), name=VOID_NAME,
                                   hoverinfo="skip"))
    for cond in ("free", "fixed"):
        segs = [r for r in rows if r["condition"] == cond]
        if not segs:
            continue
        xs, ys = _segments_xy(np.concatenate([ends[r["facets"]] for r in segs]))
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", hoverinfo="skip",
                                   line=dict(width=5 if cond == "fixed" else 3, color=BC_COLORS[cond]),
                                   name="clamped (fixed)" if cond == "fixed" else "free (traction-free)"))
    mx, my, cd, col = [], [], [], []
    for i, r in enumerate(rows):
        mid = ends[r["facets"]].mean(axis=1)
        mx.append(mid[:, 0])
        my.append(mid[:, 1])
        cd += [[i, r["curve"], r["condition"], r["length"]]] * len(mid)
        col += [BC_COLORS[r["condition"]]] * len(mid)
    if mx:
        fig.add_trace(go.Scatter(
            x=np.concatenate(mx), y=np.concatenate(my), mode="markers", name="pick", showlegend=False,
            marker=dict(size=9, color=col, opacity=0.25, line=dict(width=0)), customdata=cd,
            selected=dict(marker=dict(opacity=0.9, size=11)), unselected=dict(marker=dict(opacity=0.25)),
            hovertemplate="segment %{customdata[0]} (%{customdata[2]})<br>length %{customdata[3]:.4g} µm"
                          "<br>click to set, drag a box to select several<extra></extra>"))
    fig.update_xaxes(title="x (µm)")
    fig.update_yaxes(title="y (µm)")
    _layout(fig, title, equal=True, height=height)
    fig.update_layout(dragmode="select", clickmode="event+select",
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
    return fig


# ----------------------------------------------------------------------------- Brillouin gain
#: colours and names of the gain methods (as capivarax.plotting.GAIN_STYLES)
GAIN_METHOD_STYLES = {"energy": ("#7f7f7f", "energy-normalised"), "modal": ("#1f77b4", "left/right modal"),
                      "driven": ("#d62728", "driven")}


def gain_spectrum_figure(f: np.ndarray, G: np.ndarray, rows: list[dict[str, Any]], selected: int | None = None,
                         log: bool = True, title: str = "", height: int = 420,
                         curves: dict[str, tuple[np.ndarray, np.ndarray]] | None = None, used: str | None = None,
                         peak_key: str = "G_peak_per_W_per_m") -> go.Figure:
    """Brillouin gain spectrum G(f) (1/(W m)) with one marker per acoustic mode at its peak (click to pick).
    ``curves`` ({method: (f, G)}) overlays the gain methods (energy-normalised, left/right modal, driven),
    ``used`` drawn thick; ``peak_key``: the row value used for the markers."""
    fig = go.Figure()
    if curves:
        order = [m for m in ("energy", "modal", "driven") if m in curves and m != used] + ([used] if used in curves else [])
        for m in order:
            fx, gx = curves[m]
            col, lab = GAIN_METHOD_STYLES.get(m, (PALETTE[0], m))
            u = m == used
            fig.add_trace(go.Scatter(
                x=fx, y=gx, mode="lines+markers" if m == "driven" and len(fx) < 600 else "lines",
                name=lab + (" (used)" if u else ""), marker=dict(size=3, color=col),
                line=dict(color=col, width=2.4 if u else 1.2, dash="solid" if u or m != "energy" else "dash"),
                hovertemplate=f"{lab}<br>%{{x:.5f}} GHz<br>G = %{{y:.4g}} 1/(W m)<extra></extra>"))
        G = np.concatenate([np.asarray(c[1]) for c in curves.values()])
        fx = np.concatenate([np.asarray(c[0]) for c in curves.values()])
        if fx.size:
            fig.update_xaxes(range=[float(fx.min()), float(fx.max())])
    else:
        fig.add_trace(go.Scatter(x=f, y=G, mode="lines", name="G(f)", line=dict(color=PALETTE[0], width=1.6),
                                 hovertemplate="%{x:.5f} GHz<br>G = %{y:.4g} 1/(W m)<extra></extra>"))
    fams = sorted({r.get("family") or "mode" for r in rows}, key=lambda k: list(FAMILY_COLORS).index(k)
                  if k in FAMILY_COLORS else 99)
    for fam in fams:
        sub = [(i, r) for i, r in enumerate(rows) if (r.get("family") or "mode") == fam]
        fig.add_trace(go.Scatter(
            x=[r["frequency_GHz"] for _, r in sub], y=[_peak(r, peak_key) for _, r in sub], mode="markers",
            name=fam, marker=dict(size=7, color=FAMILY_COLORS.get(fam, "#7f7f7f")),
            customdata=[[i, r["mode"], r["G_over_Qm_per_W_per_m"]] for i, r in sub],
            hovertemplate="acoustic mode %{customdata[1]}<br>%{x:.5f} GHz<br>G peak = %{y:.4g} 1/(W m)"
                          "<br>G/Q_m = %{customdata[2]:.4g}<extra></extra>"))
    if selected is not None and 0 <= selected < len(rows):
        r = rows[selected]
        fig.add_trace(go.Scatter(x=[r["frequency_GHz"]], y=[_peak(r, peak_key)], mode="markers", name="selected",
                                 hoverinfo="skip", marker=dict(size=15, color="rgba(0,0,0,0)", line=dict(width=2, color=INK))))
    fig.update_xaxes(title="frequency Ω/2π (GHz)")
    if log:
        pos = np.asarray(G)[np.asarray(G) > 0]
        top = float(pos.max()) if len(pos) else 1.0
        fig.update_yaxes(title="gain G_B (1/(W m))", type="log", range=[np.log10(top) - 6, np.log10(top) + 0.3])
    else:
        fig.update_yaxes(title="gain G_B (1/(W m))")
    return _layout(fig, title, height=height)


def _peak(row: dict[str, Any], key: str) -> float | None:
    v = row.get(key)
    return row.get("G_peak_per_W_per_m") if v is None else v


def overlap_components_figure(comps: dict[str, dict[str, complex]], title: str = "", height: int = 380) -> go.Figure:
    """Per-component overlap integrals (mN/(W m)): photoelastic and roto-optic by (i, j) = E_s,i^* dEps_ij
    E_p,j; moving boundary by (a, b) in the interface frame (n, t, z).  Bars: real part; hover: imaginary."""
    fig = go.Figure()
    colors = {"photoelastic": "#d62728", "roto-optic": "#9467bd", "moving boundary": "#1f77b4"}
    for lab, d in comps.items():
        if not d or max(abs(v) for v in d.values()) == 0:
            continue
        keys = list(d)
        pref = "MB " if lab == "moving boundary" else ("RO " if lab == "roto-optic" else "PE ")
        fig.add_trace(go.Bar(x=[pref + k for k in keys], y=[d[k].real * 1e3 for k in keys], name=lab,
                             marker_color=colors.get(lab), customdata=[d[k].imag * 1e3 for k in keys],
                             hovertemplate="%{x}<br>Re = %{y:.5g}<br>Im = %{customdata:.3g} mN/(W m)<extra></extra>"))
    fig.update_yaxes(title="overlap (mN/(W m))")
    fig.update_layout(barmode="group", bargap=0.25)
    return _layout(fig, title, height=height)
