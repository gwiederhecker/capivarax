"""Material-library browser: catalogue, assignment to a region, and Plotly figures (no Panel import).

The physics (plane waves, rotated components, dispersion) is in :mod:`capivarax.crystal`; this module collects
the materials an input can use and draws them.
"""

from __future__ import annotations

import copy
from functools import lru_cache
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import crystal as K
from ..components import CYLINDRICAL, VOIGT_LABELS, tensor_components, voigt_components, CARTESIAN, CYL_INDEX, CYL_VOIGT
from ..materials import Constant, Material, Tabulated, load_library
from . import model as M
from .plots import CRYSTAL_COLORS, FONT, GRID, INK, _layout

#: colours of the (at most three) waves or axes; distinguishable for colour-blind readers, all pairs
TRIO = ("#2a6fbb", "#e8710a", "#1b9e77")
#: component curves (fixed slot per component while it is shown)
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
DASHES = ("solid", "dash", "dot")
ACOUSTIC_WAVES = ("quasi-longitudinal (fastest)", "fast shear", "slow shear")
OPTICAL_WAVES = ("slow wave (larger n)", "fast wave (smaller n)")
SEQ = [[0, "#dcebfa"], [0.25, "#9dc8f7"], [0.5, "#519ced"], [0.75, "#1b64be"], [1, "#0b2f63"]]
DIV = [[0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#f4f5f7"], [0.75, "#f5a78a"], [1, "#b3361c"]]
AXIS_LABEL = {"n": "n", "ordinary": "ordinary (X, Y)", "extraordinary": "extraordinary (Z)", "X": "X", "Y": "Y", "Z": "Z"}
FRAMES = {"x, y, z": CARTESIAN, "r, φ, z (ring)": CYLINDRICAL}
#: lab planes for sections: normal, title, label at 0 and 90 degrees
PLANES = {"y": ("wafer plane z–x", "z", "x"), "z": ("cross-section x–y", "x", "y"), "x": ("vertical plane y–z", "y", "z")}


# ------------------------------------------------------------------------------------------- catalogue
@lru_cache(maxsize=4)
def _shipped(source: str):
    return load_library([source])


def catalogue(cfg: dict[str, Any], base_dir: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Every material on offer: the shipped libraries, the files named in the input, and materials defined in it.

    Entries are ``{key, name, source, material}``, ``source`` being the ``materials.library`` item (or
    ``input``).  Also returns messages about sources that could not be read."""
    mcfg = cfg.get("materials", {}) or {}
    out: list[dict[str, Any]] = []
    problems: list[str] = []
    sources = ["builtin", "numbat"] + [s for s in mcfg.get("library", []) or [] if s not in ("builtin", "numbat")]
    for src in sources:
        try:
            lib = _shipped(src) if src in ("builtin", "numbat") else load_library([src], base_dir=base_dir)
        except Exception as e:  # noqa: BLE001 - any unreadable file is reported, the rest still shows
            problems.append(f"{src}: {e}")
            continue
        out += [{"key": f"{src}:{n}", "name": n, "source": src, "material": lib[n]} for n in lib.names()]
    for n, d in (mcfg.get("define", {}) or {}).items():
        try:
            out.append({"key": f"input:{n}", "name": n, "source": "input",
                        "material": Material.from_dict(n, d, base_dir=base_dir, source="input")})
        except Exception as e:  # noqa: BLE001
            problems.append(f"materials.define.{n}: {e}")
    return out, problems


def is_dispersive(mat: Material) -> bool:
    return any(not isinstance(m, Constant) for m in K.axis_models(mat).values())


def is_birefringent(mat: Material) -> bool:
    if mat.optical.kind in ("uniaxial", "biaxial"):
        return True
    if mat.optical.kind != "tensor":
        return False
    e = np.asarray(mat.optical.eps_tensor)
    return not np.allclose(e, e[0, 0] * np.eye(3), rtol=1e-9)


DATA_FILTERS = {
    "n(λ)": is_dispersive, "birefringent": is_birefringent,
    "stiffness c": K.has_elastic,
    "photoelastic p": lambda m: "photoelastic" in K.available_properties(m), "viscosity η": lambda m: "viscosity" in K.available_properties(m),
    "Kerr n₂": lambda m: m.n2 is not None, "χ⁽²⁾ d": lambda m: m.d_voigt is not None,
}


def table_rows(entries: list[dict[str, Any]], text: str = "", source: str = "all",
               needs: list[str] | None = None) -> list[dict[str, Any]]:
    """Rows of the material list that match the search text (every word), the source and the data asked for."""
    words = (text or "").lower().split()
    rows = []
    for e in entries:
        m = e["material"]
        hay = " ".join([e["name"], e["source"], m.description or "", m.crystal_class or "", *map(str, m.references)]).lower()
        if source not in ("all", e["source"]) or not all(w in hay for w in words):
            continue
        if any(not DATA_FILTERS[k](m) for k in needs or []):
            continue
        mark = {k: "●" if DATA_FILTERS[k](m) else "" for k in DATA_FILTERS}
        rows.append({"key": e["key"], "Material": e["name"], "Library": e["source"], "n(λ)": mark["n(λ)"],
                     "Δn": mark["birefringent"], "c": mark["stiffness c"], "p": mark["photoelastic p"],
                     "η": mark["viscosity η"], "n₂": mark["Kerr n₂"], "d": mark["χ⁽²⁾ d"]})
    return rows


def _same(a: Material, b: Material) -> bool:
    return a.to_dict() == b.to_dict()


def assign_material(cfg: dict[str, Any], entry: dict[str, Any], region: str, orientation: Any,
                    base_dir: str) -> tuple[dict[str, Any], str]:
    """``cfg`` with ``entry`` as the material of ``region``; adds its library to the input when needed.

    A library is added *before* the present ones (later ones win), so the materials of the other regions keep
    their meaning.  Raises ``ValueError`` when the name would resolve to another material."""
    name, src = entry["name"], entry["source"]
    new = M.set_region(cfg, region, material=name, orientation=orientation)
    msg = ""
    lib = M.library_of(new, base_dir)
    if name not in lib or not _same(lib[name], entry["material"]):
        mcfg = new.setdefault("materials", {})
        have = list(mcfg.get("library", ["builtin"]))
        if src in ("input", *have):
            raise ValueError(f"the name {name} is also used by a library listed later in the input (or in "
                             f"materials.define), which wins over {src}")
        mcfg["library"] = [src, *have]
        lib2 = M.library_of(new, base_dir)
        if not _same(lib2[name], entry["material"]):
            raise ValueError(f"the input already has another {name} (from {', '.join(have)}), which wins over the one "
                             f"in {src}; use that one, or define this material under a new name")
        for r in M.region_list(cfg):
            m = r.get("material")
            if r["name"] != region and m in lib and not _same(lib[m], lib2[m]):  # cannot happen when prepending
                raise ValueError(f"adding {src} would change material {m} of region {r['name']}")
        msg = f"library {src} added to materials.library"
    return new, msg


# ------------------------------------------------------------------------------------------- dispersion
def wavelength_window(mat: Material, wl: float = 1.55) -> tuple[float, float]:
    """Range common to the index models (the tabulated or fitted range), or an octave around ``wl``."""
    rs = [m.wavelength_range for m in K.axis_models(mat).values() if m.wavelength_range]
    if rs:
        lo, hi = max(r[0] for r in rs), min(r[1] for r in rs)
        if hi > lo:
            return float(lo), float(hi)
    return 0.6 * wl, 1.6 * wl


QUANTITIES = {"refractive index n": "n", "group index": "group_index", "β₂ (ps²/km)": "beta2_ps2_per_km",
              "D (ps/(nm·km))": "D_ps_per_nm_km", "birefringence": "dn", "absorption index k": "k"}


def dispersion_figure(mat: Material, wl: float, lo: float, hi: float, quantities: list[str], points: int = 400) -> go.Figure:
    """Stacked panels (one per quantity, common wavelength axis) of every principal axis."""
    models = K.axis_models(mat)
    names = {v: k for k, v in QUANTITIES.items()}
    qs = [q for q in quantities if q in names] or ["n"]
    fig = make_subplots(rows=len(qs), cols=1, shared_xaxes=True, vertical_spacing=0.07 if len(qs) > 1 else 0)
    w = np.unique(np.r_[np.geomspace(lo, hi, points), wl if lo <= wl <= hi else lo])
    data = {a: K.material_dispersion(m, w) for a, m in models.items()}
    for r, q in enumerate(qs, 1):
        if q == "dn":
            axes = list(data)
            for i in range(1, len(axes)):
                fig.add_trace(go.Scatter(x=w, y=data[axes[i]]["n"] - data[axes[0]]["n"], mode="lines",
                                         name=f"n({axes[i]}) − n({axes[0]})", legendgroup=f"dn{i}",
                                         line=dict(color=INK, width=2, dash=DASHES[i - 1])), row=r, col=1)
        else:
            for i, (a, d) in enumerate(data.items()):
                fig.add_trace(go.Scatter(x=w, y=d[q], mode="lines", name=AXIS_LABEL.get(a, a), legendgroup=a,
                                         showlegend=r == 1 and len(data) > 1, line=dict(color=TRIO[i], width=2, dash=DASHES[i])),
                              row=r, col=1)
                m = models[a]
                if q == "n" and isinstance(m, Tabulated):
                    on = (m.wl >= lo) & (m.wl <= hi)
                    fig.add_trace(go.Scatter(x=m.wl[on], y=m.n_re[on], mode="markers", name="table",
                                             showlegend=i == 0, marker=dict(color=TRIO[i], size=6)), row=r, col=1)
        if q in ("beta2_ps2_per_km", "D_ps_per_nm_km"):
            fig.add_hline(y=0, line=dict(color="#8a94a3", width=1), row=r, col=1)
            finite = np.concatenate([d[q][np.isfinite(d[q])] for d in data.values()] or [np.zeros(0)])
            if finite.size:  # the pole at the band edges would hide everything else
                a, b = np.percentile(finite, [4, 96])
                if lo <= wl <= hi:  # always show the chosen wavelength
                    at = [float(d[q][np.argmin(abs(w - wl))]) for d in data.values()]
                    a, b = np.nanmin([a, *at]), np.nanmax([b, *at])
                fig.update_yaxes(range=[min(a, 0) - 0.08 * (b - a), max(b, 0) + 0.08 * (b - a)], row=r, col=1)
    height = 150 + 200 * len(qs)
    _layout(fig, "", height=height)
    for r, q in enumerate(qs, 1):
        fig.update_yaxes(title_text=names[q], row=r, col=1)
    if lo <= wl <= hi:
        fig.add_vline(x=wl, line=dict(color="#8a94a3", width=1, dash="dot"))
    fig.update_xaxes(title_text="wavelength (µm)", row=len(qs), col=1)
    fig.update_layout(hovermode="x unified", margin=dict(l=80), legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
    return fig


def n2_figure(mat: Material, wl: float) -> go.Figure | None:
    """Kerr coefficient against wavelength, when it is tabulated."""
    if mat.n2 is None or np.isscalar(mat.n2):
        return None
    t = np.asarray(mat.n2, float)
    t = t[np.argsort(t[:, 0])]
    fig = go.Figure(go.Scatter(x=t[:, 0], y=t[:, 1], mode="lines+markers", line=dict(color=TRIO[0], width=2),
                               marker=dict(size=8), name="n₂"))
    fig.update_xaxes(title="wavelength (µm)")
    fig.update_yaxes(title="n<sub>2</sub> (m²/W)", exponentformat="e")
    return _layout(fig, "", height=280)


# ------------------------------------------------------------------------------------------- wave surfaces
def surface_data(mat: Material, kind: str, orientation: Any, wl: float, n: np.ndarray) -> dict[str, Any]:
    """Waves along lab directions ``n``: phase quantity, energy-velocity vectors, angle and names of the sheets.

    ``kind``: ``optical`` or ``acoustic``."""
    if kind == "optical":
        w = K.optical_waves(K.lab_tensor(mat, "eps", orientation, wl), n)
        return {"slowness": w["index"], "phase": 1 / w["index"], "group": w["ray"], "angle": w["walkoff_deg"],
                "pol": np.abs(w["E"]), "waves": OPTICAL_WAVES}
    w = K.acoustic_waves(mat.stiffness_lab(orientation), mat.density, n)
    return {"slowness": 1e3 / w["v"], "phase": w["v"] * 1e-3, "group": w["group"] * 1e-3, "angle": w["power_angle_deg"],
            "pol": np.abs(w["u"]), "waves": ACOUSTIC_WAVES}


VIEWS = {
    "optical": {"index (slowness) surface n(k̂)": "slowness", "phase velocity / c": "phase",
                "ray (energy) velocity / c": "group"},
    "acoustic": {"slowness surface 1/v": "slowness", "phase velocity v(k̂)": "phase",
                 "group velocity (wave surface)": "group"},
}
UNITS = {("optical", "slowness"): "n", ("optical", "phase"): "v/c", ("optical", "group"): "V/c",
         ("acoustic", "slowness"): "1/v (s/km)", ("acoustic", "phase"): "v (km/s)", ("acoustic", "group"): "V (km/s)"}


def _stretch(r: np.ndarray, factor: float) -> tuple[float, float]:
    """``(reference, factor)`` of the radial map ``ref + factor (r - ref)``, kept away from the origin."""
    ref = 0.5 * (float(np.min(r)) + float(np.max(r)))
    half = float(np.max(r)) - ref
    return ref, min(float(factor), 0.8 * ref / half) if half > 1e-12 * ref else 1.0


def _axis_line(v: np.ndarray, a: float, b: float) -> dict[str, list[float]]:
    """A segment along the lab vector ``v`` in plot coordinates (lab z, lab x, lab y): right-handed, y up."""
    return {"x": [a * v[2], b * v[2]], "y": [a * v[0], b * v[0]], "z": [a * v[1], b * v[1]]}


def surface_figure(mat: Material, kind: str, view: str, orientation: Any = None, wl: float = 1.55, exaggerate: float = 1.0,
                   sheets: list[int] | None = None, cut: bool = True, colour: str = "sheet",
                   frame: str = CARTESIAN) -> go.Figure:
    """The nested wave surfaces in 3D in the lab frame, with the crystal axes and the optic axes."""
    n = K.sphere_directions(61, 91 if cut else 121, (90.0, 360.0) if cut else (0.0, 360.0))
    d = surface_data(mat, kind, orientation, wl, n)
    num = len(d["waves"])
    sheets = [s for s in (sheets if sheets is not None else range(num)) if s < num]
    vec = d["group"] if view == "group" else d[view][..., None] * n[..., None, :]
    r = np.linalg.norm(vec, axis=-1)
    ref, f = (0.0, 1.0) if view == "group" else _stretch(r, exaggerate)
    fig = go.Figure()
    unit = UNITS[kind, view]
    amax = float(d["angle"].max()) or 1.0
    for q, s in enumerate(sheets):
        P = vec[..., s, :] * ((ref + f * (r[..., s] - ref)) / r[..., s])[..., None]
        cd = np.stack([r[..., s], d["angle"][..., s], d["pol"][..., s, 0], d["pol"][..., s, 1], d["pol"][..., s, 2]], axis=-1)
        if colour == "angle":
            col = dict(surfacecolor=d["angle"][..., s], cmin=0, cmax=amax, colorscale=SEQ, showscale=q == 0,
                       colorbar=dict(title=dict(text="energy–k<br>angle (°)", font=dict(size=11)), len=0.5, thickness=12, x=1.0))
        else:
            col = dict(surfacecolor=np.zeros(r.shape[:-1]), colorscale=[[0, TRIO[s]], [1, TRIO[s]]], showscale=False)
        fig.add_trace(go.Surface(
            x=P[..., 2], y=P[..., 0], z=P[..., 1], customdata=cd, name=d["waves"][s], opacity=1.0 if cut else (0.35 if s + 1 < num else 0.8),
            hovertemplate=f"<b>{d['waves'][s]}</b><br>{unit} = %{{customdata[0]:.5g}}<br>energy–k angle %{{customdata[1]:.2f}}°"
                          "<br>|polarisation| x, y, z = %{customdata[2]:.2f}, %{customdata[3]:.2f}, %{customdata[4]:.2f}<extra></extra>",
            lighting=dict(ambient=0.65, diffuse=0.55, specular=0.08, roughness=0.9), **col))
        if colour != "angle":  # surfaces have no legend entry of their own
            fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name=d["waves"][s],
                                       marker=dict(color=TRIO[s], size=8, symbol="square")))
    top = float(np.max(ref + f * (r[..., sheets] - ref))) if sheets else 1.0
    R = mat.rotation(orientation)
    for i, (a, c) in enumerate(zip("XYZ", CRYSTAL_COLORS)):
        fig.add_trace(go.Scatter3d(**_axis_line(R[:, i], 0, 1.14 * top), mode="lines+text", text=["", a], line=dict(color=c, width=5),
                                   textfont=dict(color=INK, size=13), name="crystal axes X, Y, Z", legendgroup="crystal",
                                   showlegend=i == 0, hoverinfo="skip"))
    for i, a in enumerate(("r", "z", "φ") if frame == CYLINDRICAL else "xyz"):
        fig.add_trace(go.Scatter3d(**_axis_line(np.eye(3)[i], 0, 1.3 * top), mode="lines+text", text=["", f"lab {a}"],
                                   line=dict(color="#8a94a3", width=2), textfont=dict(color="#6b7a8c", size=12), name="lab axes",
                                   legendgroup="lab", showlegend=i == 0, hoverinfo="skip"))
    if kind == "optical":
        for i, v in enumerate(K.optic_axes(K.lab_tensor(mat, "eps", orientation, wl))):
            fig.add_trace(go.Scatter3d(**_axis_line(v, -1.12 * top, 1.12 * top), mode="lines", name="optic axis (equal indices)",
                                       line=dict(color="#111", width=4, dash="dash"), legendgroup="oa", showlegend=i == 0,
                                       hoverinfo="skip"))
    lim = 1.3 * top
    ax = dict(range=[-lim, lim], showbackground=False, gridcolor=GRID, zerolinecolor="#b8c0cc", showticklabels=f == 1.0,
              tickfont=dict(size=10))
    # ring frame at phi = 0: x = r, y = rotation axis, solver z = tangent
    names = ("φ", "r", "z (rotation axis)") if frame == CYLINDRICAL else ("z", "x", "y (wafer normal)")
    fig.update_layout(
        scene=dict(aspectmode="cube", xaxis=dict(title=names[0], **ax), yaxis=dict(title=names[1], **ax),
                   zaxis=dict(title=names[2], **ax), camera=dict(eye=dict(x=1.25, y=1.25, z=0.7), center=dict(x=0, y=0, z=-0.12))),
        height=560, margin=dict(l=0, r=0, t=8, b=0), font=dict(family=FONT, size=12, color=INK), paper_bgcolor="white",
        legend=dict(orientation="h", x=0, y=1.0, yanchor="top", bgcolor="rgba(255,255,255,0.7)"), uirevision=f"{kind}-surface")
    return fig


def _ticks(ref: float, f: float, top: float) -> dict[str, Any]:
    """Radial ticks of a stretched polar axis, labelled with the true values."""
    lo, hi = ref + (0 - ref) / f, ref + (top - ref) / f  # true values at the plot radius 0 and top
    span = hi - max(lo, 0)
    step = 10 ** np.floor(np.log10(span / 3))
    step *= next(k for k in (1, 2, 5, 10) if span / (k * step) <= 4)
    v = np.arange(np.ceil(max(lo, 0) / step), np.floor(hi / step) + 1) * step
    v = v[v > max(lo, 0) + 0.15 * span]
    return dict(tickvals=(ref + f * (v - ref)).tolist(), ticktext=[f"{x:.4g}" for x in v])


def _angular(zero: str, ninety: str) -> dict[str, Any]:
    return dict(direction="counterclockwise", rotation=0, tickmode="array", tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                ticktext=[f"<b>{zero}</b>", "45°", f"<b>{ninety}</b>", "135°", f"−{zero}", "225°", f"−{ninety}", "315°"],
                gridcolor=GRID, linecolor="#b8c0cc")


def section_figure(mat: Material, kind: str, view: str, orientation: Any = None, wl: float = 1.55,
                   exaggerate: float = 1.0, frame: str = CARTESIAN) -> go.Figure:
    """The same surfaces cut by the three lab planes (polar plots)."""
    t = np.linspace(0, 360, 361)
    cyl = {"x": "r", "y": "z<sub>axis</sub>", "z": "φ"} if frame == CYLINDRICAL else {a: a for a in "xyz"}
    titles = (["wafer plane (φ, r) at φ = 0", "cross-section (r, z)", "tangential plane (z, φ)"] if frame == CYLINDRICAL
              else [v[0] for v in PLANES.values()])
    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "polar"}] * 3], horizontal_spacing=0.08)
    ds = {p: surface_data(mat, kind, orientation, wl, K.plane_directions(t, p)) for p in PLANES}
    unit = UNITS[kind, view]
    allr = np.concatenate([(d[view] if view != "group" else np.linalg.norm(d["group"], axis=-1)).ravel() for d in ds.values()])
    ref, f = (0.0, 1.0) if view == "group" else _stretch(allr, exaggerate)
    top = 1.05 * (ref + f * (float(allr.max()) - ref))
    for c, (p, d) in enumerate(ds.items(), 1):
        i = "xyz".index(p)
        for s, name in enumerate(d["waves"]):
            if view == "group":  # projection on the plane of the energy velocity for k in the plane
                a, b = d["group"][:, s, (i + 1) % 3], d["group"][:, s, (i + 2) % 3]
                r, th = np.hypot(a, b), np.degrees(np.arctan2(b, a))
            else:
                r, th = d[view][:, s], t
            cd = np.c_[r, t, d["angle"][:, s], d["pol"][:, s]]
            fig.add_trace(go.Scatterpolar(
                r=ref + f * (r - ref), theta=th, mode="lines", name=name, legendgroup=name, showlegend=c == 1, customdata=cd,
                line=dict(color=TRIO[s], width=2, dash=DASHES[s]),
                hovertemplate=f"<b>{name}</b><br>k at %{{customdata[1]:.0f}}°<br>{unit} = %{{customdata[0]:.5g}}<br>energy–k angle "
                              "%{customdata[2]:.2f}°<br>|pol| x, y, z = %{customdata[3]:.2f}, %{customdata[4]:.2f}, "
                              "%{customdata[5]:.2f}<extra></extra>"), row=1, col=c)
        radial = dict(range=[0, top], angle=22.5, tickfont=dict(size=10), gridcolor=GRID, showline=False)
        if f != 1.0:
            radial.update(_ticks(ref, f, top))
        else:
            radial.update(nticks=4)
        fig.update_layout({"polar" if c == 1 else f"polar{c}": dict(
            radialaxis=radial, angularaxis=_angular(cyl[PLANES[p][1]], cyl[PLANES[p][2]]), bgcolor="white")})
    _layout(fig, "", height=390)
    for c, title in enumerate(titles):
        dom = fig.layout["polar" if c == 0 else f"polar{c + 1}"].domain.x
        fig.add_annotation(text=title, x=0.5 * (dom[0] + dom[1]), y=1.06, xref="paper", yref="paper", showarrow=False,
                           font=dict(size=13, color=INK))
    fig.update_layout(margin=dict(l=36, r=36, t=40, b=40), legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.04))
    return fig


def axis_summary(mat: Material, kind: str, orientation: Any = None, wl: float = 1.55) -> list[dict[str, Any]]:
    """The plane waves along the lab axes: speed or index, polarisation, angle between energy flow and k."""
    d = surface_data(mat, kind, orientation, wl, np.eye(3))
    rows = []
    for i, a in ((2, "z"), (0, "x"), (1, "y")):
        for s, name in enumerate(d["waves"]):
            val = {"n": round(float(d["slowness"][i, s]), 6)} if kind == "optical" else {"v (m/s)": round(1e3 * float(d["phase"][i, s]), 1)}
            rows.append({"k along": a, "wave": name, **val,
                         "|pol| (x, y, z)": ", ".join(f"{abs(v):.3f}" for v in d["pol"][i, s]),
                         "energy–k angle (°)": round(float(d["angle"][i, s]), 3)})
    return rows


# ------------------------------------------------------------------------------------------- tensor components
_XYZ = ("x", "y", "z")
_VO = ("xx", "yy", "zz", "yz", "xz", "xy")


def components(prop: str, frame: str = CARTESIAN) -> dict[str, tuple[int, int]]:
    """Labels and solver-frame indices of every component, in the order of the frame.

    The labels name the axes (``c zz,zz``) with the contracted index of that frame in brackets."""
    cyl = frame == CYLINDRICAL
    ax = [("r", 0), ("φ", 2), ("z", 1)] if cyl else [(a, i) for i, a in enumerate(_XYZ)]
    vo = list(zip(VOIGT_LABELS[CYLINDRICAL], CYL_VOIGT)) if cyl else [(a, i) for i, a in enumerate(_VO)]
    s = K.PROPERTIES[prop]["symbol"]
    if prop == "eps":
        return {f"{s} {a}{b}": (i, j) for q, (a, i) in enumerate(ax) for (b, j) in ax[q:]}
    sym = prop in ("stiffness", "viscosity")
    rows = ax if prop == "d_voigt" else vo
    return {f"{s}{q + 1}{r + 1} ({a},{b})": (i, j) for q, (a, i) in enumerate(rows) for r, (b, j) in enumerate(vo)
            if not (sym and r < q)}


def in_plane(mat: Material, prop: str, orientation: Any, wl: float, normal: str, points: int = 181) -> tuple[np.ndarray, np.ndarray]:
    """Angles and components (real part, display units) of ``prop`` in the turning frame."""
    t = np.linspace(0, 360, points)
    return t, K.in_plane_components(mat, prop, t, orientation, normal, wl).real * K.PROPERTIES[prop]["scale"]


def default_components(prop: str, T: np.ndarray, frame: str = CARTESIAN, count: int = 4) -> list[str]:
    """The components with the largest values over the rotation (the diagonal for the permittivity)."""
    comp = components(prop, frame)
    if prop == "eps":
        return [k for k, (i, j) in comp.items() if i == j]
    peak = {k: float(np.abs(T[:, i, j]).max()) for k, (i, j) in comp.items()}
    vary = {k: float(np.ptp(T[:, i, j])) for k, (i, j) in comp.items()}
    top = max(peak.values()) or 1.0
    # large components first, but one that changes with angle before an equal constant one
    order = sorted(peak, key=lambda k: -(peak[k] + 0.5 * vary[k]))
    keep = [k for k in order if peak[k] > 1e-6 * top][:count]
    return [k for k in comp if k in keep]


def polar_figure(t: np.ndarray, T: np.ndarray, prop: str, names: list[str], normal: str = "y", frame: str = CARTESIAN,
                 colours: dict[str, str] | None = None, zoom: bool = False) -> go.Figure:
    """Component curves in the turning frame: polar (radius = magnitude, dashed where negative) and unrolled."""
    comp = components(prop, frame)
    names = [n for n in names if n in comp]
    P = K.PROPERTIES[prop]
    unit = f" ({P['unit']})" if P["unit"] else ""
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "polar"}, {"type": "xy"}]], column_widths=[0.52, 0.48],
                        horizontal_spacing=0.12)
    colours = colours or {}
    vals = {n: T[:, comp[n][0], comp[n][1]] for n in names}
    top = max((float(np.abs(v).max()) for v in vals.values()), default=1.0) or 1.0
    low = min((float(np.abs(v).min()) for v in vals.values()), default=0.0)
    negative = False
    for q, (name, v) in enumerate(vals.items()):
        v = np.where(np.abs(v) < 1e-9 * top, 0.0, v)
        c = colours.get(name, SLOTS[q % len(SLOTS)])
        neg = v < 0
        negative |= bool(neg.any())
        hover = f"<b>{name}</b> = %{{customdata:.5g}}{unit}<br>%{{theta:.0f}}°<extra></extra>"
        # each sign keeps the first point of the other one so the outline closes
        for on, dash in ((~neg, "solid"), (neg, "dot")):
            if not on.any():
                continue
            grow = on | np.roll(on, 1) if on.any() and not on.all() else on
            fig.add_trace(go.Scatterpolar(r=np.where(grow, np.abs(v), np.nan), theta=t, customdata=v, mode="lines", name=name,
                                          legendgroup=name, showlegend=False, line=dict(color=c, width=2.2, dash=dash),
                                          hovertemplate=hover), row=1, col=1)
        fig.add_trace(go.Scatter(x=t, y=v, mode="lines", name=name, legendgroup=name, line=dict(color=c, width=2),
                                 hovertemplate="%{y:.5g}"), row=1, col=2)
    zoomed = zoom and low > 0.3 * top
    _, a, b = PLANES[normal]
    if frame == CYLINDRICAL:
        ang = _angular("x", "z")
        ang["ticktext"] = ["<b>lab x</b>", "45°", "<b>lab −z</b>", "135°", "lab −x", "225°", "lab z", "315°"]
        xt = "azimuth φ of the ring from lab +x (°)"
    else:
        ang = _angular(a, b)
        xt = f"direction in the {a}–{b} plane, from {a} to {b} (°)"
    _layout(fig, "", height=500)
    fig.update_layout(
        polar=dict(bgcolor="white", angularaxis=ang,
                   radialaxis=dict(range=[low - 0.35 * (top - low) if zoomed else 0, 1.04 * top], angle=22.5, nticks=5,
                                   tickfont=dict(size=10), gridcolor=GRID, showline=False)),
        hovermode="x unified", margin=dict(l=40, r=16, t=40, b=52), legend=dict(orientation="h", x=0.56, y=1.02, yanchor="bottom"))
    fig.update_xaxes(title=xt, tickvals=list(range(0, 361, 45)), range=[0, 360], row=1, col=2)
    fig.update_yaxes(title=f"{P['symbol']}{unit}", row=1, col=2)
    note = ("dotted: negative values" if negative else "") + (" · radial axis does not start at 0" if zoomed else "")
    if note:
        fig.add_annotation(text=note.strip(" ·"), x=0.0, y=-0.08, xref="paper", yref="paper", showarrow=False, font=dict(size=11, color="#6b7a8c"))
    return fig


def tensor_figure(mat: Material, prop: str, orientation: Any = None, wl: float = 1.55, frame: str = CARTESIAN) -> go.Figure:
    """The tensor in crystal axes and in the lab frame as annotated maps on one colour scale."""
    P = K.PROPERTIES[prop]
    Tc = K.crystal_tensor(mat, prop, wl) * P["scale"]
    Tl = K.lab_tensor(mat, prop, orientation, wl) * P["scale"]
    cyl = frame == CYLINDRICAL
    if Tc.shape == (3, 3):
        Tl, cl = tensor_components(Tl, frame), ["r", "φ", "z"] if cyl else list("xyz")
        lc = [list("XYZ")] * 2
        ll = [cl, cl]
    else:
        if Tc.shape == (6, 6):
            Tl = voigt_components(Tl, frame)
        elif cyl:
            Tl = Tl[np.ix_(list(CYL_INDEX), list(CYL_VOIGT))]
        vc, vl = ["XX", "YY", "ZZ", "YZ", "XZ", "XY"], list(VOIGT_LABELS[CYLINDRICAL if cyl else CARTESIAN])
        lc, ll = [vc, vc], [vl, vl]
        if Tc.shape == (3, 6):
            lc[0], ll[0] = list("XYZ"), ["r", "φ", "z"] if cyl else list("xyz")
    top = float(np.abs(Tc).max()) or 1.0
    fig = make_subplots(rows=1, cols=2, subplot_titles=("crystal axes X, Y, Z", "lab frame " + ("r, φ, z at φ = 0" if cyl else "x, y, z")),
                        horizontal_spacing=0.1)

    def text(A: np.ndarray) -> list[list[str]]:
        def one(v) -> str:
            v = complex(v)
            if abs(v) < 5e-7 * top:
                return "0"
            s = f"{v.real:.4g}"
            return s + (f"<br>{v.imag:+.2g}i" if abs(v.imag) > 1e-9 * top else "")
        return [[one(v) for v in r] for r in A]

    for c, (A, (rows, cols)) in enumerate(((Tc, lc), (Tl, ll)), 1):
        fig.add_trace(go.Heatmap(z=np.real(A), x=list(range(A.shape[1])), y=list(range(A.shape[0])), text=text(A), texttemplate="%{text}",
                                 colorscale=DIV, zmin=-top * 1.6, zmax=top * 1.6, showscale=False, xgap=2, ygap=2,
                                 hovertemplate="%{text}<extra></extra>"), row=1, col=c)
        fig.update_xaxes(tickvals=list(range(A.shape[1])), ticktext=cols, side="top", row=1, col=c)
        fig.update_yaxes(tickvals=list(range(A.shape[0])), ticktext=rows, autorange="reversed", row=1, col=c)
    _layout(fig, "", height=230 + (40 if Tc.shape[0] == 6 else 34) * Tc.shape[0])
    fig.update_xaxes(showgrid=False, showline=False, ticks="")
    fig.update_yaxes(showgrid=False, showline=False, ticks="")
    for a in fig.layout.annotations:  # above the column labels
        a.update(y=1.0, yshift=26, font=dict(size=13, color=INK))
    fig.update_layout(margin=dict(l=44, r=16, t=64, b=16))
    return fig


def data_sheet(mat: Material) -> dict[str, Any]:
    """The entry as it would be written in a capivarax material file."""
    return {mat.name: copy.deepcopy(mat.to_dict())}
