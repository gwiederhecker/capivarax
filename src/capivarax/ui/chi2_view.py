"""Data and figures of the chi2 tab (no Panel import): the ``physics: chi2`` input, its results, and
the plots built from them.  The formulas live in :mod:`capivarax.chi2`."""

from __future__ import annotations

import copy
import json
import os
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import model as M
from .plots import INK, PALETTE, _layout, label

PROCESS_NAMES = {"SHG": "shg", "SFG": "sfg", "DFG": "dfg", "SPDC": "spdc"}
#: label of the `wavelength` and of the `signal_wavelength_um` inputs (None: not used)
WAVE_LABELS = {"shg": ("Fundamental λ (µm)", None), "sfg": ("Pump λ₁ (µm)", "Signal λ₂ (µm)"),
               "dfg": ("Pump λ (µm)", "Signal λ (µm)"), "spdc": ("Pump λ (µm)", "Signal λ (µm)")}
ROLE_NAMES = {"fundamental": "Fundamental", "fundamental_b": "Fundamental (2nd photon)",
              "second_harmonic": "Second harmonic", "pump": "Pump", "signal": "Signal", "idler": "Idler",
              "sum": "Sum frequency"}


def is_chi2(cfg: dict[str, Any]) -> bool:
    return str(cfg.get("physics", "")).lower() == "chi2"


def chi2_input(cfg: dict[str, Any], optical: dict[str, Any] | None, *, process: str = "shg", wavelength: float = 1.55,
               signal: float | None = None, num_modes: int = 6, dispersion: dict[str, Any] | bool = False,
               length_mm: float = 10.0, qpm: dict[str, Any] | None = None) -> dict[str, Any]:
    """A ``physics: chi2`` run from the current input: materials, geometry (without twist, symmetry and
    cylindrical coordinates) and element settings are kept; every mode combination is computed."""
    name = str(cfg.get("name") or "run")
    out: dict[str, Any] = {"name": name if is_chi2(cfg) else f"{name} (chi2)", "physics": "chi2"}
    if cfg.get("materials"):
        out["materials"] = copy.deepcopy(cfg["materials"])
    optical_cfg = M.physics_of(cfg) == "optical" and not M.is_brillouin(cfg)
    g = copy.deepcopy(cfg.get("geometry") or {})
    for k in ("twist", "symmetry", "clip", "coordinates") + (() if optical_cfg else ("pml",)):
        g.pop(k, None)
    out["geometry"] = g
    src = cfg if M.physics_of(cfg) == "optical" else (optical or M.DEFAULT_SETTINGS["optical"])
    s = copy.deepcopy(src.get("solver") or {})
    # n_target and select are tuned to one wavelength; the bands here span an octave
    for k in ("driver", "beta", "neff", "material_wavelength", "azimuthal_order", "transform", "select", "n_target"):
        s.pop(k, None)
    s.setdefault("element", {"family": "N1curl", "degree": 2})
    s["num_modes"] = int(num_modes)
    out["wavelength"], out["solver"] = float(wavelength), s
    c: dict[str, Any] = {"process": process, "couplings": "all", "length_mm": float(length_mm)}
    if signal and WAVE_LABELS[process][1]:
        c["signal_wavelength_um"] = float(signal)
    if dispersion:
        c["dispersion"] = dispersion
    if qpm and any(v is not None for v in qpm.values()):
        c["qpm"] = {k: v for k, v in qpm.items() if v is not None}
    out["chi2"] = c
    out["output"] = {"fields": {"grid": None}}
    return out


def nonlinear_regions(cfg: dict[str, Any], lib) -> list[str]:
    """Names of the regions whose material has a second-order tensor."""
    return [r.get("name", "") for r in M.region_list(cfg)
            if r.get("material") in lib and lib[r["material"]].d_voigt is not None]


def structure_key(cfg: dict[str, Any]) -> str:
    """What the modes depend on apart from the wavelength."""
    s = {"element": {"family": "N1curl", "degree": 2},
         **{k: v for k, v in (cfg.get("solver") or {}).items() if k != "num_modes"}}
    return json.dumps([cfg.get("materials"), cfg.get("geometry"), s], sort_keys=True, default=str)


def complex_dict(d: dict[str, Any] | None) -> dict[str, complex]:
    return {k: complex(*v) for k, v in (d or {}).items()}


class Chi2Results:
    """A ``results.json`` written by ``physics: chi2`` and its FEM files."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.dir = os.path.dirname(self.path)
        with open(self.path, encoding="utf-8") as fh:
            self.data: dict[str, Any] = json.load(fh)
        if self.data.get("physics") != "chi2":
            raise ValueError("not a chi2 results file")
        self.c = self.data["chi2"]
        self.process: str = self.c["process"]
        self.waves: list[dict[str, Any]] = self.c["waves"]
        self.couplings: list[dict[str, Any]] = self.c.get("couplings") or []
        self.branches: list[dict[str, Any]] = self.c.get("branches") or []
        self.key = structure_key(self.data["input"])
        self._views: dict[str, dict] = {}

    @staticmethod
    def is_chi2(path: str) -> bool:
        try:
            with open(path, encoding="utf-8") as fh:
                return '"physics": "chi2"' in fh.read(400)
        except OSError:
            return False

    def summary(self) -> str:
        m = self.data.get("mesh", {})
        parts = [f"**{self.data.get('name') or self.path}**", self.process.upper(),
                 " · ".join(f"{ROLE_NAMES[w['role']]} {w['wavelength_um']:.6g} µm" for w in self.unique_waves()),
                 f"{len(self.couplings)} mode combinations", f"{m.get('num_cells', '?')} cells"]
        if self.branches:
            parts.append(f"dispersion with {len(self.branches)} branches")
        if "elapsed_s" in self.data:
            parts.append(f"{self.data['elapsed_s']:.1f} s")
        return " · ".join(parts)

    def unique_waves(self) -> list[dict[str, Any]]:
        """The waves with a gallery of their own (the two SHG photons share one)."""
        return [w for w in self.waves if w["role"] != "fundamental_b"]

    def file(self, name: str | None) -> str | None:
        p = os.path.join(self.dir, name) if name else None
        return p if p and os.path.exists(p) else None

    def view(self, name: str | None) -> dict[str, np.ndarray] | None:
        """Mesh view of a saved mode (the last few are kept)."""
        p = self.file(name)
        if p is None:
            return None
        if name not in self._views:
            if len(self._views) > 24:
                self._views.pop(next(iter(self._views)))
            v = self._views[name] = M.fem_view(p)
            for k in ("Hx", "Hy", "Hz"):  # files of the dispersion sweep hold E only
                v.setdefault(k, np.zeros_like(v["Ex"]))
        return self._views[name]

    def find(self, modes) -> int | None:
        """Index of the coupling of three mode indices (SHG: either order of the two photons)."""
        modes = list(modes)
        alt = [modes[1], modes[0], modes[2]] if self.process == "shg" else modes
        for i, r in enumerate(self.couplings):
            if r["modes"] in (modes, alt):
                return i
        return None

    def default(self) -> int:
        i = self.find(self.c.get("selected") or [])
        return i if i is not None else 0

    def rows(self, keep: list[int] | None = None) -> list[dict[str, Any]]:
        roles = [w["role"] for w in self.waves]
        short = {"fundamental": "Photon a", "fundamental_b": "Photon b"}
        out = []
        for i in keep if keep is not None else range(len(self.couplings)):
            r = self.couplings[i]
            row: dict[str, Any] = {"#": i}
            row.update({short.get(a, ROLE_NAMES[a]): m for a, m in zip(roles, r["modes"])})
            row.update({"kappa (1/√W/cm)": r["kappa_per_sqrtW_cm"], "η QPM (%/W/cm²)": r["eta_qpm_percent_per_W_cm2"],
                        "QPM period (µm)": r["qpm_period_um"], "A_eff (µm²)": r["effective_area_um2"],
                        "Δβ (1/µm)": r["delta_beta_per_um"], "|sum|/sum| |": r["cancellation"]})
            out.append(row)
        return out

    def components(self, i: int, frame: str = "crystal") -> dict[str, complex]:
        return complex_dict(self.couplings[i][f"{frame}_components"])

    def maps(self, i: int) -> dict[str, np.ndarray] | None:
        """Integrand maps of any combination, from the saved modes (:func:`capivarax.chi2.integrand_maps`)."""
        from ..chi2 import integrand_maps, kappa_scale
        from ..femfield import FEMField

        r = self.couplings[i]
        files = [self.file(w["modes"][m].get("fem_file")) for w, m in zip(self.waves, r["modes"])]
        if None in files:
            return None
        E = [FEMField.load(f) for f in files]
        scale = kappa_scale(self.process, self.c["wavelengths_um"], self.process == "shg" and r["modes"][0] == r["modes"][1])
        return integrand_maps(*E, self.c["regions"], scale, complex(*r["phase"]))

    def match_branch(self, wl: float, mode: dict[str, Any], tol: float = 2e-3) -> int | None:
        """Branch of this dispersion that a mode solved at ``wl`` belongs to: nearest interpolated n_eff
        among the branches of like polarisation."""
        from ..chi2 import C0, branch_beta

        w = 2 * np.pi * C0 / (wl * 1e-6)
        best, dist = None, tol
        for b in self.branches:
            t = b["table"]
            if len(t["wavelength_um"]) < 2:
                continue
            beta = float(branch_beta(t)(w))
            if not np.isfinite(beta):
                continue
            k = int(np.argmin(np.abs(np.asarray(t["wavelength_um"]) - wl)))
            d = abs(beta * C0 / w - mode["neff"][0]) + 1e-3 * abs((t["te_fraction"][k] or 0) - (mode.get("te_fraction") or 0))
            if d < dist:
                best, dist = b["id"], d
        return best


def tuning(res: Chi2Results, disp: Chi2Results | None, i: int, length_mm: float, period_um: float | None, order: int,
           duty: float) -> tuple[dict[str, Any] | None, list[int | None], str]:
    """Phase-matching curve of coupling ``i`` on the dispersion of ``disp``: (curve, branch ids, message)."""
    from ..chi2 import qpm_factor, tuning_curve

    if disp is None or not disp.branches:
        return None, [None] * 3, "Solve the dispersion (step 1) to see phase matching against wavelength."
    if disp.key != res.key:
        return None, [None] * 3, "The dispersion shown was solved for another structure; solve it again."
    r = res.couplings[i]
    ids = [w["modes"][m]["branch"] if disp is res else disp.match_branch(w["wavelength_um"], w["modes"][m])
           for w, m in zip(res.waves, r["modes"])]
    if None in ids:
        return None, ids, "A mode of this combination is not on the dispersion curves (outside the band, or not solved)."
    wl = res.c["wavelengths_um"]
    nominal, sig = {"shg": (wl[0], None), "sfg": (wl[0], wl[1])}.get(res.process, (wl[2], wl[0]))
    try:
        t = tuning_curve(res.process, [disp.branches[b]["table"] for b in ids], nominal, sig,
                         r["kappa_per_sqrtW_cm"] * qpm_factor(order, duty), length_mm, period_um, order)
    except ValueError as exc:
        return None, ids, str(exc)
    return t, ids, ""


# ----------------------------------------------------------------------------------- figures
def branch_figure(res: Chi2Results, y: str = "neff", x: str = "wavelength_um", waves=None, picked=(), hide_box: bool = True,
                  height: int = 460) -> go.Figure:
    """Every branch of the band; dashed lines at the process wavelengths ``[(name, um)]``; picked branches bold.
    ``customdata`` = (branch id, sample)."""
    fig = go.Figure()
    ymin, ymax = [], []
    for b in res.branches:
        t = b["table"]
        X, Y = np.asarray(t[x], float), np.array([np.nan if v is None else v for v in t[y]], float)
        if hide_box:
            Y = np.where(np.asarray(t["edge_power_fraction"], float) > 0.01, np.nan, Y)
        if not np.isfinite(Y).any():
            continue
        on = b["id"] in picked
        te = np.asarray(t["te_fraction"], float)[np.isfinite(Y)]
        kind = "TE-like" if te.min() > 0.5 else "TM-like" if te.max() < 0.5 else "TE and TM"  # changes across the band
        col = PALETTE[b["id"] % len(PALETTE)]
        fig.add_trace(go.Scatter(
            x=X, y=Y, mode="lines+markers", name=f"{b['id']} ({kind})",
            line=dict(color=col, width=3.5 if on else 1.4), marker=dict(size=8 if on else 5, color=col),
            opacity=1.0 if on or not picked else 0.55, customdata=[[b["id"], k] for k in range(len(X))],
            hovertemplate=f"branch {b['id']}<br>%{{x:.5g}}<br>%{{y:.6g}}<extra></extra>"))
        ymin.append(np.nanmin(Y))
        ymax.append(np.nanmax(Y))
    lines: list[list] = []
    for name, wl in waves or []:  # one line for waves at the same wavelength
        if lines and abs(lines[-1][1] - wl) < 1e-6 * wl:
            lines[-1][0] += f", {name.lower()}"
        else:
            lines.append([name, wl])
    for name, wl in lines:
        pos = wl if x == "wavelength_um" else M.C_UM_THZ / wl
        fig.add_vline(x=pos, line=dict(color=INK, width=1, dash="dash"), annotation_text=name, annotation_font_size=11)
    fig.update_xaxes(title=label(x))
    fig.update_yaxes(title=label(y))
    fig.update_layout(legend_title_text="branch")
    return _layout(fig, height=height)


def thumbnail(v: dict[str, np.ndarray], z: np.ndarray, window: tuple | None = None, width: int = 206, height: int = 150) -> bytes:
    """A small PNG of ``z`` on the mesh view ``v`` with the region outlines, no axes."""
    import io

    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    x0, x1, y0, y1 = window or (v["x"].min(), v["x"].max(), v["y"].min(), v["y"].max())
    # keep the picture's aspect so that lengths are equal on both axes
    w, h = max(x1 - x0, (y1 - y0) * width / height), max(y1 - y0, (x1 - x0) * height / width)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lo, hi = min(0.0, float(np.nanmin(z))), float(np.nanmax(z)) or 1.0
    signed = lo < -1e-3 * hi
    if signed:
        hi = max(hi, -lo)
        lo = -hi
    fig = Figure(figsize=(width / 100, height / 100), dpi=200)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.tripcolor(v["x"], v["y"], v["tri"], np.nan_to_num(z), shading="gouraud", cmap="RdBu_r" if signed else "inferno", vmin=lo, vmax=hi)
    ax.add_collection(LineCollection(v["edges"], colors="#333a44" if signed else "#e8ecf2", linewidths=0.6))
    ax.set(xlim=(cx - w / 2, cx + w / 2), ylim=(cy - h / 2, cy + h / 2), aspect="equal", facecolor="white" if signed else "black")
    ax.set_xticks([])
    ax.set_yticks([])
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def components_figure(comps: dict[str, complex], d: np.ndarray | None = None, title: str = "", frame: str = "crystal",
                      height: int = 360) -> go.Figure:
    """Contributions of every d_iJ to kappa (they add up to it) and, last, the total."""
    keys = list(comps)
    v = np.array([comps[k] for k in keys])
    tot = v.sum()
    dv = np.asarray(d, float).ravel() if d is not None else np.full(len(keys), np.nan)
    fig = go.Figure(go.Bar(
        x=[f"d<sub>{k[1:]}</sub>" for k in keys] + ["total"], y=list(v.real) + [tot.real],
        marker_color=[PALETTE[0]] * len(keys) + [INK], customdata=[[i, x] for i, x in zip(v.imag, dv)] + [[tot.imag, np.nan]],
        hovertemplate="%{x}<br>Re = %{y:.5g}<br>Im = %{customdata[0]:.3g} 1/(√W cm)<br>d = %{customdata[1]:.4g} pm/V"
                      "<extra></extra>"))
    fig.update_yaxes(title="contribution to κ (1/(√W cm))")
    fig.update_xaxes(title=f"d component, {frame} axes (1..6 = {'XX, YY, ZZ, YZ, XZ, XY' if frame == 'crystal' else 'xx, yy, zz, yz, xz, xy'})")
    return _layout(fig, title, height=height)


def tuning_figure(t: dict[str, Any], height: int = 460) -> go.Figure:
    """QPM period of the branches (top) and the response of the grating (bottom) against wavelength."""
    x = np.asarray(t["axis_um"], float)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=False, vertical_spacing=0.2, row_heights=[0.45, 0.55])
    fig.add_trace(go.Scatter(x=x, y=t["qpm_period_um"], mode="lines", line=dict(color=PALETTE[0], width=2), showlegend=False,
                             hovertemplate="%{x:.5f} µm<br>period %{y:.5g} µm<extra></extra>"), 1, 1)
    if t.get("grating_period_um"):
        fig.add_hline(y=t["grating_period_um"], line=dict(color=INK, width=1, dash="dash"), row=1, col=1)
    p = np.asarray(t["qpm_period_um"], float)
    lo, hi = np.nanpercentile(p[np.isfinite(p)], [0, 90])
    ref = t.get("grating_period_um") or hi
    fig.update_yaxes(title="QPM period (µm)", range=[min(lo, ref) * 0.97, max(min(hi, 3 * ref), ref) * 1.03], row=1, col=1)
    if "pairs_per_s_GHz_mW" in t:
        y, name = np.asarray(t["pairs_per_s_GHz_mW"], float), "pairs/(s GHz mW)"
    elif "conversion_percent_per_W" in t:
        y, name = np.asarray(t["conversion_percent_per_W"], float), "conversion (%/W)"
    else:
        y, name = np.asarray(t["response"], float), "sinc²"
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=PALETTE[3], width=1.6), showlegend=False,
                             hovertemplate="%{x:.6f} µm<br>%{y:.4g}<extra></extra>"), 2, 1)
    on = x[np.asarray(t["response"], float) > 0.02]
    if on.size:  # zoom on the phase-matched band
        pad = max(0.15 * np.ptp(on), 2e-4 * on.mean())
        fig.update_xaxes(range=[max(on.min() - pad, x.min()), min(on.max() + pad, x.max())], row=2, col=1)
    ax = {"fundamental": "fundamental", "pump": "pump λ₁", "signal": "signal"}[t["axis"]]
    fig.update_xaxes(title=f"{ax} wavelength (µm)")
    fig.update_yaxes(title=name, rangemode="tozero", row=2, col=1)
    return _layout(fig, height=height)
