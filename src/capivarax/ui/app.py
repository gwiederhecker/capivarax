"""Panel application: structure, materials and orientation, mesh, runs and sweeps, modes, dispersion.

Launch with ``capivarax ui [--workspace DIR] [--no-watch] [--poll S] [--lock-folder]``.  The workspace is
also the watched folder: inputs and results that scripts (``capivarax.builder``) or the CLI write there
show up in the open session (``ui/watch.py``), and the folder can be changed from the Structure tab.  For a server deployment either
``capivarax ui --address 0.0.0.0 --allow-websocket-origin host:port --no-browser`` or
``panel serve path/to/capivarax/ui/app.py`` with ``CAPIVARAX_WORKSPACE`` set.

Everything heavy runs in a subprocess through the ``capivarax`` CLI, so the server stays
responsive, a run can be cancelled, and a run from the UI is exactly a run from the shell
(its ``input.yaml`` is kept in the run directory).  The UI holds no physics: it edits the
input, starts ``capivarax mesh | run | batch`` and reads the files they write.
"""

from __future__ import annotations

import copy
import html
import io
import json
import os
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import panel as pn
import yaml
from bokeh.models.widgets.tables import NumberFormatter

from .. import boundary as B
from ..symmetry import check_tensors
from ..transforms import twist_rate
from . import expr as X
from .brillouin_tab import BrillouinTab
from .chi2_tab import Chi2Tab
from .chi2_view import Chi2Results, is_chi2
from . import model as M
from . import plots as P
from . import sweeps as S
from . import watch as W
from .contextclick import ContextClickPlot
from .library_tab import TAB_NAME as LIBRARY_TAB
from .library_tab import LibraryTab

# Columns with a fixed width but content-driven height are intended; silence Bokeh's W-1005 about them.
from bokeh.core.validation import silence  # noqa: E402
from bokeh.core.validation.warnings import FIXED_SIZING_MODE  # noqa: E402

silence(FIXED_SIZING_MODE, True)

pn.extension("plotly", "tabulator", "codeeditor", sizing_mode="stretch_width")

# ----------------------------------------------------------------------------- look
NAVY, ACCENT, MUTED, LINE = "#16324f", "#2a6fbb", "#6b7a8c", "#e3e7ee"
RAW_CSS = f"""
body, #main, .main-content {{ background: #f3f5f8 !important; }}
#header {{ box-shadow: none !important; }}
.cx-title {{ font: 600 0.72rem/1.2 {P.FONT}; letter-spacing: .08em; text-transform: uppercase; color: {MUTED};
             margin: 0 0 4px 0; }}
.cx-note {{ font: 400 0.84rem/1.45 {P.FONT}; color: {MUTED}; }}
.cx-note code, .cx-kv code {{ background: #eef1f5; padding: 0 4px; border-radius: 4px; font-size: 0.92em; }}
.cx-tiles {{ display: flex; flex-wrap: wrap; gap: 10px; }}
.cx-tile {{ background: #fff; border: 1px solid {LINE}; border-radius: 10px; padding: 8px 14px; min-width: 116px; }}
.cx-tile .v {{ font: 600 1.22rem/1.25 {P.FONT}; color: {NAVY}; font-variant-numeric: tabular-nums; }}
.cx-tile .l {{ font: 500 0.70rem/1.2 {P.FONT}; color: {MUTED}; letter-spacing: .02em; }}
.cx-kv {{ border-collapse: collapse; width: 100%; font: 400 0.86rem/1.5 {P.FONT}; }}
.cx-kv td {{ padding: 2px 0; border-bottom: 1px solid #f0f2f5; vertical-align: top; }}
.cx-kv td:first-child {{ color: {MUTED}; padding-right: 14px; white-space: pre-wrap; }}
.cx-kv td:last-child {{ color: {P.INK}; text-align: right; font-variant-numeric: tabular-nums;
                         overflow-wrap: anywhere; }}
.cx-ok {{ color: #1a7f4b; font-weight: 600; }} .cx-bad {{ color: #b54708; font-weight: 600; }}
.cx-side h4 {{ font: 600 0.72rem/1.2 {P.FONT}; letter-spacing: .08em; text-transform: uppercase; color: {MUTED};
               margin: 14px 0 4px 0; }}
"""
if RAW_CSS not in pn.config.raw_css:
    pn.config.raw_css.append(RAW_CSS)

CARD = {"background": "#ffffff", "border": f"1px solid {LINE}", "border-radius": "10px", "padding": "10px 14px 8px 14px",
        "box-shadow": "0 1px 2px rgba(22,50,79,0.05)"}


def card(title: str, *objs: Any, **kw: Any) -> pn.Column:
    kw.setdefault("margin", (0, 12, 12, 0))
    head = [pn.pane.HTML(f"<div class='cx-title'>{html.escape(title)}</div>", margin=(0, 0, 2, 0))] if title else []
    return pn.Column(*head, *objs, styles=CARD, **kw)


def note(text: str, **kw: Any) -> pn.pane.HTML:
    return pn.pane.HTML(f"<div class='cx-note'>{text}</div>", **kw)


def tiles_html(items: list[tuple[str, str]]) -> str:
    return "<div class='cx-tiles'>" + "".join(
        f"<div class='cx-tile'><div class='v'>{html.escape(str(v))}</div><div class='l'>{html.escape(k)}</div></div>"
        for k, v in items) + "</div>"


def _hz(v: float) -> str:
    """A frequency in Hz with a readable prefix (D2/2pi of rings spans Hz to MHz)."""
    a = abs(float(v))
    for f, u in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")):
        if a >= f:
            return f"{v / f:.4g} {u}"
    return f"{v:.4g} Hz"


def kv_html(rows: list[tuple[str, str]]) -> str:
    return "<table class='cx-kv'>" + "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>" for k, v in rows) + "</table>"


def _num_format(col: str) -> str:
    if col in ("neff", "group_index", "neff_lab_estimate"):
        return "0.0000000"
    if col in ("wavelength_um", "frequency_THz"):
        return "0.000000"
    if col == "m":
        return "0.000000"
    if col in ("quality_factor",):
        return "0.000e+0"
    if col in ("neff_imag", "m_imag", "loss_dB_per_cm", "residual", "beta2_ps2_per_km", "D_ps_per_nm_km", "beta3_ps3_per_km",
               "beta4_ps4_per_km", "gamma_per_W_per_m"):
        return "0.000e+0"
    return "0.0000"


SPACINGS = {"uniform in wavelength": "wavelength", "uniform in frequency": "frequency"}
FIELD_PRESETS: dict[str, str | None] = {
    "|E|²": "E2", "|E|": "sqrt(E2)", "|Eₜ|": "sqrt(abs(Ex)**2 + abs(Ey)**2)", "S_z (Poynting)": "Sz",
    "Ex": "Ex", "Ey": "Ey", "Ez": "Ez", "Hx": "Hx", "Hy": "Hy", "Hz": "Hz", "|H|²": "H2",
    "|Ex|² + |Ey|²": "abs(Ex)**2 + abs(Ey)**2", "|Ez|² / |E|²": "abs(Ez)**2 / E2",
    "overlap density A·B: Re(Eₐ × H_b*)_z": "0.5*real(Ex*conj(Hy_b) - Ey*conj(Hx_b))",
    "beat pattern |Eₐ + E_b|²": "abs(Ex+Ex_b)**2 + abs(Ey+Ey_b)**2 + abs(Ez+Ez_b)**2",
    "custom expression": None,
}
#: the same in cylindrical coordinates (components r, phi, z; E_t is the part in the mesh plane, E_r and E_z)
FIELD_PRESETS_CYL: dict[str, str | None] = {
    "|E|²": "E2", "|E|": "sqrt(E2)", "|Eₜ| (r, z)": "sqrt(abs(Er)**2 + abs(Ez)**2)", "S_φ (Poynting)": "Sphi",
    "Er": "Er", "Eφ": "Ephi", "Ez": "Ez", "Hr": "Hr", "Hφ": "Hphi", "Hz": "Hz", "|H|²": "H2",
    "|Er|² + |Ez|²": "abs(Er)**2 + abs(Ez)**2", "|Eφ|² / |E|²": "abs(Ephi)**2 / E2",
    "overlap density A·B: Re(Eₐ × H_b*)_φ": "0.5*real(Ez*conj(Hr_b) - Er*conj(Hz_b))",
    "beat pattern |Eₐ + E_b|²": "abs(Er+Er_b)**2 + abs(Ephi+Ephi_b)**2 + abs(Ez+Ez_b)**2",
    "custom expression": None,
}
_FN_HELP = ("Operators <code>+ - * / **</code>; functions <code>abs real imag conj angle sqrt exp log log10 sin "
            "cos arctan2 maximum minimum sign</code>.")
FIELD_HELP = ("Names: <code>Ex Ey Ez Hx Hy Hz</code> (complex, H as Z₀H), <code>E2</code>, <code>H2</code>, "
              "<code>Sz</code>, <code>x</code>, <code>y</code>; the same with <code>_b</code> for mode B. " + _FN_HELP
              + " Example: <code>abs(Ex)**2 - abs(Ey)**2</code>, <code>real(Ex*conj(Ex_b))</code>.")
FIELD_HELP_CYL = ("Cylindrical components (z = rotation axis, mesh y): <code>Er Ephi Ez Hr Hphi Hz</code> (complex, H as "
                  "Z₀H), <code>E2</code>, <code>H2</code>, <code>Sphi</code> (power flow along φ), <code>x</code>, "
                  "<code>y</code> (mesh coordinates); the same with <code>_b</code> for mode B. " + _FN_HELP
                  + " Example: <code>abs(Er)**2 - abs(Ez)**2</code>.")
PART_OPTIONS = {"real, phase-aligned": "aligned", "abs": "abs", "real": "real", "imag": "imag", "phase": "phase"}
PART_FUN = {"abs": np.abs, "aligned": M.phase_aligned, "real": np.real, "imag": np.imag, "phase": np.angle}
PML_REFLECTIONS = ["1e-4", "1e-6", "1e-8", "1e-10", "1e-12"]
WALLS_X = {"none (full width)": "", "PEC wall: Ex even, Ey odd (quasi-TE0)": "pec",
           "PMC wall: Ey even, Ex odd (quasi-TM0)": "pmc"}
WALLS_Y = {"none (full height)": "", "PEC wall: Ey even, Ex odd": "pec", "PMC wall: Ex even, Ey odd": "pmc"}
#: geometry.twist keys and their labels in the twist selector
TWIST_KEYS = {"period_mm": "period (mm)", "rate_per_mm": "rate (rad/mm)", "period": "period (µm)", "rate": "rate (rad/µm)"}
TWIST_MODES = ["none", *TWIST_KEYS.values()]
EULER_SEQS = ["ZXZ", "ZYZ", "XYZ", "ZYX", "YXZ", "zxz", "zyz", "xyz", "zyx"]
N_LEVELS = 3
_trapz = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz


def _stiffness_text(mat, spec, cylindrical: bool = False) -> str:
    """Crystal and lab-frame stiffness (GPa), density and the bulk velocities along z, for the
    mechanical solver; flags a stiffness labelled isotropic that is not (c44 != (c11 - c12)/2).
    ``cylindrical``: the oriented stiffness in cylindrical components (rr, φφ, zz, φz, rz, rφ) at φ = 0."""
    if mat.stiffness is None or mat.density is None:
        return "No elastic data (density, stiffness): this region is void for the mechanical solver."
    from ..rotations import rotate_voigt_stiffness

    C = np.asarray(mat.stiffness, float)
    Cl = rotate_voigt_stiffness(C, mat.rotation(spec))
    rho = float(mat.density)
    G = np.array([[Cl[4, 4], Cl[4, 3], Cl[4, 2]], [Cl[3, 4], Cl[3, 3], Cl[3, 2]], [Cl[2, 4], Cl[2, 3], Cl[2, 2]]])
    v = np.sqrt(np.sort(np.linalg.eigvalsh(G)) / rho)
    def table(A):  # compact Markdown table (a 6x6 code block wraps in the narrow card)
        head = "| " + " | ".join(str(i) for i in range(1, 7)) + " |\n" + "|---:" * 6 + "|\n"
        return head + "\n".join("| " + " | ".join(f"{x:.1f}" if abs(x) > 5e-3 else "0" for x in r) + " |" for r in A)

    if cylindrical:
        from ..components import CYLINDRICAL, voigt_components

        Cc = voigt_components(Cl, CYLINDRICAL)
        head = "| " + " | ".join(("rr", "φφ", "zz", "φz", "rz", "rφ")) + " |\n" + "|---:" * 6 + "|\n"
        tab = head + "\n".join("| " + " | ".join(f"{x:.1f}" if abs(x) > 5e-3 else "0" for x in r) + " |"
                                for r in Cc / 1e9)
        txt = (f"**C crystal** (GPa), ρ = {rho:g} kg/m³:\n\n{table(C / 1e9)}\n\n"
               f"**C in cylindrical components** (r, φ, z; z = rotation axis), at φ = 0, GPa:\n\n{tab}\n\n"
               f"Bulk velocities along φ: {', '.join(f'{x:.1f}' for x in v)} m/s")
    else:
        txt = (f"**C crystal** (GPa), ρ = {rho:g} kg/m³:\n\n{table(C / 1e9)}\n\n"
               f"**C lab** = M C Mᵀ (Bond matrix of R, GPa):\n\n{table(Cl / 1e9)}\n\n"
               f"Bulk velocities along z (lab): {', '.join(f'{x:.1f}' for x in v)} m/s")
    iso = abs(C[3, 3] - 0.5 * (C[0, 0] - C[0, 1])) / max(abs(C[3, 3]), 1.0)
    if str(mat.crystal_class or "").lower() == "isotropic" and iso > 1e-3:
        txt += (f"\n\n**Note**: labelled isotropic but c44 = {C[3, 3] / 1e9:.4g} GPa differs from (c11 − c12)/2 = "
                f"{0.5 * (C[0, 0] - C[0, 1]) / 1e9:.4g} GPa ({100 * iso:.1f} %): the solver uses the full (cubic) tensor.")
    return txt


def _fmt_matrix(A: np.ndarray, digits: int = 6) -> str:
    A = np.asarray(A)
    rows = []
    for r in A:
        cells = []
        for v in r:
            if np.iscomplexobj(A) and abs(np.imag(v)) > 1e-12:
                cells.append(f"{v.real:+.{digits}f}{v.imag:+.2e}j")
            else:
                cells.append(f"{np.real(v):+.{digits}f}")
        rows.append("  ".join(cells))
    return "```\n" + "\n".join(rows) + "\n```"


def _examples(workspace: str) -> dict[str, str]:
    """Example inputs: the built-in default plus any examples/*.yaml next to the package or in the workspace."""
    out = {"TFLN ridge (built-in default)": M.DEFAULT_INPUT}
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, "..", "..", "..", "examples"), os.path.join(workspace, "examples")):
        d = os.path.normpath(d)
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.endswith((".yaml", ".yml")):
                    with open(os.path.join(d, fn), encoding="utf-8") as fh:
                        out[f"examples/{fn}"] = fh.read()
    return out


def _parse_values(text: str) -> list[float] | None:
    vals = [v for v in re.split(r"[,;\s]+", (text or "").strip()) if v]
    return [float(v) for v in vals] if vals else None


class App(BrillouinTab, Chi2Tab, LibraryTab):
    def __init__(self, workspace: str = ".", watch: bool = True, poll_s: float = 1.5, lock_folder: bool = False):
        self.workspace = os.path.abspath(workspace)
        os.makedirs(self.workspace, exist_ok=True)
        # folder watching (see _build_folder): the input file the editor is tied to, and its text as last
        # loaded or saved, so edits that are not on disk yet are never replaced without asking
        self.watch_default, self.poll_s, self.lock_folder = bool(watch), float(poll_s), bool(lock_folder)
        self.watcher: W.FolderWatcher | None = None
        self.input_path: str | None = None
        self._clean_text = ""
        self._pending: tuple[str, str] | None = None  # ("open" | "reload", path) waiting for the user
        self._fo_events: list[str] = []
        self._watch_cb = None
        self.cfg: dict[str, Any] = M.parse_input(M.DEFAULT_INPUT)
        self.lib = None
        self.results: M.Results | None = None
        self.sweep: S.SweepResults | None = None
        self.sweep_rows: list[dict[str, Any]] = []
        self.job: M.Job | None = None
        self.job_dir: str | None = None
        self.ac_job: M.Job | None = None
        self.ac_job_dir: str | None = None
        self.ac_results: M.AcousticResults | None = None
        self.ac_rows: list[dict[str, Any]] = []
        self.mesh_job: M.Job | None = None
        self.mesh_path: str | None = None
        self.mesh_counts: tuple[int, int] | None = None
        self.problems: list[str] = []
        self._syncing = False
        self.tabs: pn.Tabs | None = None
        self.last_mesh: dict[str, np.ndarray] | None = None
        self.void_mats: set[str] = set()
        self.physics = pn.widgets.RadioButtonGroup(options={"Optical": "optical", "Mechanical": "mechanical"},
                                                   value="optical", button_type="primary", button_style="outline",
                                                   sizing_mode="stretch_width")
        self.physics.param.watch(self._on_physics, "value")
        # settings of the solver that is not shown, restored when switching back (see M.physics_settings)
        self._saved_settings: dict[str, dict[str, Any] | None] = {"optical": None, "acoustic": None}
        self.examples = _examples(self.workspace)
        self.status = pn.pane.HTML("", css_classes=["cx-side"])
        self._build_structure()
        self._build_orientation()
        self._build_mesh()
        self._build_run()
        self._build_modes()
        self._build_dispersion()
        self._build_sweeps()
        self._build_acoustic()
        self._build_brillouin()
        self._build_chi2()
        self._build_library()
        self._set_cfg(self.cfg, source="init")
        self._mark_clean()
        self._refresh_results_list()
        self._refresh_sweep_list()
        self._set_folder(self.workspace, initial=True)

    # ================================================================== state sync
    def _set_cfg(self, cfg: dict[str, Any], source: str) -> None:
        """Make ``cfg`` the current input and refresh every view that depends on it."""
        self.cfg = cfg
        self._syncing = True
        try:
            if source != "editor":
                self.editor.value = M.dump_input(cfg)
            if source != "forms" and M.physics_of(cfg) == "optical":
                self._cfg_to_forms(cfg)
            if hasattr(self, "br_pump"):
                self._br_cfg_to_forms(cfg)
            if hasattr(self, "ch_process"):
                self._ch_cfg_to_forms(cfg)
            if source != "coords":
                self._coords_to_forms(cfg)
            if source != "mesh":
                g = cfg.get("geometry", {}).get("mesh", {}) or {}
                self.mesh_size.value = float(g.get("size", 0.1))
                self.mesh_order.value = int(g.get("order", 1))
            pars = {S.param_label(p): p for p in S.numeric_paths(cfg)}
            for lv in self.ps_levels:
                cur = lv["par"].value
                lv["par"].options = pars
                lv["par"].value = cur if cur in pars.values() else (next(iter(pars.values())) if pars else None)
        finally:
            self._syncing = False
        try:
            self.lib = M.library_of(cfg, self.workspace)
            lib_msg = None
        except Exception as e:  # noqa: BLE001
            self.lib, lib_msg = None, f"material library: {e}"
        problems = M.validate_input(cfg)
        if lib_msg:
            problems.append(lib_msg)
        if self.lib is not None:
            for r in M.region_list(cfg):
                if r.get("material") not in self.lib:
                    problems.append(f"region {r['name']}: material {r.get('material')!r} is not in the library")
        sym_problems = self._symmetry_problems(cfg)
        problems += self._twist_problems(cfg)
        self.problems = problems
        # the Optical | Mechanical switch always shows the solver the current input is for
        if source == "file":  # a new input: settings put aside for the other solver belonged to the old one
            self._saved_settings = {"optical": None, "acoustic": None}
        want = "mechanical" if M.physics_of(cfg) == "acoustic" else "optical"
        if self.physics.value != want:
            self.physics.value = want
        self.void_mats = self._void_materials()
        allp = problems + sym_problems
        self.messages.object = ("**Check the input**\n\n" + "\n".join(f"* {p}" for p in allp)) if allp else "Input is valid."
        self.messages.alert_type = "warning" if allp else "success"
        self._refresh_geometry()
        self._refresh_region_table()
        if hasattr(self, "ac_solids"):
            self._ac_refresh_solids(from_cfg=source != "ac_forms")
        names = [r["name"] for r in M.region_list(cfg)]
        cur = self.or_region.value
        self.or_region.options = names
        if cur in names:
            self.or_region.value = cur
        elif names:
            self.or_region.value = next((r["name"] for r in M.region_list(cfg) if r.get("orientation")), names[-1])
        self._refresh_orientation()
        self.sweep_preview.object = f"<div class='cx-note'>{self._sweep_text(cfg)}</div>"
        self._refresh_sweep_summary()
        self._refresh_dof_estimate()
        self._refresh_status()
        self._ml_cfg_changed()

    def _refresh_status(self) -> None:
        cfg = self.cfg
        g = cfg.get("geometry", {}) or {}
        s = cfg.get("solver", {}) or {}
        el = s.get("element", {}) or {}
        sym = {k: v for k, v in (g.get("symmetry") or {}).items() if v}
        wls = M.wavelengths_of(cfg)
        ok = not self.problems
        rows: list[tuple[str, str]] = [
            ("Regions", str(len(M.region_list(cfg)))),
            ("Domain solved", {0: "full", 1: "half", 2: "quarter"}[len(sym)]
             + (" (" + ", ".join(f"{k}: {v.upper()}" for k, v in sym.items()) + ")" if sym else "")),
            ("Element", f"{el.get('family', 'N1curl')} {el.get('degree', 2)}"),
            ("Wavelengths", f"{wls[0]:g} µm" if len(wls) == 1 else (f"{len(wls)}: {min(wls):g} to {max(wls):g} µm" if wls else "-")),
        ]
        if cfg.get("physics") == "acoustic":
            qs = M.wavelengths_of({"wavelength": cfg.get("wavenumber")}) if cfg.get("wavenumber") is not None else []
            rows[2] = ("Element", f"Lagrange {el.get('degree', 2)} (acoustic)")
            rows[3] = ("Wavenumbers q", f"{qs[0]:g} /µm" if len(qs) == 1 else (f"{len(qs)}: {min(qs):g} to {max(qs):g} /µm" if qs else "-"))
            if (cfg.get("geometry") or {}).get("coordinates") and cfg.get("azimuthal_order") is not None:
                ms = M.orders_of(cfg.get("azimuthal_order"))
                rows[3] = ("Orders m", f"{ms[0]:g}" if len(ms) == 1 else (f"{len(ms)}: {min(ms):g} to {max(ms):g}" if ms else "-"))
        if "dispersion" in cfg:
            rows.append(("Dispersion", "tracked mode"))
        levels = self._levels(quiet=True)
        if levels:
            rows.append(("Parameter sweep", " × ".join(str(len(S.level_values(lv))) for lv in levels) + " points"))
        if self.mesh_counts:
            est = M.dof_estimate(*self.mesh_counts, el.get("family", "N1curl"), int(el.get("degree", 2)))
            rows += [("Mesh", f"{self.mesh_counts[1]:,} triangles"), ("DOFs (estimate)", f"{est['total']:,}")]
        txt = (f"<h4>Input</h4><div><b>{html.escape(str(cfg.get('name') or 'unnamed'))}</b> · "
               f"<span class='{'cx-ok' if ok else 'cx-bad'}'>{'valid' if ok else 'needs attention'}</span></div>"
               + kv_html(rows))
        mech = M.physics_of(cfg) == "acoustic"
        j, jdir = (self.ac_job, self.ac_job_dir) if mech else (self.job, self.job_dir)
        if j is not None:
            state = "running" if j.running else ("finished" if j.ok else "failed or cancelled")
            txt += f"<h4>Last job</h4>" + kv_html([("State", state), ("Kind", "parameter sweep" if j.kind == "batch" else "run"),
                                                  ("Directory", os.path.basename(jdir or ""))])
        r = self.ac_results if mech else self.results
        if r is not None:
            m = r.data.get("mesh", {})
            rr = [("Name", r.name)]
            if m.get("num_dofs"):
                rr.append(("DOFs", f"{m['num_dofs']:,}"))
            if "elapsed_s" in r.data:
                rr.append(("Time", f"{r.data['elapsed_s']:.1f} s"))
            txt += "<h4>Loaded results</h4>" + kv_html(rr)
        watching = (f"watched for new inputs and results (every {self.poll_s:g} s)"
                    if getattr(self, "fo_watch", None) is not None and self.fo_watch.value else "not watched")
        txt += (f"<h4>Folder</h4><div class='cx-note'><code>{html.escape(self.workspace)}</code>, {watching}.<br>"
                "Every run keeps its <code>input.yaml</code> under <code>runs/</code> and can be repeated with "
                "<code>capivarax run</code>.</div>")
        self.status.object = txt
        self._refresh_file_state()

    # ================================================================== 1 structure
    def _build_structure(self) -> None:
        self.editor = pn.widgets.CodeEditor(value="", language="yaml", theme="chrome", height=640,
                                            sizing_mode="stretch_width")
        self.editor.param.watch(self._on_editor, "value")
        self.file_in = pn.widgets.FileInput(accept=".yaml,.yml,.json", multiple=False, width=250)
        self.file_in.param.watch(self._on_file, "value")
        self.example = pn.widgets.Select(name="Example", options=list(self.examples), width=300)
        load_ex = pn.widgets.Button(name="Load example", button_type="primary", button_style="outline", width=130,
                                    align="end")
        load_ex.on_click(lambda e: self._load_text(self.examples[self.example.value]))
        self.download = pn.widgets.FileDownload(callback=self._download_input, filename="input.yaml",
                                                label="Save input (YAML)", button_type="primary", width=200)
        self.messages = pn.pane.Alert("", alert_type="success", margin=(0, 12, 10, 0))
        self.geom_pane = pn.pane.Plotly(height=440)
        self.sym_x = pn.widgets.Select(name="Mirror plane x = x_c (vertical)", options=WALLS_X, value="", width=330)
        self.sym_y = pn.widgets.Select(name="Mirror plane y = y_c (horizontal)", options=WALLS_Y, value="", width=330)
        self.sym_note = note("")
        self.tw_mode = pn.widgets.Select(name="Twist", options=TWIST_MODES, value="none", width=170)
        self.tw_value = pn.widgets.FloatInput(name="value (sign = handedness)", value=None, step=0.1, width=180)
        self.tw_cx = pn.widgets.FloatInput(name="axis x (µm)", value=0.0, step=0.1, width=100)
        self.tw_cy = pn.widgets.FloatInput(name="axis y (µm)", value=0.0, step=0.1, width=100)
        self.tw_note = note("")
        self.pml_on = pn.widgets.Checkbox(name="Perfectly matched layer (PML) inside the domain edges", value=False)
        self.pml_shape = pn.widgets.Select(name="Shape", options=["rectangular", "circular"], value="rectangular",
                                           width=130)
        self.pml_d = pn.widgets.FloatInput(name="Thickness (µm)", value=1.0, start=1e-3, step=0.1, width=130)
        self.pml_order = pn.widgets.IntInput(name="Profile order", value=2, start=0, end=6, width=110)
        self.pml_R = pn.widgets.Select(name="Target reflection", options=PML_REFLECTIONS, value="1e-8", width=130)
        self.co_sys = pn.widgets.RadioButtonGroup(options={"Cartesian (straight guide)": "cartesian",
                                                           "Cylindrical (axisymmetric resonator)": "cylindrical"},
                                                  value="cartesian", button_type="primary", button_style="outline")
        self.co_axis = pn.widgets.FloatInput(name="Rotation axis at x (µm)", value=0.0, step=0.5, width=170)
        self.co_R = pn.widgets.FloatInput(name="Reference radius R (µm, blank = outer radius)", value=None, start=0.0,
                                          step=0.5, width=290)
        self.co_frame = pn.widgets.Select(name="Material tensors", options={
            "lab frame (must be axisymmetric)": "lab", "local frame (r, φ, z), co-rotating crystal": "local"},
            value="lab", width=300)
        self.co_note = note("")
        for w in (self.co_sys, self.co_axis, self.co_R, self.co_frame):
            w.param.watch(self._on_coords, "value")
        self.co_card = card("Coordinate system", self.co_sys, pn.Row(self.co_axis, self.co_R), self.co_frame,
                            self.co_note)
        self.region_table = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, height=210, layout="fit_data_stretch",
                                                 selectable=1, theme="simple")
        self.region_table.on_edit(self._on_region_edit)
        self.region_table.param.watch(self._on_region_select, "selection")
        self.sym_card = card("Domain symmetry", pn.Row(self.sym_x, self.sym_y), self.sym_note)
        self.optical_only = [
            card("Twist (helicoidal coordinates)", pn.Row(self.tw_mode, self.tw_value, self.tw_cx, self.tw_cy), self.tw_note),
        ]
        self.pml_card = card("Absorbing boundary (PML)", self.pml_on, pn.Row(self.pml_shape, self.pml_d, self.pml_order, self.pml_R),
                     note("Complex coordinate stretch in the outer part of the domain, so leaky modes get a complex "
                          "n<sub>eff</sub> and a loss. <b>Rectangular</b>: frame of a rectangular domain. "
                          "<b>Circular</b>: radial stretch in the annulus of a circular domain (or r &gt; min(w, h)/2 "
                          "&minus; d in a rectangle); better suited to round structures. For leaky modes set "
                          "<b>n target</b> (<b>Run &amp; sweeps</b>) just below the cladding index: the PML strength is tuned to the "
                          "grazing radiation of such modes. A rectangular frame is not applied on symmetry planes."))
        self.mech_note = pn.pane.Alert("Mechanical solver: twist and symmetry are optical-only and are not used "
                                       "(the acoustic PML is in <b>Boundaries</b>). "
                                       "Hatched regions have no elastic data (no material): they are left out and the "
                                       "solid surface next to them is traction-free unless clamped in "
                                       "<b>Boundaries</b>.", alert_type="info", visible=False)
        self._build_folder()
        self.tab_structure = pn.Row(
            pn.Column(
                self.folder_card,
                card("Input file", self.fo_file, pn.Row(self.fo_save, self.fo_saveas_name, self.fo_saveas),
                     pn.Row(self.example, load_ex), pn.Row(self.file_in, self.download), self.editor,
                     note("Same YAML as <code>capivarax run</code>. The forms in the other tabs write into it."),
                     sizing_mode="stretch_width"),
                width=580, sizing_mode="fixed"),
            pn.Column(
                self.messages,
                card("Cross-section", self.geom_pane),
                self.co_card,
                self.optical_only[0],
                self.mech_note,
                card("Regions", self.region_table,
                     note("Material and mesh sizes are editable here; orientation is set in <b>Materials &amp; "
                          "orientation</b>. Later regions override earlier ones where they overlap."))),
        )

    # ---- watched folder: inputs written by scripts (capivarax.builder) or the CLI appear here
    def _build_folder(self) -> None:
        self.fo_path = pn.widgets.TextInput(name="Folder (inputs are read and runs stored here)", value=self.workspace,
                                            width=420, disabled=self.lock_folder)
        self.fo_use = pn.widgets.Button(name="Use folder", button_type="primary", width=110, align="end",
                                        disabled=self.lock_folder)
        self.fo_use.on_click(lambda e: self._set_folder(self.fo_path.value))
        self.fo_browse = pn.widgets.Select(name="Browse", options={}, width=420, disabled=self.lock_folder)
        self.fo_browse.param.watch(self._on_browse, "value")
        self.fo_watch = pn.widgets.Checkbox(name="Watch for new and changed files", value=self.watch_default)
        self.fo_follow = pn.widgets.Checkbox(name="Open new inputs and results automatically", value=True)
        self.fo_watch.param.watch(lambda e: self._refresh_status(), "value")
        self.fo_check = pn.widgets.Button(name="Check now", width=110, align="end")
        self.fo_check.on_click(lambda e: self._poll_folder(force=True))
        self.fo_inputs = pn.widgets.Select(name="Inputs in this folder (newest first)", options={}, width=420)
        self.fo_open = pn.widgets.Button(name="Open", button_type="primary", button_style="outline", width=110,
                                         align="end")
        self.fo_open.on_click(lambda e: self.fo_inputs.value and self._request_open(self.fo_inputs.value))
        self.fo_alert = pn.pane.Alert("", alert_type="warning", visible=False, margin=(4, 0, 4, 0))
        self.fo_discard = pn.widgets.Button(name="Discard my edits", button_type="warning", width=200, visible=False)
        self.fo_keep = pn.widgets.Button(name="Keep my edits", button_type="primary", button_style="outline",
                                         width=150, visible=False)
        self.fo_discard.on_click(lambda e: self._resolve_pending(discard=True))
        self.fo_keep.on_click(lambda e: self._resolve_pending(discard=False))
        self.fo_log = pn.pane.HTML("", margin=(0, 0, 0, 0))
        self.fo_file = pn.pane.HTML("", margin=(0, 0, 4, 0))
        self.fo_save = pn.widgets.Button(name="Save", button_type="primary", width=90, align="end", disabled=True)
        self.fo_save.on_click(lambda e: self._save_input())
        self.fo_saveas_name = pn.widgets.TextInput(name="Save as (in the folder)", placeholder="my_guide.yaml",
                                                   width=250)
        self.fo_saveas = pn.widgets.Button(name="Save as", button_type="primary", button_style="outline", width=100,
                                           align="end")
        self.fo_saveas.on_click(lambda e: self._save_input(self.fo_saveas_name.value))
        self.folder_card = card(
            "Folder", pn.Row(self.fo_path, self.fo_use), pn.Row(self.fo_browse, self.fo_check),
            pn.Row(self.fo_watch, self.fo_follow),
            pn.Row(self.fo_inputs, self.fo_open), self.fo_alert, pn.Row(self.fo_discard, self.fo_keep), self.fo_log,
            note("A script that saves an input here (<code>Model.save</code>) or runs it (<code>capivarax run</code>, "
                 "<code>Model.run</code>) shows up in this session: new inputs open in the editor and new results in "
                 "<b>Modes</b>, unless you have edits that are not saved; then you are asked first."),
            sizing_mode="stretch_width")

    def _set_folder(self, folder: str, initial: bool = False) -> None:
        """Make ``folder`` the workspace: runs go there, and its inputs and results are listed and watched."""
        folder = os.path.abspath(os.path.expanduser((folder or "").strip() or "."))
        if not os.path.isdir(folder):
            self._fo_event(f"<b>{html.escape(folder)}</b> is not a folder", bad=True)
            return
        changed = folder != self.workspace
        self.workspace = folder
        self.watcher = W.FolderWatcher(folder)
        self.watcher.scan()  # baseline: what is there now is listed, not announced
        self._fill_browse(folder)
        self._refresh_inputs_list()
        if changed or initial:
            self.examples = _examples(folder)
            self.example.options = list(self.examples)
        if changed:
            self._refresh_results_list()
            self._refresh_sweep_list()
            self._fo_event(f"Now using <code>{html.escape(folder)}</code>")
        self._refresh_status()

    def _fill_browse(self, folder: str) -> None:
        opts = {"(pick a folder to move to)": ""}
        if os.path.dirname(folder) != folder:
            opts["↑ parent folder"] = ".."
        for d in W.list_subfolders(folder):
            opts[d + "/"] = d
        self._browsing = True
        try:
            self.fo_browse.options = opts
            self.fo_browse.value = ""
        finally:
            self._browsing = False

    def _on_browse(self, event) -> None:
        if getattr(self, "_browsing", False) or not event.new:
            return
        base = self.fo_path.value.strip() or self.workspace
        new = os.path.normpath(os.path.join(os.path.abspath(os.path.expanduser(base)), event.new))
        self.fo_path.value = new
        self._fill_browse(new)

    def _refresh_inputs_list(self) -> None:
        paths = self.watcher.inputs if self.watcher else []
        opts = {os.path.relpath(p, self.workspace): p for p in paths}
        cur = self.fo_inputs.value
        self.fo_inputs.options = opts
        if self.input_path in paths:
            self.fo_inputs.value = self.input_path
        elif cur in paths:
            self.fo_inputs.value = cur
        elif paths:
            self.fo_inputs.value = paths[0]

    def _fo_event(self, text: str, bad: bool = False) -> None:
        stamp = time.strftime("%H:%M:%S")
        cls = " class='cx-bad'" if bad else ""
        self._fo_events = [f"<div{cls}>{stamp} · {text}</div>", *self._fo_events][:4]
        self.fo_log.object = "<div class='cx-note'>" + "".join(self._fo_events) + "</div>"

    def _rel(self, path: str) -> str:
        r = os.path.relpath(path, self.workspace)
        return path if r.startswith("..") else r

    # ---- the input file tied to the editor
    def _mark_clean(self) -> None:
        self._clean_text = M.dump_input(self.cfg)
        self._refresh_file_state()

    def _dirty(self) -> bool:
        """Edits (forms or editor) that are not in the file, or not in the example/upload they started from."""
        if M.dump_input(self.cfg) != self._clean_text:
            return True
        try:
            return M.parse_input(self.editor.value) != self.cfg
        except Exception:  # noqa: BLE001  (editor holds YAML that does not parse: unsaved by definition)
            return True

    def _refresh_file_state(self) -> None:
        if not hasattr(self, "fo_file"):
            return
        dirty = self._dirty()
        if self.input_path:
            state = "<span class='cx-bad'>unsaved edits</span>" if dirty else "<span class='cx-ok'>saved</span>"
            gone = "" if os.path.exists(self.input_path) else " (deleted on disk; Save writes it again)"
            txt = f"Editing <code>{html.escape(self._rel(self.input_path))}</code> · {state}{gone}"
        else:
            txt = ("Not tied to a file (example, upload or new input)"
                   + (", <span class='cx-bad'>edited</span>" if dirty else "") + ". <b>Save as</b> puts it in the folder.")
        self.fo_file.object = f"<div class='cx-note'>{txt}</div>"
        self.fo_save.disabled = not self.input_path

    def _open_input(self, path: str) -> bool:
        try:
            txt = W.read_input_text(path)
            cfg = M.parse_input(txt)
        except Exception as e:  # noqa: BLE001
            self._fo_event(f"could not read <code>{html.escape(self._rel(path))}</code>: {html.escape(str(e))}", bad=True)
            return False
        self._set_cfg(cfg, source="file")
        self.input_path = os.path.abspath(path)
        self._mark_clean()
        self._refresh_inputs_list()
        return True

    def _request_open(self, path: str) -> None:
        """Open ``path`` in the editor, asking first if that would drop unsaved edits."""
        if self._dirty():
            self._ask("open", path)
        elif self._open_input(path):
            self._fo_event(f"opened <code>{html.escape(self._rel(path))}</code>")

    def _ask(self, action: str, path: str) -> None:
        self._pending = (action, path)
        rel = html.escape(self._rel(path))
        if action == "reload":
            msg = (f"<b>{rel}</b> changed on disk, and you have edits here that are not saved. Discard them and load "
                   "the file, or keep them (<b>Save</b> then overwrites the file).")
        else:
            msg = (f"Open <b>{rel}</b>? You have edits that are not saved; opening discards them. Keep them to "
                   "<b>Save</b> or <b>Save as</b> first.")
        self.fo_alert.object = msg
        self.fo_alert.visible = self.fo_discard.visible = self.fo_keep.visible = True

    def _resolve_pending(self, discard: bool) -> None:
        pend, self._pending = self._pending, None
        self.fo_alert.visible = self.fo_discard.visible = self.fo_keep.visible = False
        if not pend:
            return
        action, path = pend
        if discard:
            if self._open_input(path):
                self._fo_event(f"{'reloaded' if action == 'reload' else 'opened'} <code>"
                               f"{html.escape(self._rel(path))}</code>, edits discarded")
        else:
            self._fo_event(f"kept your edits; <code>{html.escape(self._rel(path))}</code> was not loaded")

    def _save_input(self, name: str | None = None) -> None:
        """Write the current input to its file (``name`` None) or to ``name`` in the folder (Save as)."""
        if name is None:
            path = self.input_path
            if not path:
                return
        else:
            name = (name or "").strip()
            if not name or os.path.isabs(name) or ".." in name.replace("\\", "/").split("/"):
                self._fo_event("Save as: give a file name inside the folder, e.g. <code>my_guide.yaml</code>", bad=True)
                return
            if not name.lower().endswith(W.INPUT_EXTENSIONS):
                name += ".yaml"
            path = os.path.join(self.workspace, name)
            if os.path.exists(path) and os.path.abspath(path) != self.input_path:
                self._fo_event(f"<code>{html.escape(name)}</code> exists already; pick another name (or open it and "
                               "use Save)", bad=True)
                return
        text = (json.dumps(self.cfg, indent=2) + "\n" if path.lower().endswith(".json") else M.dump_input(self.cfg))
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        except OSError as e:
            self._fo_event(f"could not save: {html.escape(str(e))}", bad=True)
            return
        self.input_path = os.path.abspath(path)
        if self._pending and self._pending[1] == self.input_path:  # saving answers a pending reload: ours wins
            self._resolve_pending(discard=False)
        if self.watcher:
            self.watcher.acknowledge(path)
            self.watcher.scan()
            self._refresh_inputs_list()
        self._mark_clean()
        self._fo_event(f"saved <code>{html.escape(self._rel(path))}</code>")

    # ---- polling
    def _start_watch(self) -> None:
        if self._watch_cb is None:
            self._watch_cb = pn.state.add_periodic_callback(self._poll_folder, period=int(self.poll_s * 1000))

    def _poll_folder(self, force: bool = False) -> None:
        """One look at the folder (periodic callback, or ``force`` from Check now); reacts to what scripts or
        the CLI wrote.  A file is reported once it has stopped changing, so Check now looks twice."""
        if self.watcher is None or not (self.fo_watch.value or force):
            return
        try:
            ch = self.watcher.scan()
            if force and not ch:
                time.sleep(0.05)
                ch = self.watcher.scan()
        except Exception as e:  # noqa: BLE001
            self._fo_event(f"could not scan the folder: {html.escape(str(e))}", bad=True)
            return
        if not ch:
            return
        self._refresh_inputs_list()
        follow = self.fo_follow.value
        cur = self.input_path
        if cur and cur in ch.changed_inputs + ch.new_inputs:
            self._open_file_changed(cur)
        if cur and cur in ch.removed_inputs:
            self._fo_event(f"<code>{html.escape(self._rel(cur))}</code> was deleted on disk", bad=True)
        # new inputs, and other inputs a script saved again (re-running a script is the usual loop)
        new = [p for p in ch.new_inputs + ch.changed_inputs if p != cur]
        if new:
            rel = ", ".join(f"<code>{html.escape(self._rel(p))}</code>" for p in new)
            if follow and self._pending is None and not self._dirty():
                self._open_input(new[0])
                self._fo_event(f"new or changed input {rel}, opened")
            elif follow and self._pending is None:
                self._ask("open", new[0])
                self._fo_event(f"new or changed input {rel}")
            else:
                self._fo_event(f"new or changed input {rel}")
        if ch.new_results:
            sel = ch.new_results[0] if follow else None
            self._refresh_results_list(select=sel)
            labs = ", ".join(f"<code>{html.escape(self._rel(os.path.dirname(p)))}</code>" for p in ch.new_results)
            self._fo_event(f"new results in {labs}" + (", loaded" if follow else ""))
        if ch.sweep_results:
            self._refresh_results_list()
            self._refresh_sweep_list()
            self._fo_event(f"{len(ch.sweep_results)} sweep point(s) finished")
        self._refresh_status()

    def _open_file_changed(self, path: str) -> None:
        try:
            cfg = M.parse_input(W.read_input_text(path))
        except Exception as e:  # noqa: BLE001
            self._fo_event(f"<code>{html.escape(self._rel(path))}</code> changed but does not parse: "
                           f"{html.escape(str(e))}", bad=True)
            return
        if cfg == self.cfg:  # same content (e.g. our own save, or a script saving the same model again)
            self._mark_clean()
            return
        if self._dirty():
            self._ask("reload", path)
            return
        self._open_input(path)
        self._fo_event(f"<code>{html.escape(self._rel(path))}</code> changed on disk, reloaded")

    # ---- coordinate system (both solvers)
    def _coords_to_forms(self, cfg: dict[str, Any]) -> None:
        c = P.cylindrical_spec(cfg)
        self.co_sys.value = "cylindrical" if c else "cartesian"
        if c:
            self.co_axis.value = float(c.get("axis", 0.0))
            R = c.get("reference_radius")
            self.co_R.value = float(R) if isinstance(R, (int, float)) else None
            self.co_frame.value = str(c.get("tensor_frame", "lab")).lower()
        self._coords_visibility()

    def _coords_visibility(self) -> None:
        cyl = self.co_sys.value == "cylindrical"
        for w in (self.co_axis, self.co_R, self.co_frame):
            w.disabled = not cyl
        if hasattr(self, "tw_mode"):
            self.tw_mode.disabled = cyl
            self.sym_x.disabled = cyl or self.tw_mode.value != "none"
        if hasattr(self, "ac_q"):
            self._ac_visibility()
        if hasattr(self, "so_target"):
            self.so_target.name = ("n target at R (→ m = n k₀ R; blank = max index)" if cyl
                                   else "n target (blank = max index)")
        if not cyl:
            self.co_note.object = ("<div class='cx-note'><b>Cartesian</b>: a straight guide along z, fields ~ exp(i(βz − ωt)). "
                                   "<b>Cylindrical</b>: the cross-section is the meridional half-plane of a ring, disk or "
                                   "other body of revolution, in cylindrical coordinates (r, φ, z): x = r, y = z along the rotation axis.</div>")
            return
        self.co_note.object = (
            "<div class='cx-note'>Axisymmetric resonator in cylindrical coordinates <b>(r, φ, z)</b>: mesh "
            "<b>x = r</b> (distance from the rotation axis) and mesh <b>y = z</b> (along the rotation axis); fields "
            "~ exp(i(mφ − ωt)). Fields are saved and shown as cylindrical components (E<sub>r</sub>, E<sub>φ</sub>, "
            "E<sub>z</sub>, H<sub>r</sub>, H<sub>φ</sub>, H<sub>z</sub>; u<sub>r</sub>, u<sub>φ</sub>, u<sub>z</sub>) "
            "and tensors in (r, φ, z) order. <b>Optics</b>: at fixed wavelength the solver "
            "finds the azimuthal order <b>m</b> (complex with a PML); <b>n target</b> is an effective index at R and is "
            "converted to m = n k₀ R; n<sub>eff</sub> = m/(k₀R), group index, FSR and Q refer to R. <b>Mechanics</b>: "
            "give m, get the frequencies. <b>Infinite cylinder</b>: a strip with PEC (TM) or PMC (TE) top and bottom, "
            "symmetric (plane strain) or antisymmetric (anti-plane) mechanical sides. The domain must lie at x ≥ axis; "
            "where it touches the axis the elastic regularity conditions are applied for each m. Twist and an x mirror "
            "plane are not available. Crystal orientation (<b>Materials &amp; orientation</b>) uses the lab axes, which "
            "at φ = 0 are x = r, y = z (rotation axis, wafer normal), z = φ: a z-cut crystal has its c axis along the "
            "rotation axis. <b>Lab frame</b>: the crystal is fixed, so its tensors must be invariant under rotation "
            "about the rotation axis (isotropic, or uniaxial/hexagonal with the c axis along it); <b>local frame</b>: "
            "the crystal axes turn with φ, any tensor.</div>")

    def _on_coords(self, event=None) -> None:
        if self._syncing:
            return
        self._coords_visibility()
        cfg = copy.deepcopy(self.cfg)
        g = cfg.setdefault("geometry", {})
        if self.co_sys.value == "cylindrical":
            c: dict[str, Any] = {"system": "cylindrical"}
            if self.co_axis.value:
                c["axis"] = float(self.co_axis.value)
            if self.co_R.value:
                c["reference_radius"] = float(self.co_R.value)
            if self.co_frame.value == "local":
                c["tensor_frame"] = "local"
            g["coordinates"] = c
            g.pop("twist", None)
            sym = g.get("symmetry") or {}
            if sym.get("x"):
                sym = {k: v for k, v in sym.items() if k != "x"}
                if sym:
                    g["symmetry"] = sym
                else:
                    g.pop("symmetry", None)
            if M.physics_of(cfg) == "acoustic" and cfg.get("wavenumber") is not None:
                cfg.pop("wavenumber", None)
                cfg["azimuthal_order"] = 10
        else:
            g.pop("coordinates", None)
            if M.physics_of(cfg) == "acoustic" and cfg.get("azimuthal_order") is not None:
                cfg.pop("azimuthal_order", None)
                cfg["wavenumber"] = 11.0
        self._set_cfg(cfg, source="coords")
        if M.physics_of(self.cfg) == "acoustic":
            self._ac_cfg_to_forms(self.cfg)

    def _anisotropic_regions(self, cfg: dict[str, Any]) -> list[str]:
        """Regions whose material is anisotropic (optical or magnetic); empty without a library."""
        out = []
        if self.lib is None:
            return out
        for r in M.region_list(cfg):
            mat = r.get("material")
            if mat not in self.lib:
                continue
            m = self.lib[mat]
            if m.optical.kind != "isotropic" or not np.allclose(m.mu_r, m.mu_r[0, 0] * np.eye(3)):
                out.append(f"{r['name']} ({mat})")
        return out

    def _twist_problems(self, cfg: dict[str, Any]) -> list[str]:
        """Grey out the twist control for anisotropic models; describe the twist; list conflicts."""
        if P.cylindrical_spec(cfg) is not None:
            self.tw_mode.disabled = True
            self.tw_note.object = ("<div class='cx-note'>Twist is not available in cylindrical coordinates "
                                   "(an axisymmetric resonator).</div>")
            out = []
            if (cfg.get("geometry") or {}).get("twist"):
                out.append("twist: not available in cylindrical coordinates")
            if ((cfg.get("geometry") or {}).get("symmetry") or {}).get("x"):
                out.append("symmetry: in cylindrical coordinates x is the radius; only the y mirror plane is allowed")
            return out
        g = cfg.get("geometry", {}) or {}
        aniso = self._anisotropic_regions(cfg)
        tw = g.get("twist")
        try:
            alpha = twist_rate(tw)
        except ValueError as e:
            return [str(e)]
        self.tw_mode.disabled = bool(aniso) and alpha == 0.0
        if aniso and alpha == 0.0:
            self.tw_note.object = ("<div class='cx-note'>Twist is available for isotropic materials only. Anisotropic: "
                                   + html.escape(", ".join(aniso)) + ".</div>")
            return []
        if alpha == 0.0:
            self.tw_note.object = (
                "<div class='cx-note'>Helically twisted guide: the cross-section turns about the axis at a constant rate. "
                "Positive values turn it counter-clockwise as z grows (right-handed). The solver works in the twisted frame: "
                "β is the helical Bloch wavenumber; for modes with total angular momentum j the lab-frame value is "
                "β − jα (reported per mode). Isotropic materials only; no mirror symmetry.</div>")
            return []
        c = (tw or {}).get("center", [0.0, 0.0])
        self.tw_note.object = (
            f"<div class='cx-note'>α = {alpha * 1e3:.5g} rad/mm, period {abs(2 * np.pi / alpha) / 1e3:.5g} mm, "
            f"{'right' if alpha > 0 else 'left'}-handed, axis at ({float(c[0]):g}, {float(c[1]):g}) µm. "
            "Mirror symmetry is off: a twisted guide is chiral.</div>")
        out = []
        if aniso:
            out.append("twist: anisotropic materials are not supported with twist (" + ", ".join(aniso) + ")")
        if g.get("symmetry"):
            out.append("twist: remove the domain symmetry (a twisted guide has no mirror planes)")
        return out

    def _symmetry_problems(self, cfg: dict[str, Any]) -> list[str]:
        """Warnings for a requested symmetry reduction (geometry and tensors); also fills the note."""
        g = cfg.get("geometry", {}) or {}
        planes = {k: v for k, v in (g.get("symmetry") or {}).items() if v}
        if not planes:
            self.sym_note.object = ("<div class='cx-note'>Solve only half or a quarter of a mirror-symmetric guide: a PEC or "
                                    "PMC wall on the mirror plane selects the mode family and cuts the unknowns by 2 or 4. "
                                    "The plane passes through the centre of the domain.</div>")
            return []
        out: list[str] = []
        dom = g.get("domain", {}) or {}
        if dom.get("shape") not in ("rectangle", "circle"):
            out.append("symmetry: the domain must be a rectangle or a circle")
        c = [float(v) for v in dom.get("center", [0.0, 0.0])]
        regs = M.region_list(cfg)
        for r in regs[1:]:
            try:
                xy = P.shape_outline(r)
            except Exception:  # noqa: BLE001
                continue
            for ax, i in (("x", 0), ("y", 1)):
                if ax in planes:
                    mid, cen = 0.5 * (np.nanmin(xy[:, i]) + np.nanmax(xy[:, i])), np.nanmean(xy[:-1, i])
                    scale = max(np.nanmax(xy[:, i]) - np.nanmin(xy[:, i]), 1e-12)
                    if abs(mid - c[i]) > 1e-6 * scale or abs(cen - c[i]) > 1e-3 * scale:
                        out.append(f"symmetry {ax}: region {r['name']} does not look mirror-symmetric about "
                                   f"{ax} = {c[i]:g}")
        wls = M.wavelengths_of(cfg)
        if self.lib is not None and wls:
            for r in regs:
                try:
                    T = self.lib[r["material"]].eps_lab(wls[0], r.get("orientation"))
                    check_tensors(planes, {r["name"]: T})
                except ValueError as e:
                    out.append(str(e))
                except Exception:  # noqa: BLE001
                    pass
        frac = {1: "half", 2: "a quarter"}[len(planes)]
        self.sym_note.object = (
            f"<div class='cx-note'>Solving <b>{frac}</b> of the domain (the unshaded part of the plot). Only modes with the "
            "selected parity are found; run again with the other wall type for the other family. Effective area and γ are "
            "reported for the full guide, and fields are mirrored back for display.</div>")
        return out

    def _on_editor(self, event) -> None:
        if self._syncing:
            return
        try:
            cfg = M.parse_input(event.new)
        except Exception as e:  # noqa: BLE001
            self.messages.object = f"**YAML error**: {e}"
            self.messages.alert_type = "danger"
            self._refresh_file_state()
            return
        self._set_cfg(cfg, source="editor")

    def _on_file(self, event) -> None:
        if not event.new:
            return
        txt = event.new.decode("utf-8")
        if (self.file_in.filename or "").endswith(".json"):
            txt = M.dump_input(json.loads(txt))
        self._load_text(txt)

    def _load_text(self, txt: str) -> None:
        try:
            cfg = M.parse_input(txt)
        except Exception as e:  # noqa: BLE001
            self.messages.object = f"**YAML error**: {e}"
            self.messages.alert_type = "danger"
            return
        self._set_cfg(cfg, source="file")
        self.input_path = None
        self._mark_clean()

    def _fem_download(self):
        """The native FEM field file of the selected optical mode (``fem_*.npz``)."""
        p = getattr(self, "_fem_row", None)
        if not p:
            return None
        self.f_save.filename = os.path.basename(p)
        return p

    def _ac_fem_download(self):
        """The native FEM displacement file of the selected acoustic mode (``fem_*.npz``)."""
        p = getattr(self, "_ac_fem_row", None)
        if not p:
            return None
        self.ac_save.filename = os.path.basename(p)
        return p

    def _download_input(self):
        name = M._SAFE.sub("_", str(self.cfg.get("name") or "input")).strip("_") or "input"
        self.download.filename = f"{name}.yaml"
        return io.StringIO(M.dump_input(self.cfg))

    def _void_materials(self) -> set[str]:
        """Materials without elastic data (left out of a mechanical solve), when the mechanical solver is chosen."""
        if self.physics.value != "mechanical" or self.lib is None:
            return set()
        from ..elastic import is_solid

        return {r.get("material") for r in M.region_list(self.cfg)
                if r.get("material") in self.lib and not is_solid(self.lib[r.get("material")])}

    def _on_physics(self, event=None) -> None:
        """The switch was moved: convert the input to the chosen solver (geometry and materials are
        kept, the other solver's settings are put aside and come back when switching back)."""
        target = "acoustic" if self.physics.value == "mechanical" else "optical"
        cur = M.physics_of(self.cfg)
        if cur != target:
            self._saved_settings[cur] = M.physics_settings(self.cfg)
            self._set_cfg(M.convert_physics(self.cfg, target, self._saved_settings.get(target)), source="physics")
        self._apply_physics()

    def _apply_physics(self) -> None:
        """Optical or mechanical solver: the tabs that belong to it, void regions marked in the views."""
        self.void_mats = self._void_materials()
        mech = self.physics.value == "mechanical"
        for c in self.optical_only:
            c.visible = not mech
        self.mech_note.visible = mech
        self._refresh_geometry()
        if self.last_mesh is not None:
            self.mesh_pane.object = P.mesh_figure(self.last_mesh, void_materials=self.void_mats)
        if self.tabs is not None:
            shown = getattr(self, "_shown_tabs", [])
            cur = shown[self.tabs.active] if 0 <= self.tabs.active < len(shown) else None
            items = self._tab_items()
            self.tabs.objects = [obj for _, obj in items]
            self._shown_tabs = [n for n, _ in items]
            self.tabs.active = self._shown_tabs.index(cur) if cur in self._shown_tabs else 0
        self._refresh_status()

    def _tab_items(self) -> list[tuple[str, Any]]:
        """The tabs of the chosen solver.  Both solvers use the same names in the same order
        (structure, materials, mesh, boundaries, run, modes, dispersion), so switching keeps the place."""
        common = [("Structure", self.tab_structure), ("Materials & orientation", self.tab_orientation),
                  (LIBRARY_TAB, self.tab_library), ("Mesh", self.tab_mesh)]
        if self.physics.value == "mechanical":
            items = common + [("Boundaries", self.tab_ac_boundaries), ("Run & sweeps", self.tab_ac_run),
                              ("Modes", self.tab_ac_modes), ("Dispersion", self.tab_ac_dispersion)]
        else:
            items = common + [("Boundaries", self.tab_boundaries), ("Run & sweeps", self.tab_run),
                              ("Modes", self.tab_modes), ("Dispersion", self.tab_dispersion), ("Sweeps", self.tab_sweeps),
                              ("Chi2 (SHG, SPDC)", self.tab_chi2)]
        items.append(("Brillouin", self.tab_brillouin))  # optics + acoustics on one mesh: in both sets
        # Tabs take their titles from the objects' (constant) names when the list is replaced: wrap each once
        wraps = self.__dict__.setdefault("_tab_wraps", {})
        return [(n, wraps.setdefault(id(obj), pn.Column(obj, name=n, sizing_mode="stretch_width"))) for n, obj in items]

    def _tab_names(self) -> list[str]:
        return [n for n, _ in self._tab_items()]

    def _goto(self, name: str) -> None:
        if self.tabs is not None and name in self._tab_names():
            self.tabs.active = self._tab_names().index(name)

    def _refresh_geometry(self) -> None:
        try:
            self.geom_pane.object = P.geometry_figure(self.cfg, highlight=self.or_region.value, height=440,
                                                      void_materials=self.void_mats)
            if hasattr(self, "bnd_geom_pane"):
                self.bnd_geom_pane.object = self.geom_pane.object
        except Exception as e:  # noqa: BLE001
            self.messages.object += f"\n\nGeometry preview: {e}"

    def _refresh_region_table(self) -> None:
        rows = []
        for r in M.region_list(self.cfg):
            ori = r.get("orientation")
            rows.append({
                "name": r["name"], "shape": r.get("shape", ""), "material": r.get("material", ""),
                "orientation": ori if isinstance(ori, str) or ori is None else yaml.safe_dump(ori, default_flow_style=True).strip(),
                "mesh_size": r.get("mesh_size"), "edge_mesh_size": r.get("edge_mesh_size"),
            })
        df = pd.DataFrame(rows)
        mats = self.lib.names() if self.lib is not None else []
        self.region_table.editors = {
            "name": None, "shape": None, "orientation": None,
            "material": {"type": "list", "values": mats, "autocomplete": True, "listOnEmpty": True} if mats else None,
            "mesh_size": {"type": "number", "step": 0.005}, "edge_mesh_size": {"type": "number", "step": 0.005},
        }
        self._syncing = True
        try:
            self.region_table.value = df
        finally:
            self._syncing = False

    def _on_region_edit(self, event) -> None:
        name = self.region_table.value.iloc[event.row]["name"]
        val = event.value
        if event.column in ("mesh_size", "edge_mesh_size"):
            val = None if val in (None, "") or (isinstance(val, float) and np.isnan(val)) else float(val)
            if val is not None and val <= 0:
                val = None
        self._set_cfg(M.set_region(self.cfg, name, **{event.column: val}), source="table")

    def _on_region_select(self, event) -> None:
        if self._syncing or not event.new:
            return
        self.or_region.value = self.region_table.value.iloc[event.new[0]]["name"]

    # ================================================================== 2 materials & orientation
    def _build_orientation(self) -> None:
        self.or_region = pn.widgets.Select(name="Region", options=[], width=170)
        self.or_material = pn.widgets.Select(name="Material", options=[], width=170)
        self.or_mode = pn.widgets.RadioButtonGroup(options=["Cut + rotation", "Euler angles", "Any spec"],
                                                   value="Cut + rotation", button_type="primary", button_style="outline")
        self.or_preset = pn.widgets.Select(name="Crystal cut (base orientation)", options=["identity"], width=352)
        self.or_axis = pn.widgets.RadioButtonGroup(options=["x", "y", "z"], value="y", button_type="primary",
                                                   button_style="outline", width=150)
        self.or_angle = pn.widgets.EditableFloatSlider(name="Angle (deg, right-hand rule): type it or drag", start=-180,
                                                       end=180, step=0.1, value=0.0, width=352, format="0.0[000]")
        self.or_axis_lbl = note("Then rotate about the lab axis", margin=(6, 10, 0, 10))
        self.or_eseq = pn.widgets.Select(name="Sequence (upper case intrinsic, lower extrinsic)", options=EULER_SEQS,
                                         value="ZXZ", width=352)
        self.or_e = [pn.widgets.FloatInput(name=f"Angle {i + 1} (deg)", value=0.0, step=1.0, width=110) for i in range(3)]
        self.or_euler_row = pn.Row(*self.or_e)
        self.or_custom = pn.widgets.TextAreaInput(
            name="Orientation spec (YAML): named, euler, axis_angle, lab_axes, crystal_axes, matrix, numbat, sequence",
            height=120, placeholder="{crystal_axes: {Z: [1, 0, 0], X: [0, 0, 1]}}")
        self.or_wl = pn.widgets.FloatInput(name="Wavelength for ε (µm)", value=1.55, step=0.01, width=170)
        self.or_apply = pn.widgets.Button(name="Apply to region", button_type="primary", width=170)
        self.or_apply.on_click(self._apply_orientation)
        self.or_sweep = pn.widgets.Button(name="Sweep this angle…", button_type="primary", button_style="outline", width=170)
        self.or_sweep.on_click(self._sweep_this_angle)
        self.or_spec_md = pn.pane.Markdown("")
        self.or_mats_md = pn.pane.Markdown("")
        self.or_axes = pn.pane.Plotly(height=430)
        self.or_schematic = pn.pane.Plotly(height=530)
        self.or_index = pn.pane.Plotly(height=340)
        self.or_ref_md = note("")
        self.or_region.param.watch(self._on_or_region, "value")
        for w in (self.or_material, self.or_mode, self.or_preset, self.or_axis, self.or_angle, self.or_eseq, *self.or_e,
                  self.or_custom, self.or_wl):
            w.param.watch(lambda e: self._refresh_orientation(from_widgets=True), "value")
        conv = note(
            "<b>Frame</b>: x, y transverse (y = wafer normal), z = propagation. R is active: its columns are the crystal axes "
            "X, Y, Z in lab coordinates and ε<sub>lab</sub> = R ε<sub>crystal</sub> Rᵀ. Sequences compose about the fixed lab "
            "axes (R = Rₙ…R₁); the extra rotation is applied after the cut. The preview is live; <b>Apply</b> writes it to the "
            "input.")
        self.tab_orientation = pn.Row(
            pn.Column(
                card("Region", pn.Row(self.or_region, self.or_material), margin=(0, 12, 12, 0)),
                card("Crystal orientation", self.or_mode, self.or_preset, self.or_axis_lbl, self.or_axis, self.or_angle,
                     self.or_eseq, self.or_euler_row, self.or_custom, pn.Row(self.or_apply, self.or_sweep), conv),
                width=410, sizing_mode="fixed"),
            pn.Column(
                pn.Row(card("Crystal axes in the lab frame", self.or_axes),
                       card("Tensors", self.or_wl, self.or_spec_md, self.or_mats_md)),
                card("Structure and crystal axes (3D schematic)", self.or_schematic),
                card("Principal indices", self.or_index, self.or_ref_md)),
        )

    def _region(self, name: str) -> dict[str, Any] | None:
        return next((r for r in M.region_list(self.cfg) if r["name"] == name), None)

    def _or_visibility(self) -> None:
        m = self.or_mode.value
        for w in (self.or_preset, self.or_axis_lbl, self.or_axis, self.or_angle):
            w.visible = m == "Cut + rotation"
        self.or_eseq.visible = self.or_euler_row.visible = m == "Euler angles"
        self.or_custom.visible = m == "Any spec"
        self.or_sweep.disabled = m != "Cut + rotation"

    def _on_or_region(self, event) -> None:
        r = self._region(event.new) if event.new else None
        if r is None:
            return
        self._syncing = True
        try:
            if self.lib is not None:
                self.or_material.options = self.lib.names()
            if r.get("material") in (self.or_material.options or []):
                self.or_material.value = r.get("material")
            self._presets_for(self.or_material.value)
            ori = r.get("orientation")
            self.or_angle.value = 0.0
            self.or_custom.value = ""
            self.or_mode.value = "Cut + rotation"
            base, ang, axis = ori, None, None
            for ax in "xyz":
                b, a = S._rotation_step(ori, ax)
                if a is not None:
                    base, ang, axis = b, a, ax
                    break
            if base is None or (isinstance(base, str) and base in self.or_preset.options):
                self.or_preset.value = base or "identity"
                if ang is not None:
                    self.or_axis.value, self.or_angle.value = axis, float(ang)
            elif isinstance(ori, dict) and list(ori) == ["euler"] and len(ori["euler"].get("angles_deg", [])) == 3:
                self.or_mode.value = "Euler angles"
                seq = str(ori["euler"].get("seq", "ZXZ"))
                if seq not in self.or_eseq.options:
                    self.or_eseq.options = [*self.or_eseq.options, seq]
                self.or_eseq.value = seq
                for w, v in zip(self.or_e, ori["euler"]["angles_deg"]):
                    w.value = float(v)
            else:
                self.or_custom.value = yaml.safe_dump(ori, default_flow_style=True).strip()
                self.or_mode.value = "Any spec"
            wls = M.wavelengths_of(self.cfg)
            if wls:
                self.or_wl.value = wls[len(wls) // 2]
        finally:
            self._syncing = False
        self._refresh_orientation(from_widgets=True)
        self._refresh_geometry()

    def _presets_for(self, material: str | None) -> None:
        opts = ["identity"]
        if self.lib is not None and material in self.lib:
            opts += list(self.lib[material].orientations)
        self.or_preset.options = opts
        if self.or_preset.value not in opts:
            self.or_preset.value = "identity"

    def _spec_from_widgets(self) -> Any:
        m = self.or_mode.value
        if m == "Any spec":
            return yaml.safe_load(self.or_custom.value) if self.or_custom.value.strip() else None
        if m == "Euler angles":
            return {"euler": {"seq": self.or_eseq.value, "angles_deg": [float(w.value or 0.0) for w in self.or_e]}}
        base = None if self.or_preset.value == "identity" else self.or_preset.value
        ang = float(self.or_angle.value or 0.0)
        if abs(ang) < 1e-12:
            return base
        return {"sequence": [base or "identity", {"axis_angle": {"axis": self.or_axis.value, "angle_deg": ang}}]}

    def _refresh_orientation(self, from_widgets: bool = False) -> None:
        if self._syncing:
            return
        if not from_widgets and self.or_region.value:
            self._on_or_region(type("E", (), {"new": self.or_region.value})())  # cfg changed elsewhere: reload widgets
            return
        self._or_visibility()
        mat_name = self.or_material.value
        if self.lib is None or mat_name not in self.lib:
            self.or_spec_md.object = "Pick a material from the library."
            return
        if self.or_preset.value not in (["identity"] + list(self.lib[mat_name].orientations)) or \
                len(self.or_preset.options) != 1 + len(self.lib[mat_name].orientations):
            self._presets_for(mat_name)
        mat = self.lib[mat_name]
        try:
            spec = self._spec_from_widgets()
            R = mat.rotation(spec)
        except Exception as e:  # noqa: BLE001
            self.or_spec_md.object = f"**Orientation error**: {e}"
            return
        wl = float(self.or_wl.value or 1.55)
        cyl = P.cylindrical_spec(self.cfg) is not None
        try:
            ec = mat.eps_crystal(wl)
            el = mat.eps_lab(wl, spec)
            nc = np.sqrt(np.diag(ec))
            if cyl:
                from ..components import CYLINDRICAL, tensor_components

                eps_txt = (f"**ε crystal** at {wl:g} µm (n = {', '.join(f'{v.real:.5f}' for v in nc)}):\n"
                           f"{_fmt_matrix(ec)}\n**ε in cylindrical components** (rows/columns r, φ, z; z = rotation "
                           f"axis) at φ = 0:\n{_fmt_matrix(tensor_components(el, CYLINDRICAL))}")
            else:
                eps_txt = (f"**ε crystal** at {wl:g} µm (n = {', '.join(f'{v.real:.5f}' for v in nc)}):\n{_fmt_matrix(ec)}\n"
                           f"**ε lab** = R ε Rᵀ:\n{_fmt_matrix(el)}")
        except Exception as e:  # noqa: BLE001
            eps_txt = f"ε at {wl:g} µm: {e}"
        if self.physics.value == "mechanical":
            eps_txt = _stiffness_text(mat, spec, cylindrical=cyl)
        spec_txt = yaml.safe_dump({"orientation": spec}, default_flow_style=None, sort_keys=False).strip()
        self.or_spec_md.object = (f"**Spec**\n```yaml\n{spec_txt}\n```\n**R** (columns = crystal X, Y, Z in lab):\n"
                                  f"{_fmt_matrix(R)}")
        self.or_mats_md.object = eps_txt
        self.or_axes.object = P.axes_figure(R, f"{self.or_region.value}: {mat_name}", cylindrical=cyl)
        self.or_schematic.object = P.orientation_schematic(R, P.cylindrical_spec(self.cfg),
                                                           f"{self.or_region.value}: {mat_name}")
        lo, hi = wl * 0.6, wl * 1.6
        for dm in getattr(mat.optical, "models", {}).values():  # stay inside every model's validity range
            r = getattr(dm, "wavelength_range", None)
            if r:
                lo, hi = max(lo, r[0]), min(hi, r[1])
        rng = (lo, hi) if hi > lo else (wl * 0.9, wl * 1.1)
        try:
            self.or_index.object = P.index_figure(mat, rng, spec)
        except Exception:  # noqa: BLE001
            pass
        refs = "; ".join(mat.references) if mat.references else "-"
        self.or_ref_md.object = (f"<div class='cx-note'><i>{html.escape(str(mat.description))}</i> · class: "
                                 f"{mat.crystal_class or '-'} · source: {html.escape(str(mat.source or '-'))} · refs: "
                                 f"{html.escape(refs)}</div>")

    def _apply_orientation(self, event=None) -> None:
        name = self.or_region.value
        if not name:
            return
        try:
            spec = self._spec_from_widgets()
            if self.lib is not None and self.or_material.value in self.lib:
                self.lib[self.or_material.value].rotation(spec)
        except Exception as e:  # noqa: BLE001
            self.or_spec_md.object = f"**Not applied**: {e}"
            return
        self._set_cfg(M.set_region(self.cfg, name, material=self.or_material.value, orientation=spec), source="orientation")

    def _sweep_this_angle(self, event=None) -> None:
        """Set sweep level 1 to the rotation of this region about the chosen lab axis and open the run tab."""
        name = self.or_region.value
        if not name:
            return
        base = None if self.or_preset.value == "identity" else self.or_preset.value
        self._set_cfg(M.set_region(self.cfg, name, material=self.or_material.value, orientation=base), source="orientation")
        path = f"@rotate/{name}/{self.or_axis.value}"
        lv = self.ps_levels[0]
        if path in lv["par"].options.values():
            lv["par"].value = path
            lv["a"].value, lv["b"].value, lv["n"].value, lv["vals"].value = 0.0, 90.0, 10, ""
            lv["on"].value = True
        self._goto("Run & sweeps")

    # ================================================================== 3 mesh
    def _build_mesh(self) -> None:
        self.mesh_size = pn.widgets.FloatInput(name="Global max element size (µm)", value=0.25, step=0.01, start=1e-4, width=230)
        self.mesh_order = pn.widgets.Select(name="Geometric order (2 = curved cells)", options=[1, 2, 3], value=1, width=230)
        for w in (self.mesh_size, self.mesh_order):
            w.param.watch(self._on_mesh_settings, "value")
        self.mesh_btn = pn.widgets.Button(name="Generate mesh", button_type="primary", width=230)
        self.mesh_btn.on_click(self._start_mesh)
        self.mesh_status = pn.pane.Markdown("Mesh not generated yet.")
        self.mesh_tiles = pn.pane.HTML("")
        self.dof_html = pn.pane.HTML("")
        self.mesh_pane = pn.pane.Plotly(height=600)
        self.mesh_stats = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True, height=190,
                                               layout="fit_data_stretch", theme="simple")
        self.tab_mesh = pn.Row(
            pn.Column(
                card("Mesh settings", self.mesh_size, self.mesh_order, self.mesh_btn, self.mesh_status,
                     note("Per-region and per-edge sizes are in the <b>Structure</b> table. With symmetry planes only the "
                          "reduced domain is meshed.")),
                card("Finite-element unknowns", self.dof_html),
                width=330, sizing_mode="fixed"),
            pn.Column(self.mesh_tiles, card("Mesh", self.mesh_pane), card("Per region", self.mesh_stats)))

    def _on_mesh_settings(self, event) -> None:
        if self._syncing:
            return
        cfg = copy.deepcopy(self.cfg)
        m = cfg.setdefault("geometry", {}).setdefault("mesh", {}) or {}
        cfg["geometry"]["mesh"] = m
        m["size"] = float(self.mesh_size.value)
        if int(self.mesh_order.value) == 1:
            m.pop("order", None)
        else:
            m["order"] = int(self.mesh_order.value)
        self._set_cfg(cfg, source="mesh")

    def _start_mesh(self, event=None) -> None:
        if self.mesh_job and self.mesh_job.running:
            return
        self.mesh_job, self.mesh_path = M.start_mesh(self.workspace, self.cfg)
        self.mesh_status.object = "Meshing..."
        self.mesh_btn.disabled = True
        self._mesh_cb = pn.state.add_periodic_callback(self._poll_mesh, period=400)

    def _poll_mesh(self) -> None:
        j = self.mesh_job
        if j is None or j.running:
            return
        self._mesh_cb.stop()
        self.mesh_btn.disabled = False
        if not j.ok or not os.path.exists(self.mesh_path):
            self.mesh_status.object = "**Meshing failed**\n```\n" + "\n".join(j.log[-30:]) + "\n```"
            return
        self._show_mesh(M.load_mesh(self.mesh_path))
        self.mesh_status.object = j.log[-1] if j.log else "Done."

    def _show_mesh(self, m: dict[str, np.ndarray]) -> None:
        self.last_mesh = m
        self.mesh_pane.object = P.mesh_figure(m, void_materials=self.void_mats)
        p, t, tags = m["points"], m["triangles"], m["cell_tags"]
        u, v = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
        area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        e = np.stack([np.linalg.norm(p[t[:, a]] - p[t[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 1)
        quality = 4 * np.sqrt(3) * area / (e**2).sum(1)  # 1 for equilateral
        names = dict(zip(m["region_tags"].tolist(), m["region_names"].tolist()))
        mats = dict(zip(m["region_tags"].tolist(), m["region_materials"].tolist()))
        rows = []
        for tag in sorted(np.unique(tags).tolist()):
            s = tags == tag
            rows.append({"region": names[tag], "material": mats[tag], "cells": int(s.sum()), "area_um2": float(area[s].sum()),
                         "min_edge_um": float(e[s].min()), "max_edge_um": float(e[s].max()),
                         "min_quality": float(quality[s].min())})
        self.mesh_stats.value = pd.DataFrame(rows)
        nv = int(len(np.unique(t)))
        self.mesh_counts = (nv, int(len(t)))
        self.mesh_tiles.object = tiles_html([
            ("Triangles", f"{len(t):,}"), ("Vertices", f"{nv:,}"), ("Edges", f"{nv + len(t) - 1:,}"),
            ("Smallest edge (µm)", f"{e.min():.3g}"), ("Largest edge (µm)", f"{e.max():.3g}"),
            ("Worst quality", f"{quality.min():.3f}"), ("Mean quality", f"{quality.mean():.3f}")])
        self._refresh_dof_estimate()
        self._refresh_status()

    def _refresh_dof_estimate(self) -> None:
        el = (self.cfg.get("solver", {}) or {}).get("element", {}) or {}
        fam, deg = el.get("family", "N1curl"), int(el.get("degree", 2))
        lag = deg + 1 if fam == "N2curl" else deg
        head = f"<div class='cx-note'>Mixed space: <b>{fam}</b> degree {deg} for e<sub>t</sub> × Lagrange degree {lag} for e<sub>z</sub>."
        if not self.mesh_counts:
            self.dof_html.object = head + " Generate the mesh to count the unknowns.</div>"
            return
        d = M.dof_estimate(*self.mesh_counts, fam, deg)
        rows = [("Transverse e_t (edge elements)", f"{d['transverse']:,}"), ("Longitudinal e_z (nodal)", f"{d['longitudinal']:,}"),
                ("Total", f"{d['total']:,}")]
        alt = []
        for f2, k2 in (("N1curl", 1), ("N1curl", 2), ("N1curl", 3), ("N2curl", 1), ("N2curl", 2)):
            if (f2, k2) != (fam, deg):
                alt.append((f"  {f2} degree {k2}", f"{M.dof_estimate(*self.mesh_counts, f2, k2)['total']:,}"))
        self.dof_html.object = (head + " Counts for the last generated mesh, before wall conditions; the quadratic "
                                "eigenproblem in β is solved on this space.</div>" + kv_html(rows)
                                + "<div class='cx-note' style='margin-top:8px'>Same mesh, other elements:</div>" + kv_html(alt))

    # ================================================================== 4 run & sweeps
    def _build_run(self) -> None:
        self.sw_mode = pn.widgets.RadioButtonGroup(options=["single wavelength", "sweep"], value="single wavelength",
                                                   button_type="primary", button_style="outline")
        self.sw_wl = pn.widgets.FloatInput(name="Wavelength (µm)", value=1.55, step=0.01, start=1e-3, width=150)
        self.sw_start = pn.widgets.FloatInput(name="From (µm)", value=1.45, step=0.01, start=1e-3, width=120)
        self.sw_stop = pn.widgets.FloatInput(name="To (µm)", value=1.65, step=0.01, start=1e-3, width=120)
        self.sw_n = pn.widgets.IntInput(name="Points", value=11, start=2, end=2001, width=100)
        self.sw_spacing = pn.widgets.Select(name="Spacing", options=list(SPACINGS), width=200)
        self.sw_disp = pn.widgets.Checkbox(name="Track one mode and compute dispersion (β₂…β₄, D, γ)", value=False)
        self.sw_track = pn.widgets.IntInput(name="Mode to track", value=0, start=0, width=120)
        self.sw_cand = pn.widgets.IntInput(name="Candidates per point", value=4, start=1, width=150)
        self.sw_ring = pn.widgets.FloatInput(name="Ring radius (µm), 0 = none", value=0.0, start=0.0, step=1.0, width=180)
        self.sw_pump = pn.widgets.FloatInput(name="Pump wavelength (µm)", value=None, step=0.01, width=160)
        self.sw_mumax = pn.widgets.IntInput(name="µ max", value=100, start=1, width=90)
        self.so_modes = pn.widgets.IntInput(name="Modes per wavelength", value=4, start=1, end=200, width=150)
        self.so_family = pn.widgets.Select(name="Element", options=["N1curl", "N2curl"], width=110)
        self.so_degree = pn.widgets.IntSlider(name="Degree", start=1, end=4, value=2, width=130)
        self.so_target = pn.widgets.FloatInput(name="n target (blank = max index)", value=None, step=0.01, width=200)
        self.so_bc = pn.widgets.Select(name="Outer boundary", options=["pec", "pmc"], width=120)
        self.so_ng = pn.widgets.Checkbox(name="Group index per mode", value=True)
        self.so_fields = pn.widgets.Checkbox(name="Save fields: native FEM file + grid samples (every wavelength and sweep point)",
                                          value=True)
        self.so_nx = pn.widgets.IntInput(name="Field grid nx", value=161, start=2, width=110)
        self.so_ny = pn.widgets.IntInput(name="ny", value=101, start=2, width=110)
        self._form_widgets = [self.sw_mode, self.sw_wl, self.sw_start, self.sw_stop, self.sw_n, self.sw_spacing, self.sw_disp,
                              self.sw_track, self.sw_cand, self.sw_ring, self.sw_pump, self.sw_mumax, self.so_modes,
                              self.so_family, self.so_degree, self.so_target, self.so_bc, self.so_ng, self.so_fields,
                              self.so_nx, self.so_ny, self.sym_x, self.sym_y, self.tw_mode, self.tw_value,
                              self.tw_cx, self.tw_cy,
                              self.pml_on, self.pml_shape, self.pml_d, self.pml_order, self.pml_R]
        for w in self._form_widgets:
            w.param.watch(self._on_forms, "value")
        self.sweep_preview = pn.pane.HTML("")
        self.sw_disp_note = note("Dispersion runs need a sweep uniform in wavelength; derivatives and D<sub>int</sub> are "
                                 "computed by the solver. With fields enabled, the tracked mode is saved at every wavelength.")
        # cascaded parameter sweeps: up to N_LEVELS nested loops over any numeric input
        self.ps_levels: list[dict[str, Any]] = []
        level_rows = []
        for i in range(N_LEVELS):
            lv = {
                "on": pn.widgets.Checkbox(name=("Sweep a parameter" if i == 0 else f"Nested level {i + 1}"), value=False,
                                          width=140, align="end"),
                "par": pn.widgets.Select(name="Parameter" + (" (outer loop)" if i == 0 else " (inner loop)"), options={},
                                         width=250),
                "a": pn.widgets.FloatInput(name="From", value=0.0, width=80),
                "b": pn.widgets.FloatInput(name="To", value=90.0, width=80),
                "n": pn.widgets.IntInput(name="Points", value=7, start=1, end=10000, width=70),
                "vals": pn.widgets.TextInput(name="or explicit values", placeholder="0, 15, 30", width=115),
            }
            for w in lv.values():
                w.param.watch(self._on_levels, "value")
            lv["par"].param.watch(lambda e, lv=lv: self._level_defaults(lv), "value")
            self.ps_levels.append(lv)
            level_rows.append(pn.Row(lv["on"], lv["par"], lv["a"], lv["b"], lv["n"], lv["vals"]))
        self.ps_summary = pn.pane.HTML("")
        self.run_btn = pn.widgets.Button(name="Run", button_type="success", width=140, height=40)
        self.run_btn.on_click(self._start_run)
        self.cancel_btn = pn.widgets.Button(name="Cancel", button_type="danger", button_style="outline", width=110,
                                            height=40, disabled=True)
        self.cancel_btn.on_click(lambda e: self.job and self.job.cancel())
        self.run_progress = pn.indicators.Progress(value=0, max=100, active=False, bar_color="primary", height=10,
                                                   visible=False)
        self.run_status = pn.pane.Markdown("Idle.")
        self.run_log = pn.pane.Markdown("", styles={"font-size": "0.82em", "overflow-y": "auto"}, height=330)
        left = pn.Column(
            card("Wavelength", self.sw_mode, self.sw_wl, pn.Row(self.sw_start, self.sw_stop, self.sw_n, self.sw_spacing),
                 self.sweep_preview, self.sw_disp, pn.Row(self.sw_track, self.sw_cand),
                 pn.Row(self.sw_ring, self.sw_pump, self.sw_mumax), self.sw_disp_note),
            card("Parameter sweeps (cascaded)", *level_rows, self.ps_summary,
                 note("Any number in the input can be swept: crystal rotation angles, widths, heights, positions, mesh "
                      "sizes, wavelength. Levels are nested loops (level 1 outermost), and every point runs with the "
                      "wavelength settings above, so a point can itself be a wavelength sweep or a dispersion run. Results "
                      "are explored in the <b>Sweeps</b> tab; a stopped sweep resumes with "
                      "<code>capivarax batch &lt;dir&gt;</code>.")),
        )
        right = pn.Column(
            card("Solver", pn.Row(self.so_modes, self.so_target), pn.Row(self.so_family, self.so_degree),
                 note("Outer boundary, symmetry walls and PML are set in <b>Boundaries</b>; unknown counts are in "
                      "<b>Mesh</b>.")),
            card("Output", self.so_ng, self.so_fields, pn.Row(self.so_nx, self.so_ny)),
            card("Run", pn.Row(self.run_btn, self.cancel_btn), self.run_progress, self.run_status, self.run_log),
            width=470, sizing_mode="fixed")
        self.tab_run = pn.Row(left, right)
        # ---- 4 boundaries (optical): outer wall, mirror planes, absorbing layer
        self.bnd_geom_pane = pn.pane.Plotly(height=440)
        self.tab_boundaries = pn.Row(
            pn.Column(
                card("Outer boundary", self.so_bc,
                     note("Condition on the edges of the domain: <b>pec</b> (n × E = 0, perfect electric conductor) or "
                          "<b>pmc</b> (n × H = 0). Put the edges far enough from the guided field, or add a PML.")),
                self.sym_card, self.pml_card, width=730, sizing_mode="fixed"),
            card("Cross-section (solved part unshaded, PML shown)", self.bnd_geom_pane))

    def _sweep_text(self, cfg: dict[str, Any]) -> str:
        wls = M.wavelengths_of(cfg)
        if not wls:
            return "No wavelength set."
        if len(wls) == 1:
            return f"1 wavelength: {wls[0]:g} µm ({M.C_UM_THZ / wls[0]:.4f} THz)"
        f = M.C_UM_THZ / np.asarray(wls)
        return (f"{len(wls)} wavelengths, {min(wls):.6g} to {max(wls):.6g} µm "
                f"({f.min():.4f} to {f.max():.4f} THz)")

    def _cfg_to_forms(self, cfg: dict[str, Any]) -> None:
        wl = cfg.get("wavelength", cfg.get("wavelengths"))
        wls = M.wavelengths_of(cfg)
        if wls and len(wls) == 1 and not isinstance(wl, dict):
            self.sw_mode.value = "single wavelength"
            self.sw_wl.value = wls[0]
        elif wls:
            self.sw_mode.value = "sweep"
            self.sw_start.value, self.sw_stop.value, self.sw_n.value = wls[0], wls[-1], max(len(wls), 2)
            if isinstance(wl, list) and len(wls) > 2:
                f = M.C_UM_THZ / np.asarray(wls)
                self.sw_spacing.value = ("uniform in frequency" if np.allclose(np.diff(f), np.diff(f)[0], rtol=1e-6)
                                         and not np.allclose(np.diff(wls), np.diff(wls)[0], rtol=1e-6) else "uniform in wavelength")
            else:
                self.sw_spacing.value = "uniform in wavelength"
        d = cfg.get("dispersion")
        self.sw_disp.value = isinstance(d, dict)
        if isinstance(d, dict):
            self.sw_track.value = int(d.get("track_mode", 0))
            self.sw_cand.value = int(d.get("num_candidates", 4))
            r = d.get("resonator") or {}
            self.sw_ring.value = float(r.get("radius_um", 0.0) or 0.0)
            self.sw_pump.value = r.get("pump_wavelength_um")
            self.sw_mumax.value = int(r.get("mu_max", 100))
        s = cfg.get("solver", {}) or {}
        self.so_modes.value = int(s.get("num_modes", 4))
        el = s.get("element", {}) or {}
        self.so_family.value = el.get("family") if el.get("family") in self.so_family.options else "N1curl"
        self.so_degree.value = int(el.get("degree", 2))
        self.so_target.value = s.get("n_target")
        b = s.get("boundary", "pec")
        b = b if isinstance(b, str) else b.get("default", "pec")
        self.so_bc.value = b if b in self.so_bc.options else "pec"  # free/fixed belong to physics: acoustic
        o = cfg.get("output", {}) or {}
        self.so_ng.value = bool(o.get("group_index", True))
        g = (o.get("fields") or {}).get("grid") if o.get("fields") else None
        self.so_fields.value = bool(g)
        if g:
            self.so_nx.value, self.so_ny.value = int(g[0]), int(g[1])
        sym = (cfg.get("geometry", {}) or {}).get("symmetry") or {}
        sx, sy = str(sym.get("x") or "").lower(), str(sym.get("y") or "").lower()
        self.sym_x.value = sx if sx in ("pec", "pmc") else ""
        self.sym_y.value = sy if sy in ("pec", "pmc") else ""
        tw = (cfg.get("geometry", {}) or {}).get("twist") or {}
        mode, val = "none", None
        for key, label in TWIST_KEYS.items():
            if tw.get(key) not in (None, 0, 0.0):
                mode, val = label, float(tw[key])
                break
        self.tw_mode.value = mode
        self.tw_value.value = val
        c = tw.get("center", [0.0, 0.0])
        self.tw_cx.value, self.tw_cy.value = float(c[0]), float(c[1])
        pml = (cfg.get("geometry", {}) or {}).get("pml") or {}
        self.pml_on.value = bool(pml)
        if pml:
            self.pml_shape.value = str(pml.get("shape", "rectangular")).lower()
            self.pml_d.value = float(pml.get("thickness", 1.0))
            self.pml_order.value = int(pml.get("order", 2))
            r = f"{float(pml.get('reflection', 1e-8)):.0e}".replace("e-0", "e-")
            if r not in self.pml_R.options:
                self.pml_R.options = [*PML_REFLECTIONS, r]
            self.pml_R.value = r
        self._update_form_visibility()

    def _update_form_visibility(self) -> None:
        sweep = self.sw_mode.value == "sweep"
        self.sw_wl.visible = not sweep
        for w in (self.sw_start, self.sw_stop, self.sw_n, self.sw_spacing, self.sw_disp, self.sw_disp_note):
            w.visible = sweep
        disp = sweep and self.sw_disp.value
        for w in (self.sw_track, self.sw_cand, self.sw_ring, self.sw_pump, self.sw_mumax):
            w.visible = disp
        if disp:
            self.sw_spacing.value = "uniform in wavelength"
        self.sw_spacing.disabled = disp
        self.so_nx.disabled = self.so_ny.disabled = not self.so_fields.value
        twisted = self.tw_mode.value != "none"
        self.tw_value.disabled = self.tw_cx.disabled = self.tw_cy.disabled = not twisted
        self.sym_x.disabled = self.sym_y.disabled = twisted
        self.pml_d.disabled = self.pml_order.disabled = self.pml_R.disabled = not self.pml_on.value
        self.pml_shape.disabled = not self.pml_on.value

    def _on_forms(self, event) -> None:
        if self._syncing or M.physics_of(self.cfg) != "optical":  # optical forms never write an acoustic input
            return
        self._update_form_visibility()
        cfg = copy.deepcopy(self.cfg)
        cfg.pop("wavelengths", None)
        if self.sw_mode.value == "single wavelength":
            cfg["wavelength"] = float(self.sw_wl.value)
            cfg.pop("dispersion", None)
        else:
            a, b, n = float(self.sw_start.value), float(self.sw_stop.value), int(self.sw_n.value)
            spacing = SPACINGS[self.sw_spacing.value]
            if spacing == "wavelength" and n > 1:
                step = (b - a) / (n - 1)
                cfg["wavelength"] = {"start": a, "stop": float(f"{a + (n - 1) * step:.12g}"), "step": float(f"{step:.12g}")}
            else:
                cfg["wavelength"] = M.sweep_wavelengths(a, b, n, spacing)
            if self.sw_disp.value:
                d = {"track_mode": int(self.sw_track.value), "num_candidates": int(self.sw_cand.value)}
                old = (self.cfg.get("dispersion") or {}) if isinstance(self.cfg.get("dispersion"), dict) else {}
                if "overlap_warning" in old:
                    d["overlap_warning"] = old["overlap_warning"]
                if self.sw_ring.value and self.sw_ring.value > 0:
                    r = {"radius_um": float(self.sw_ring.value), "mu_max": int(self.sw_mumax.value)}
                    if self.sw_pump.value:
                        r["pump_wavelength_um"] = float(self.sw_pump.value)
                    d["resonator"] = r
                cfg["dispersion"] = d
            else:
                cfg.pop("dispersion", None)
        s = cfg.setdefault("solver", {}) or {}
        cfg["solver"] = s
        s["num_modes"] = int(self.so_modes.value)
        s["element"] = {"family": self.so_family.value, "degree": int(self.so_degree.value)}
        if self.so_target.value:
            s["n_target"] = float(self.so_target.value)
        else:
            s.pop("n_target", None)
        if isinstance(s.get("boundary"), dict):
            s["boundary"]["default"] = self.so_bc.value
        else:
            s["boundary"] = self.so_bc.value
        o = cfg.setdefault("output", {}) or {}
        cfg["output"] = o
        o["group_index"] = bool(self.so_ng.value)
        if self.so_fields.value:
            o["fields"] = {"grid": [int(self.so_nx.value), int(self.so_ny.value)]}
        else:
            o.pop("fields", None)
        g = cfg.setdefault("geometry", {})
        twisted = self.tw_mode.value != "none"
        sym = {k: v for k, v in (("x", self.sym_x.value), ("y", self.sym_y.value)) if v}
        if sym and not twisted:
            g["symmetry"] = sym
        else:
            g.pop("symmetry", None)
        if twisted:
            key = {v: k for k, v in TWIST_KEYS.items()}[self.tw_mode.value]
            val = self.tw_value.value
            if not val:  # propose a value when the twist is first switched on
                val = {"period_mm": 1.0, "rate_per_mm": 6.283, "period": 1000.0, "rate": 0.006283}[key]
            tw = {key: float(val)}
            if self.tw_cx.value or self.tw_cy.value:
                tw["center"] = [float(self.tw_cx.value or 0.0), float(self.tw_cy.value or 0.0)]
            g["twist"] = tw
        else:
            g.pop("twist", None)
        if self.pml_on.value:
            pml = dict(g.get("pml") or {})  # keeps sides / n_transverse / n_background set in the YAML
            if pml.get("shape", "rectangular") != self.pml_shape.value:
                for k in ("sides", "center", "inner_radius"):  # shape-specific keys
                    pml.pop(k, None)
            pml.update(shape=self.pml_shape.value, thickness=float(self.pml_d.value or 1.0),
                       order=int(self.pml_order.value), reflection=float(self.pml_R.value))
            g["pml"] = pml
        else:
            g.pop("pml", None)
        self._set_cfg(cfg, source="forms")

    # ---- cascaded sweeps
    def _level_defaults(self, lv: dict[str, Any]) -> None:
        """When a parameter is picked, propose a range around its present value."""
        if self._syncing or not lv["par"].value:
            return
        p = lv["par"].value
        v = S.get_param(self.cfg, p)
        if p.startswith("@rotate/"):
            lv["a"].value, lv["b"].value = 0.0, 90.0
        elif v is not None and v != 0:
            lv["a"].value, lv["b"].value = float(f"{0.8 * v:.6g}"), float(f"{1.2 * v:.6g}")

    def _levels(self, quiet: bool = False) -> list[dict[str, Any]]:
        out = []
        for lv in getattr(self, "ps_levels", []):
            if not lv["on"].value or not lv["par"].value:
                continue
            try:
                vals = _parse_values(lv["vals"].value)
            except ValueError:
                if quiet:
                    continue
                raise ValueError(f"explicit values of {S.param_label(lv['par'].value)}: use numbers separated by commas")
            if vals is not None:
                out.append({"path": lv["par"].value, "values": vals})
            else:
                out.append({"path": lv["par"].value, "start": float(lv["a"].value), "stop": float(lv["b"].value),
                            "num": int(lv["n"].value)})
        return out

    def _on_levels(self, event=None) -> None:
        if self._syncing:
            return
        self._refresh_sweep_summary()
        self._refresh_status()

    def _refresh_sweep_summary(self) -> None:
        for lv in self.ps_levels:
            for k in ("par", "a", "b", "n", "vals"):
                lv[k].disabled = not lv["on"].value
        try:
            levels = self._levels()
        except ValueError as e:
            self.ps_summary.object = f"<div class='cx-note cx-bad'>{html.escape(str(e))}</div>"
            return
        if not levels:
            self.ps_summary.object = "<div class='cx-note'>No parameter sweep: <b>Run</b> does a single run.</div>"
            self.run_btn.name = "Run"
            return
        counts = [len(S.level_values(lv)) for lv in levels]
        total = int(np.prod(counts))
        nwl = len(M.wavelengths_of(self.cfg))
        parts = []
        for lv, c in zip(levels, counts):
            v = S.level_values(lv)
            now = S.get_param(self.cfg, lv["path"])
            parts.append(f"<b>{html.escape(S.param_label(lv['path']))}</b>: {c} values, {min(v):g} to {max(v):g}"
                         + (f" (now {now:g})" if now is not None else ""))
        dup = len({lv["path"] for lv in levels}) < len(levels)
        txt = ("<div class='cx-note'>" + "<br>".join(parts) + f"<br><b>{' × '.join(map(str, counts))} = {total} points</b>, "
               f"each with {nwl} wavelength{'s' if nwl != 1 else ''}"
               + (" (tracked dispersion)" if "dispersion" in self.cfg else "") + f": {total * nwl} eigen-solves.")
        if dup:
            txt += " <span class='cx-bad'>The same parameter is used in two levels.</span>"
        if total > 500:
            txt += " <span class='cx-bad'>That is a large sweep.</span>"
        self.ps_summary.object = txt + "</div>"
        self.run_btn.name = f"Run sweep ({total})"

    def _start_run(self, event=None) -> None:
        if self.job and self.job.running:
            return
        if M.physics_of(self.cfg) != "optical":
            self.run_status.object = ("The input is for the **mechanical** solver (`physics: acoustic`). Choose "
                                      "**Optical** in the sidebar: the input is converted and keeps its geometry.")
            return
        if M.is_brillouin(self.cfg):
            self.run_status.object = "The input is a Brillouin gain run (`physics: brillouin`): start it in the **Brillouin** tab."
            return
        if is_chi2(self.cfg):
            self.run_status.object = "The input is a chi2 run (`physics: chi2`): start it in the **Chi2** tab."
            return
        problems = M.validate_input(self.cfg)
        if problems and not ("dispersion" in self.cfg and all("dispersion" in p or "wavelength" in p for p in problems)):
            self.run_status.object = "**Fix the input first:**\n" + "\n".join(f"* {p}" for p in problems)
            return
        try:
            levels = self._levels()
            if levels:
                self.job_dir = S.write_sweep(self.workspace, self.cfg, levels)
                self.job = M.Job(["batch", self.job_dir], self.job_dir, "batch").start()
            else:
                self.job, self.job_dir = M.start_run(self.workspace, self.cfg)
        except Exception as e:  # noqa: BLE001
            self.run_status.object = f"**Could not start:** {e}"
            return
        self.run_btn.disabled, self.cancel_btn.disabled = True, False
        self.run_progress.visible, self.run_progress.active = True, True
        self.run_progress.value = -1 if self.job.kind == "run" else 0
        self.run_status.object = f"Running in `{os.path.relpath(self.job_dir, self.workspace)}`"
        self._refresh_status()
        self._run_cb = pn.state.add_periodic_callback(self._poll_run, period=500)

    def _poll_run(self) -> None:
        j = self.job
        if j is None:
            return
        self.run_log.object = "```\n" + "\n".join(j.log[-200:]) + "\n```"
        rel = os.path.relpath(self.job_dir, self.workspace)
        if j.running:
            prog = ""
            if j.kind == "batch":
                for line in reversed(j.log):
                    mt = re.match(r"\[(\d+)/(\d+)\]", line)
                    if mt:
                        i, n = int(mt.group(1)), int(mt.group(2))
                        self.run_progress.value = int(100 * (i - 1) / n)
                        prog = f", point {i} of {n}"
                        break
            self.run_status.object = f"Running in `{rel}` ({time.time() - j.started:.0f} s{prog})"
            return
        self._run_cb.stop()
        self.run_btn.disabled, self.cancel_btn.disabled = False, True
        self.run_progress.active = False
        self.run_progress.value = 100 if j.ok else 0
        self.run_progress.visible = False
        if j.kind == "batch":
            if os.path.exists(os.path.join(self.job_dir, "sweep.json")):
                self._refresh_results_list()
                self._refresh_sweep_list(select=self.job_dir)
                st = self.sweep.status() if self.sweep else {}
                self.run_status.object = (
                    f"Sweep {'finished' if j.ok else 'stopped'} after {time.time() - j.started:.0f} s: "
                    f"{st.get('done', 0)} of {st.get('points', 0)} points done"
                    + (f", {st['failed']} failed" if st.get("failed") else "") + ". Open the **Sweeps** tab.")
        else:
            res = os.path.join(self.job_dir, "out", "results.json")
            if j.ok and os.path.exists(res):
                self.run_status.object = (f"Finished in {time.time() - j.started:.0f} s. Results are loaded in **Modes** "
                                          "and **Dispersion**.")
                self._refresh_results_list(select=res)
            else:
                self.run_status.object = f"**Run failed or was cancelled** (exit code {j.returncode}). Log below."
        self._refresh_status()

    # ================================================================== 5 modes
    def _build_modes(self) -> None:
        self.res_select = pn.widgets.Select(name="Results in the workspace (newest first)", options={}, width=560)
        self.res_select.param.watch(lambda e: e.new and self._load_results(e.new), "value")
        refresh = pn.widgets.Button(name="Refresh", width=90, align="end")
        refresh.on_click(lambda e: self._refresh_results_list())
        self.res_path = pn.widgets.TextInput(name="or a path to results.json / its directory", width=380)
        load = pn.widgets.Button(name="Load", width=80, button_type="primary", align="end")
        load.on_click(lambda e: self._load_results(self.res_path.value.strip(), switch=True))
        self.res_upload = pn.widgets.FileInput(accept=".json", multiple=False, width=230, align="end")
        self.res_upload.param.watch(self._on_res_upload, "value")
        self.res_summary = pn.pane.Markdown("No results loaded.")
        self.res_tiles = pn.pane.HTML("")
        self.res_info = pn.pane.HTML("")
        self.mode_tiles = pn.pane.HTML("")
        self.mode_table = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True, selectable=1, height=290,
                                               layout="fit_data_stretch", pagination=None, theme="simple")
        self.mode_table.param.watch(lambda e: self._on_mode_select(), "selection")
        # ---- field viewer controls
        self.f_preset = pn.widgets.Select(name="Quantity", options=list(FIELD_PRESETS), value="|E|²", width=300)
        self.f_expr = pn.widgets.TextInput(name="Expression (edit freely)", value="E2", width=300)
        self.f_part = pn.widgets.Select(name="Part of a complex result", options=PART_OPTIONS, value="aligned", width=300)
        self.f_modeb = pn.widgets.Select(name="Second mode B (fields with suffix _b)", options={"none": -1}, value=-1,
                                         width=300)
        self.f_cmap = pn.widgets.Select(name="Colour map", options=["auto", *P.COLORMAPS], value="auto", width=140)
        self.f_scale = pn.widgets.RadioButtonGroup(options=["linear", "dB"], value="linear", button_type="primary",
                                                   button_style="outline", width=140, align="end")
        self.f_min = pn.widgets.FloatInput(name="Scale min", value=None, width=95, placeholder="auto")
        self.f_max = pn.widgets.FloatInput(name="Scale max", value=None, width=95, placeholder="auto")
        self.f_floor = pn.widgets.FloatInput(name="dB floor", value=-40.0, step=5, end=-1, width=95)
        self.f_sym = pn.widgets.Checkbox(name="symmetric about 0", value=False, width=140)
        self.f_norm = pn.widgets.Checkbox(name="normalise to peak", value=False, width=140)
        self.f_smooth = pn.widgets.Checkbox(name="interpolate", value=False, width=140)
        self.f_on = pn.widgets.RadioButtonGroup(options=["FEM mesh", "sampled grid"], value="FEM mesh",
                                                button_type="primary", button_style="outline", width=300)
        self.f_flat = pn.widgets.Checkbox(name="flat triangles", value=False, width=140)
        self.f_outline = pn.widgets.Checkbox(name="region outlines", value=True, width=140)
        self.f_arrows = pn.widgets.Checkbox(name="Eₜ arrows", value=False, width=140)
        self.f_stride = pn.widgets.IntInput(name="Arrow spacing", value=8, start=1, width=95)
        self.f_unfold = pn.widgets.Checkbox(name="mirror to full section", value=True, width=160)
        self.f_win = [pn.widgets.FloatInput(name=n, value=None, width=68, placeholder="auto")
                      for n in ("x min", "x max", "y min", "y max")]
        self.f_cuts = pn.widgets.Checkbox(name="line cuts", value=True, width=140)
        self.f_cx = pn.widgets.FloatInput(name="Cut at x (µm)", value=None, width=140, placeholder="peak")
        self.f_cy = pn.widgets.FloatInput(name="Cut at y (µm)", value=None, width=140, placeholder="peak")
        self.f_comp = pn.widgets.Checkbox(name="all six components", value=True, width=160)
        self.f_preset.param.watch(self._on_preset, "value")
        self.f_expr.param.watch(self._on_expr, "value")
        for w in (self.f_part, self.f_modeb, self.f_cmap, self.f_scale, self.f_min, self.f_max, self.f_floor, self.f_sym,
                  self.f_norm, self.f_smooth, self.f_on, self.f_flat, self.f_outline, self.f_arrows, self.f_stride, self.f_unfold, *self.f_win,
                  self.f_cuts, self.f_cx, self.f_cy, self.f_comp):
            w.param.watch(lambda e: self._show_field(), "value")
        for w in (self.f_expr, self.f_part, self.f_cmap, self.f_scale, self.f_min, self.f_max, self.f_floor, self.f_sym,
                  self.f_norm, self.f_flat, self.f_outline, self.f_unfold, *self.f_win):
            w.param.watch(lambda e: self._refresh_insets(), "value")  # dispersion insets borrow these settings
        self.f_save = pn.widgets.FileDownload(callback=self._fem_download, filename="fem_field.npz", embed=False,
                                              label="Save field (FEM triangles, .npz)", button_type="primary",
                                              width=260, disabled=True)
        self.f_save_note = note("Nodes, triangles and nodal values of E and Z₀H at the element order, so the "
                                "field keeps its FEM interpolation. Read with <code>capivarax.femfield.load</code> "
                                "(NumPy only); format in <code>docs/fem_fields.md</code>.")
        self.field_pane = pn.pane.Plotly(height=560)
        self.cuts_pane = pn.pane.Plotly(height=280)
        self.comp_pane = pn.pane.Plotly(height=330)
        self.field_msg = pn.pane.Alert("", alert_type="light", visible=False, margin=(0, 0, 6, 0))
        self.field_stats = pn.pane.HTML("")
        self.region_eps = pn.pane.Markdown("", styles={"font-size": "0.85em"})
        self.f_help = note(FIELD_HELP)
        controls = pn.Column(
            card("What to plot", self.f_preset, self.f_expr, self.f_part, self.f_modeb, self.f_help),
            card("Colour scale", pn.Row(self.f_cmap, self.f_scale), pn.Row(self.f_min, self.f_max, self.f_floor),
                 pn.Row(self.f_sym, self.f_norm)),
            card("View", self.f_on, pn.Row(*self.f_win), pn.Row(self.f_outline, self.f_smooth, self.f_flat), pn.Row(self.f_arrows, self.f_stride),
                 pn.Row(self.f_unfold, self.f_comp), self.f_cuts, pn.Row(self.f_cx, self.f_cy)),
            width=350, sizing_mode="fixed")
        self.tab_modes = pn.Column(
            card("Results", pn.Row(self.res_select, refresh), pn.Row(self.res_path, load, self.res_upload), self.res_summary),
            self.res_tiles,
            pn.Row(card("Modes (click a row)", self.mode_table),
                   card("Discretisation and solver", self.res_info, width=400, sizing_mode="fixed")),
            self.mode_tiles,
            pn.Row(controls,
                   pn.Column(card("Field", self.field_msg, self.field_pane, self.field_stats,
                                  pn.Row(self.f_save, self.f_save_note)),
                             card("Line cuts", self.cuts_pane), card("Components", self.comp_pane),
                             card("Region tensors of this solve", self.region_eps))))

    def _refresh_results_list(self, select: str | None = None) -> None:
        paths = M.find_results(self.workspace)
        labels: dict[str, str] = {}
        for sd in S.find_sweeps(self.workspace):
            try:
                sw = S.SweepResults(sd)
            except Exception:  # noqa: BLE001
                continue
            for pt in sw.meta["points"]:
                labels[sw.point_results(pt["index"])] = (
                    f"{os.path.basename(sd)} · point {pt['index']}: "
                    + ", ".join(f"{lab} = {v:g}" for lab, v in zip(sw.labels, pt["values"])))
        opts, ac_opts, br_opts, ch_opts = {}, {}, {}, {}
        for p in paths:
            d = os.path.dirname(p)
            lab = labels.get(p) or os.path.relpath(os.path.dirname(d) if os.path.basename(d) == "out" else d, self.workspace)
            if lab == ".":  # an input run in the folder itself (a script's `capivarax run x.yaml`)
                lab = os.path.relpath(d, self.workspace)
            (ac_opts if M.AcousticResults.is_acoustic(p) else br_opts if M.BrillouinResults.is_brillouin(p)
             else ch_opts if Chi2Results.is_chi2(p) else opts)[lab] = p
        if hasattr(self, "br_res_select"):
            self._refresh_br_results_list(br_opts, select if select and select in br_opts.values() else None)
            if select in br_opts.values():
                select = None
        if hasattr(self, "ch_res_select"):
            self._refresh_ch_results_list(ch_opts, select if select and select in ch_opts.values() else None)
            if select in ch_opts.values():
                select = None
        if hasattr(self, "ac_res_select"):
            self._refresh_ac_results_list(ac_opts, select if select and select in ac_opts.values() else None)
            if select in ac_opts.values():
                select = None
        self.res_select.options = opts
        if not select and opts and self.res_select.value not in opts.values():
            # pick the newest here, so the browser does not pick it while the page is still being built
            select = next(iter(opts.values()))
        if select:
            self.res_select.value = select
            if self.results is None or self.results.path != os.path.abspath(select):
                self._load_results(select)

    def _refresh_ac_results_list(self, opts: dict[str, str], select: str | None = None) -> None:
        self._syncing = True  # options are set first; loading happens below, once
        try:
            self.ac_res_select.options = opts
        finally:
            self._syncing = False
        if not select and opts and self.ac_res_select.value not in opts.values():
            select = next(iter(opts.values()))
        if select:
            self._syncing = True
            try:
                self.ac_res_select.value = select
            finally:
                self._syncing = False
            if self.ac_results is None or self.ac_results.path != os.path.abspath(select):
                self._load_acoustic(select)

    def _on_res_upload(self, event) -> None:
        if not event.new:
            return
        d = os.path.join(self.workspace, "runs", "_uploaded")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "results.json")
        with open(p, "wb") as fh:
            fh.write(event.new)
        self._load_results(p, switch=True)

    def _load_results(self, path: str, switch: bool = False) -> None:
        """Show results; acoustic ones go to the mechanical tabs.  ``switch`` (a file the user picked)
        also moves the Optical | Mechanical switch to the solver of the results."""
        if os.path.isdir(path):
            for cand in (os.path.join(path, "results.json"), os.path.join(path, "out", "results.json")):
                if os.path.exists(cand):
                    path = cand
                    break
        if M.AcousticResults.is_acoustic(path):
            if switch:
                self.physics.value = "mechanical"
            self._load_acoustic(path)
            self._goto("Modes")
            return
        if M.BrillouinResults.is_brillouin(path):
            self._load_brillouin(path)
            self._goto("Brillouin")
            return
        if Chi2Results.is_chi2(path):
            if switch:
                self.physics.value = "optical"
            self._load_chi2(path)
            self._goto("Chi2 (SHG, SPDC)")
            return
        if switch:
            self.physics.value = "optical"
        try:
            self.results = M.Results(path)
        except Exception as e:  # noqa: BLE001
            self.res_summary.object = f"**Could not load** `{path}`: {e}"
            return
        r = self.results
        self.res_summary.object = r.summary() + f"\n\n`{r.path}`"
        m = r.data.get("mesh", {})
        el = m.get("element", {})
        tl = []
        if m.get("num_dofs"):
            tl.append(("Degrees of freedom", f"{m['num_dofs']:,}"))
        if m.get("num_cells"):
            tl.append(("Triangles", f"{m['num_cells']:,}"))
        if el:
            tl.append(("Element", f"{el.get('family', '')} {el.get('degree', '')}"))
        if r.symmetry:
            tl.append(("Domain solved", f"1/{r.symmetry['factor']}"))
        tr = r.data.get("transform") or {}
        a = tr.get("rate_rad_per_um") or next((p.get("rate_rad_per_um") for p in tr.get("parts", []) if p.get("rate_rad_per_um")), None)
        if a:
            tl.append(("Twist", f"{a * 1e3:.4g} rad/mm (period {abs(2 * np.pi / a) / 1e3:.3g} mm)"))
        co = r.data.get("coordinates") or {}
        if co.get("system") == "cylindrical":
            tl.append(("Cylindrical, R_ref", f"{co.get('reference_radius', 0):g} µm"))
        df = pd.DataFrame(r.mode_rows())
        tl.append(("Modes", str(len(df))))
        if "elapsed_s" in r.data:
            tl.append(("Run time", f"{r.data['elapsed_s']:.1f} s"))
        self.res_tiles.object = tiles_html(tl)
        self.res_info.object = kv_html(r.info_rows()) if r.info_rows() else "<div class='cx-note'>No solver information.</div>"
        first = [c for c in ("solve", "mode", "wavelength_um", "m", "m_imag", "quality_factor", "fsr_GHz", "neff",
                             "neff_imag", "neff_lab_estimate",
                             "angular_momentum_jz", "circular_polarisation", "group_index", "te_fraction",
                             "loss_dB_per_cm", "effective_area_um2", "beta2_ps2_per_km", "D_ps_per_nm_km") if c in df]
        drop = [c for c in df.columns if c in ("field_file", "fem_file")]
        df = df[first + [c for c in df.columns if c not in first and c not in drop]]
        self._syncing = True
        try:
            self.mode_table.value = df
            self.mode_table.formatters = {c: NumberFormatter(format=_num_format(c)) for c in df.columns if df[c].dtype.kind == "f"}
            opts = {"none": -1}
            for i, row in df.iterrows():
                opts[f"λ = {row.get('wavelength_um', float('nan')):g} µm, mode {int(row['mode'])}, "
                     f"n_eff = {row.get('neff', float('nan')):.5f}"] = int(i)
            self.f_modeb.options = opts
            self.f_modeb.value = -1
            self.f_unfold.disabled = r.symmetry is None
            self.mode_table.selection = [0] if len(df) else []
        finally:
            self._syncing = False
        self._on_mode_select()
        self._update_dispersion()
        self._refresh_status()

    def _on_mode_select(self) -> None:
        if self._syncing:
            return
        r = self.results
        if r is None or not self.mode_table.selection:
            self.mode_tiles.object = ""
            return
        row = self.mode_table.value.iloc[self.mode_table.selection[0]]

        def val(k: str) -> float | None:
            v = row.get(k)
            return float(v) if v is not None and isinstance(v, (int, float, np.floating)) and np.isfinite(v) else None

        tl = [("Mode", f"{int(row['mode'])} at {row.get('wavelength_um', float('nan')):g} µm")]
        for k, lab, fmt in (("m", "azimuthal order m", "{:.6f}"), ("m_imag", "Im m", "{:.3e}"),
                            ("quality_factor", "radiation Q", "{:.4g}"), ("fsr_GHz", "FSR (GHz)", "{:.2f}"),
                            ("neff", "n_eff", "{:.6f}"), ("neff_lab_estimate", "n_eff lab (β − jα)/k₀", "{:.6f}"),
                            ("angular_momentum_jz", "⟨J_z⟩", "{:+.3f}"), ("circular_polarisation", "circular pol. S₃",
                                                                         "{:+.3f}"),
                            ("group_index", "n_g", "{:.5f}"),
                            ("te_fraction", "TE fraction", "{:.3f}"), ("effective_area_um2", "A_eff (µm²)", "{:.4g}"),
                            ("loss_dB_per_cm", "Loss (dB/cm)", "{:.3g}"), ("beta2_ps2_per_km", "β₂ (ps²/km)", "{:.4g}"),
                            ("D_ps_per_nm_km", "D (ps/nm/km)", "{:.4g}"), ("gamma_per_W_per_m", "γ (1/W/m)", "{:.4g}"),
                            ("residual", "Residual", "{:.1e}")):
            if val(k) is not None:
                tl.append((lab, fmt.format(val(k))))
        self.mode_tiles.object = tiles_html(tl)
        self._show_field()

    def _presets(self) -> dict[str, str | None]:
        return FIELD_PRESETS_CYL if getattr(self, "_field_frame", "cartesian") == "cylindrical" else FIELD_PRESETS

    def _set_field_frame(self, frame: str, axis: float = 0.0) -> None:
        """Quantity menu, help text and axis names for fields in Cartesian or cylindrical components
        (mesh x = r + axis, mesh y = z)."""
        if frame == getattr(self, "_field_frame", "cartesian"):
            return
        self._field_frame = frame
        self._syncing = True
        try:
            self.f_preset.options = list(self._presets())
            self.f_preset.value = "|E|²"
            self.f_expr.value = "E2"
        finally:
            self._syncing = False
        self.f_help.object = f"<div class='cx-note'>{FIELD_HELP_CYL if frame == 'cylindrical' else FIELD_HELP}</div>"
        a, b = ("r", "z") if frame == "cylindrical" and not axis else ("x", "z") if frame == "cylindrical" else ("x", "y")
        for w, n in zip(self.f_win, (f"{a} min", f"{a} max", f"{b} min", f"{b} max")):
            w.name = n
        self.f_cx.name, self.f_cy.name = f"Cut at {a} (µm)", f"Cut at {b} (µm)"
        self.f_arrows.name = "E arrows in (r, z)" if frame == "cylindrical" else "Eₜ arrows"

    def _on_preset(self, event) -> None:
        e = self._presets().get(event.new)
        if e is not None and self.f_expr.value != e:
            self.f_expr.value = e  # triggers _on_expr

    def _on_expr(self, event) -> None:
        match = next((k for k, v in self._presets().items() if v == event.new.strip()), "custom expression")
        if self.f_preset.value != match:
            self._syncing = True
            try:
                self.f_preset.value = match
            finally:
                self._syncing = False
        self._show_field()

    def _field_error(self, msg: str, kind: str = "warning") -> None:
        self.field_msg.object, self.field_msg.alert_type, self.field_msg.visible = msg, kind, True

    def _show_field(self) -> None:
        r = self.results
        if self._syncing or r is None or not self.mode_table.selection:
            return
        df = self.mode_table.value
        row = df.iloc[self.mode_table.selection[0]]
        si, mi = int(row["solve"]), int(row["mode"])
        regs = r.regions(si) if r.solves else []
        if regs:
            lines = []
            for g in regs:
                cyl = "eps_cyl_real" in g
                key = "eps_cyl" if cyl else "eps_lab"
                e = np.asarray(g[key + "_real"]) + 1j * np.asarray(g[key + "_imag"])
                off = np.abs(e - np.diag(np.diag(e))).max()
                lab = "diag ε (rr, φφ, zz)" if cyl else "diag ε<sub>lab</sub>"
                lines.append(f"**{g['name']}** ({g['material']}, orientation {g.get('orientation') or 'identity'}): "
                             f"{lab} = {', '.join(f'{v.real:.5f}' for v in np.diag(e))}"
                             + (f", off-diagonal max {off:.2e}" if off > 1e-12 else ""))
            self.region_eps.object = "\n\n".join(lines)
        self._fem_row = r.fem_file(si, mi)
        self.f_save.disabled = self._fem_row is None
        self.f_save.label = ("Save field (FEM triangles, .npz)" if self._fem_row
                             else "No FEM field file for this mode (run again)")
        unfold = bool(self.f_unfold.value)
        f = r.fields(si, mi, unfold=unfold)
        if f is not None and M.frame_of(f) != getattr(self, "_field_frame", "cartesian"):
            self._set_field_frame(M.frame_of(f), float(np.real(f.get("cyl_axis", 0.0))))
        if f is None:
            self._field_error("No sampled fields for this mode. Enable *Save sampled fields* before running.", "light")
            self.field_pane.object = self.cuts_pane.object = self.comp_pane.object = None
            self.field_pane.visible = self.cuts_pane.visible = self.comp_pane.visible = False
            self.field_stats.object = ""
            return
        fb = None
        if self.f_modeb.value is not None and self.f_modeb.value >= 0 and self.f_modeb.value < len(df):
            rb = df.iloc[self.f_modeb.value]
            fb = r.fields(int(rb["solve"]), int(rb["mode"]), unfold=unfold)
        v = M.mesh_view(f)
        on_mesh = v is not None and self.f_on.value == "FEM mesh"
        self.f_on.disabled = v is None
        self.f_smooth.visible = not on_mesh
        self.f_flat.visible = on_mesh
        vb = M.mesh_view(fb) if (on_mesh and fb is not None) else None
        expression = (self.f_expr.value or "").strip() or "E2"
        try:
            z = X.evaluate(expression, f, fb)
            zm = X.evaluate(expression, v, vb) if on_mesh else None
        except X.ExpressionError as e:
            self._field_error(f"**Expression**: {e}")
            return
        except Exception as e:  # noqa: BLE001
            self._field_error(f"**Expression**: {type(e).__name__}: {e}")
            return
        if v is None:
            self._field_error("These results were written before fields were stored on the FEM mesh: showing the "
                              "sampled grid. Run again for triangle-based maps.", "light")
        else:
            self.field_msg.visible = False
        self.field_pane.visible = True
        is_complex = np.iscomplexobj(z) and np.abs(np.imag(z)).max() > 1e-14 * max(np.abs(z).max(), 1e-300)
        self.f_part.disabled = not is_complex
        label = expression if len(expression) <= 28 else expression[:25] + "…"
        if is_complex:
            part = self.f_part.value
            if on_mesh and part == "aligned":  # one phase for both views: the one at the mesh peak
                k = int(np.nanargmax(np.abs(np.nan_to_num(zm))))
                ph = np.conj(zm[k]) / abs(zm[k]) if abs(zm[k]) > 0 else 1.0
                z, zm = np.real(z * ph), np.real(zm * ph)
            else:
                z = PART_FUN[part](z)
                zm = PART_FUN[part](zm) if on_mesh else None
            label = {"aligned": "Re", "abs": "abs", "real": "Re", "imag": "Im", "phase": "arg"}[part] + f"({label})"
        z = np.real(z).astype(float)
        if on_mesh:
            zm = np.real(zm).astype(float)
        title = f"mode {mi} at {row.get('wavelength_um', float('nan')):g} µm, n_eff = {row.get('neff', float('nan')):.6f}"
        win = tuple(w.value for w in self.f_win)
        zz = np.where(np.isfinite(z), z, 0.0)
        j, i = np.unravel_index(np.argmax(np.abs(zz)), zz.shape)
        st = P.mesh_stats(v, zm) if on_mesh else None
        px, py = (st["x_peak"], st["y_peak"]) if st else (float(f["x"][i]), float(f["y"][j]))
        cx = self.f_cx.value if self.f_cx.value is not None else px
        cy = self.f_cy.value if self.f_cy.value is not None else py
        cuts = bool(self.f_cuts.value)
        cmap = None if self.f_cmap.value == "auto" else self.f_cmap.value
        if cmap is None and is_complex and self.f_part.value == "phase":
            cmap = "Twilight"
        self.f_floor.disabled = self.f_scale.value != "dB"
        self.f_sym.disabled = self.f_norm.disabled = self.f_scale.value == "dB"
        scale = dict(label=label, title=title, cmap=cmap, scale=self.f_scale.value, zmin=self.f_min.value,
                     zmax=self.f_max.value, symmetric=bool(self.f_sym.value), normalise=bool(self.f_norm.value),
                     db_floor=float(self.f_floor.value or -40.0), outlines=bool(self.f_outline.value),
                     window=win if any(w is not None for w in win) else None,
                     cut_x=cx if cuts else None, cut_y=cy if cuts else None)
        try:
            if on_mesh:
                arrows = P._arrow_segments(f, int(self.f_stride.value or 8)) if self.f_arrows.value else None
                self.field_pane.object = P.mesh_map_figure(v, zm, flat=bool(self.f_flat.value), arrows=arrows, **scale)
            else:
                self.field_pane.object = P.image_figure(
                    f, z, smooth=bool(self.f_smooth.value), arrows=bool(self.f_arrows.value),
                    arrow_stride=int(self.f_stride.value or 8), **scale)
        except Exception as e:  # noqa: BLE001
            self._field_error(f"**Plot**: {type(e).__name__}: {e}")
            return
        self.cuts_pane.visible = cuts
        if cuts:
            self.cuts_pane.object = P.cuts_figure(f, z, cx, cy, label=label)
        self.comp_pane.visible = bool(self.f_comp.value)
        if self.f_comp.value:
            self.comp_pane.object = P.mesh_components_figure(v) if on_mesh else P.field_components_figure(f)
        if on_mesh:
            self.field_stats.object = kv_html([
                ("min", f"{st['min']:.5g}"), ("max", f"{st['max']:.5g}"),
                (f"peak |value| at ({P.axis_names(f)[2]}, {P.axis_names(f)[3]})", f"({st['x_peak']:.4g}, {st['y_peak']:.4g}) µm"),
                ("∫ value dA over the mesh (µm² × units)", f"{st['integral']:.6g}"),
                ("drawn on", f"{st['triangles']:,} triangles (each cell split into {int(f.get('mesh_level', 1)) ** 2})"
                 + (", mirrored from the reduced domain" if r.symmetry and unfold else "")),
            ])
            return
        integral = float(_trapz(_trapz(zz, f["x"], axis=1), f["y"]))
        self.field_stats.object = kv_html([
            ("min", f"{np.nanmin(z):.5g}"), ("max", f"{np.nanmax(z):.5g}"),
            ("peak |value| at (x, y)", f"({f['x'][i]:.4g}, {f['y'][j]:.4g}) µm"),
            ("∫ value dA over the sampled window (µm² × units)", f"{integral:.6g}"),
            ("grid", f"{len(f['x'])} × {len(f['y'])}" + (", mirrored from the reduced domain" if r.symmetry and unfold else "")),
        ])

    # ================================================================== 6 dispersion
    def _build_dispersion(self) -> None:
        self.d_x = pn.widgets.RadioButtonGroup(options={"wavelength": "wavelength_um", "frequency": "frequency_THz"},
                                               value="wavelength_um", button_type="primary", button_style="outline",
                                               width=220, align="end")
        self.d_y1 = pn.widgets.Select(name="Left plot", options=["neff"], width=230)
        self.d_y2 = pn.widgets.Select(name="Right plot", options=["neff"], width=230)
        self.d_branches = pn.widgets.MultiChoice(name="Modes / branches", options=[], width=520)
        for w in (self.d_x, self.d_y1, self.d_y2, self.d_branches):
            w.param.watch(lambda e: self._plot_dispersion(), "value")
        self.d_fig1 = pn.pane.Plotly(height=470)
        self.d_fig2 = pn.pane.Plotly(height=470)
        # right-click a point: a small mode-profile inset, drawn with the Modes tab's plot settings
        self._insets: list[dict[str, Any]] = []
        self._inset_cache: dict[tuple, Any] = {}
        self.d_wrap = []
        for fig in (self.d_fig1, self.d_fig2):
            ins = {"title": pn.pane.HTML("", margin=(0, 26, 0, 4), styles={"font-size": "12px"}),
                   "msg": pn.pane.HTML("", margin=(2, 4), visible=False, styles={"font-size": "12px"}),
                   "pane": pn.pane.Plotly(height=300, width=364, visible=False, margin=0,
                                          config={"displayModeBar": False}),
                   "point": None}
            ins["box"] = pn.Column(ins["title"], ins["msg"], ins["pane"], width=368, margin=0)
            wrap = ContextClickPlot(plot=fig, inset=ins["box"], inset_width=380, sizing_mode="stretch_width",
                                    on_point=lambda msg, i=len(self._insets): self._on_dispersion_point(i, msg))
            ins["wrap"] = wrap
            self._insets.append(ins)
            self.d_wrap.append(wrap)
        self.d_hint = note("Right-click a point to see its mode profile, drawn with the plot settings of the "
                           "<b>Modes</b> tab (quantity, part, colour map and scale, view).", visible=False)
        self.d_dint = pn.pane.Plotly(height=470)
        # pump / ring radius are post-processing: D_int is recomputed from the saved sweep, no new solve
        self.d_pump = pn.widgets.EditableFloatSlider(name="Pump wavelength (µm)", start=1.0, end=2.0, value=1.5,
                                                     step=0.001, format="0.0000", width=330)
        self.d_radius = pn.widgets.FloatInput(name="Ring radius (µm)", value=100.0, start=0.1, step=1.0, width=150)
        self.d_mumax = pn.widgets.IntInput(name="µ max", value=100, start=1, end=5000, step=10, width=100)
        self.d_reset = pn.widgets.Button(name="Reset to run", width=120, align="end")
        self.d_reset.on_click(lambda e: self._reset_dint())
        self.d_dint_csv = pn.widgets.FileDownload(callback=self._dint_csv, filename="dint.csv", label="Download D_int CSV",
                                                  width=170, align="end")
        for w in (self.d_pump, self.d_radius, self.d_mumax):
            w.param.watch(lambda e: self._plot_dint(), "value")
        self.d_dint_info = pn.pane.HTML("", margin=(0, 10))
        self.d_dint_card = card(
            "Integrated dispersion of the resonator",
            pn.Row(self.d_pump, self.d_radius, self.d_mumax, self.d_reset, self.d_dint_csv),
            note("Move the pump or change the ring: D<sub>int</sub> is recomputed from the saved sweep (cubic splines of "
                 "β(ω) and β<sub>k</sub> between samples), without solving again. The pump is limited to the swept band; "
                 "resonances outside it are not shown, and β<sub>2</sub>, β<sub>3</sub> are less accurate within ~3 "
                 "samples of its edges."),
            self.d_dint_info, self.d_dint, visible=False)
        self.d_note = pn.pane.Markdown("Load results from a wavelength sweep to see dispersion curves.")
        self.d_csv = pn.widgets.FileDownload(callback=self._dispersion_csv, filename="dispersion.csv", label="Download CSV",
                                             width=160, align="end")
        self.tab_dispersion = pn.Column(
            card("Curves of the loaded results", pn.Row(self.d_x, self.d_y1, self.d_y2, self.d_csv), self.d_branches,
                 self.d_note, self.d_hint),
            pn.Row(card("", self.d_wrap[0]), card("", self.d_wrap[1])), self.d_dint_card)

    def _update_dispersion(self) -> None:
        r = self.results
        if r is None:
            return
        ser = r.series()
        q = r.quantities()
        self._syncing = True
        try:
            self.d_y1.options = q
            self.d_y2.options = q
            self.d_y1.value = "neff" if "neff" in q else (q[0] if q else None)
            second = [k for k in ("D_ps_per_nm_km", "beta2_ps2_per_km", "group_index") if k in q]
            self.d_y2.value = second[0] if second else self.d_y1.value
            self.d_branches.options = list(ser)
            tracked = [b for b in ser if b.startswith("tracked")]
            self.d_branches.value = tracked or list(ser)
        finally:
            self._syncing = False
        if r.is_dispersion_run():
            self.d_note.object = ""
        elif len({float(w) for d in ser.values() for w in d["wavelength_um"]}) > 1:
            self.d_note.object = ("Untracked sweep: points are grouped by mode index at each wavelength, which can swap at "
                                  "crossings. Enable *Track one mode and compute dispersion* for β₂, D and γ.")
        else:
            self.d_note.object = "Single wavelength: run a wavelength sweep to see dispersion curves."
        self._inset_cache.clear()
        for ins in self._insets:
            ins["point"] = None
            ins["wrap"].open = False
        self.d_hint.visible = self._any_saved_fields()
        band = r.pump_range()
        res = r.resonator()
        self.d_dint_card.visible = band is not None or res is not None
        for w in (self.d_pump, self.d_radius, self.d_mumax, self.d_reset, self.d_dint_csv):
            w.disabled = band is None  # older results without beta(omega) in the table: show the saved D_int only
        if band is not None:
            self._reset_dint()
        elif res is not None:
            self.d_dint_info.object = ""
            self.d_dint.object = P.dint_figure(res)
        self._plot_dispersion()

    def _reset_dint(self) -> None:
        """D_int controls back to the run's own resonator (or defaults when it had none)."""
        r = self.results
        band = r.pump_range() if r is not None else None
        if band is None:
            return
        dfl = r.resonator_defaults()
        self._syncing = True
        try:
            self.d_pump.param.update(start=band[0], end=band[1], fixed_start=band[0], fixed_end=band[1],
                                     value=min(max(dfl["pump_wavelength_um"], band[0]), band[1]))
            self.d_radius.value = round(dfl["radius_um"], 6)
            self.d_mumax.value = dfl["mu_max"]
        finally:
            self._syncing = False
        self._plot_dint()

    def _dint_now(self) -> dict[str, Any] | None:
        r = self.results
        if r is None or r.pump_range() is None or not self.d_pump.value or not self.d_radius.value:
            return None
        return r.resonator_at(float(self.d_pump.value), float(self.d_radius.value), int(self.d_mumax.value or 100))

    def _plot_dint(self) -> None:
        if self._syncing or self.results is None or not self.d_dint_card.visible or self.d_pump.disabled:
            return
        try:
            res = self._dint_now()
        except Exception as e:  # noqa: BLE001
            self.d_dint_info.object = f"<div class='cx-note'>Could not compute D<sub>int</sub>: {html.escape(str(e))}</div>"
            return
        if res is None:
            return
        ref = self.results.resonator()
        same = ref is not None and np.isclose(ref.get("pump_wavelength_um", np.nan), res["pump_wavelength_um"]) \
            and np.isclose(ref.get("round_trip_length_um", np.nan), res["round_trip_length_um"]) \
            and len(ref.get("mu", [])) == len(res["mu"])
        self.d_dint.object = P.dint_figure(res, reference=None if same else ref)
        ok = np.isfinite(np.asarray(res["Dint_over_2pi_GHz_exact"], float))
        mu = np.asarray(res["mu"])[ok]
        tiles = [("pump λ" + (" (limited to the swept band)" if res.get("clamped") else ""),
                  f"{res['pump_wavelength_um']:.4f} µm"),
                 ("pump frequency", f"{M.C_UM_THZ / res['pump_wavelength_um']:.3f} THz"),
                 ("FSR = D₁/2π", f"{res['FSR_GHz']:.5g} GHz"),
                 ("D₂/2π" + (" · anomalous" if res["D2_over_2pi_Hz"] > 0 else " · normal"),
                  _hz(res["D2_over_2pi_Hz"])),
                 ("D₃/2π", _hz(res["D3_over_2pi_Hz"])),
                 ("µ inside the swept band", f"{mu.min()} … {mu.max()}" if len(mu) else "none")]
        if res.get("g0_over_2pi_Hz") is not None:
            tiles.append(("Kerr g₀/2π (LLE, per photon)", _hz(res["g0_over_2pi_Hz"])))
        self.d_dint_info.object = tiles_html(tiles)
        if self.d_x.value and self.d_y1.value:
            self._plot_dispersion()

    def _dint_csv(self):
        try:
            res = self._dint_now()
        except Exception:  # noqa: BLE001
            res = None
        if res is None:
            return io.StringIO("")
        head = (f"# pump_wavelength_um={res['pump_wavelength_um']:.9g}, round_trip_length_um={res['round_trip_length_um']:.9g}, "
                f"FSR_GHz={res['FSR_GHz']:.9g}, D2_over_2pi_Hz={res['D2_over_2pi_Hz']:.9g}, "
                f"D3_over_2pi_Hz={res['D3_over_2pi_Hz']:.9g}"
                + (f", g0_over_2pi_Hz={res['g0_over_2pi_Hz']:.9g}" if res.get("g0_over_2pi_Hz") is not None else "") + "\n")
        cols = ["mu", "frequency_THz", "Dint_over_2pi_GHz_exact", "Dint_over_2pi_GHz_taylor", "g_over_2pi_Hz", "kerr_weight"]
        df = pd.DataFrame({k: res[k] for k in cols if k in res})
        return io.StringIO(head + df.to_csv(index=False))

    def _plot_dispersion(self) -> None:
        if self._syncing or self.results is None:
            return
        ser = self.results.series()
        br = self.d_branches.value or None
        pump = self.d_pump.value if self.d_dint_card.visible and not self.d_pump.disabled else None
        for fig, y in ((self.d_fig1, self.d_y1.value), (self.d_fig2, self.d_y2.value)):
            if y:
                f = P.dispersion_figure(ser, y, self.d_x.value, br)
                fig.object = P.mark_pump(f, pump, self.d_x.value) if pump else f

    def _any_saved_fields(self) -> bool:
        r = self.results
        if r is None:
            return False
        d = r.dispersion or {}
        if any(d.get(k) for k in ("fem_files", "field_files")):
            return True
        return any(md.get("fem_file") or md.get("field_file") for s in r.solves for md in s.get("modes", []))

    def _on_dispersion_point(self, which: int, msg: dict[str, Any]) -> None:
        """Right-click on a dispersion point: open the inset of that plot for the point's mode."""
        pt = next((p for p in msg.get("points", []) if isinstance(p.get("customdata"), list)
                   and len(p["customdata"]) >= 3 and p["customdata"][0] is not None), None)
        if pt is None:
            return
        cd = pt["customdata"]
        self._insets[which]["point"] = {"solve": int(cd[0]), "mode": int(cd[1]), "tracked": bool(cd[2]),
                                        "wavelength_um": cd[3] if len(cd) > 3 else None,
                                        "branch": pt.get("name") or "", "y": pt.get("y")}
        self._show_inset(which)
        self._insets[which]["wrap"].open = True

    def _refresh_insets(self) -> None:
        for i, ins in enumerate(self._insets):
            if ins["point"] is not None and ins["wrap"].open:
                self._show_inset(i)

    def _inset_message(self, ins: dict[str, Any], text: str) -> None:
        ins["msg"].object = f"<div class='cx-note'>{text}</div>"
        ins["msg"].visible = True
        ins["pane"].visible = False
        ins["pane"].object = None

    def _show_inset(self, which: int) -> None:
        ins, r = self._insets[which], self.results
        p = ins["point"]
        if r is None or p is None:
            return
        wl = p.get("wavelength_um")
        ylab = self.d_y1.value if which == 0 else self.d_y2.value
        yv = p.get("y")
        ins["title"].object = (f"<b>{html.escape(p['branch'])}</b> · λ = {wl:.5g} µm"
                               + (f" · {P.LABELS.get(ylab) or html.escape(str(ylab))} = {yv:.6g}" if isinstance(yv, (int, float)) else "")
                               if isinstance(wl, (int, float)) else f"<b>{html.escape(p['branch'])}</b>")
        unfold = bool(self.f_unfold.value)
        key = (r.path, p["solve"], p["mode"], p["tracked"], unfold)
        if key not in self._inset_cache:
            try:
                self._inset_cache[key] = r.point_view(p["solve"], p["mode"], p["tracked"], unfold=unfold)
            except Exception as e:  # noqa: BLE001
                self._inset_cache[key] = f"Could not read the field file: {type(e).__name__}: {e}"
        v = self._inset_cache[key]
        if isinstance(v, str):
            self._inset_message(ins, html.escape(v))
            return
        if v is None:
            fem, grid = r.point_files(p["solve"], p["mode"], p["tracked"])
            self._inset_message(ins, "Fields were not saved for this point." if not grid else
                                "Only a sampled grid without the FEM mesh was saved for this point; open it in "
                                "the <b>Modes</b> tab.")
            return
        expression = (self.f_expr.value or "").strip() or "E2"
        if re.search(r"\b[A-Za-z]\w*_b\b", expression):
            self._inset_message(ins, f"The Modes tab expression <code>{html.escape(expression)}</code> uses a second "
                                     "mode (_b), which the inset cannot show.")
            return
        try:
            z = X.evaluate(expression, v)
        except Exception as e:  # noqa: BLE001
            self._inset_message(ins, f"Expression <code>{html.escape(expression)}</code>: {html.escape(str(e))}")
            return
        label = expression if len(expression) <= 20 else expression[:17] + "…"
        part = self.f_part.value
        is_complex = np.iscomplexobj(z) and np.abs(np.imag(z)).max() > 1e-14 * max(np.abs(z).max(), 1e-300)
        if is_complex:
            z = PART_FUN[part](z)
            label = {"aligned": "Re", "abs": "abs", "real": "Re", "imag": "Im", "phase": "arg"}[part] + f"({label})"
        cmap = None if self.f_cmap.value == "auto" else self.f_cmap.value
        if cmap is None and is_complex and part == "phase":
            cmap = "Twilight"
        win = tuple(w.value for w in self.f_win)
        try:
            fig = P.mesh_map_figure(
                v, np.real(z).astype(float), label=label, cmap=cmap, scale=self.f_scale.value, zmin=self.f_min.value,
                zmax=self.f_max.value, symmetric=bool(self.f_sym.value), normalise=bool(self.f_norm.value),
                db_floor=float(self.f_floor.value or -40.0), flat=bool(self.f_flat.value),
                outlines=bool(self.f_outline.value), window=win if any(w is not None for w in win) else None,
                height=300)
        except Exception as e:  # noqa: BLE001
            self._inset_message(ins, f"Plot: {html.escape(type(e).__name__)}: {html.escape(str(e))}")
            return
        fig.update_layout(margin=dict(l=2, r=2, t=2, b=2), showlegend=False,
                          scene=dict(xaxis=dict(title_text="", showticklabels=False),
                                     yaxis=dict(title_text="", showticklabels=False)))  # a quick look: no ticks
        fig.update_traces(selector=dict(type="mesh3d"), colorbar=dict(thickness=10, len=0.85, title=dict(font=dict(size=11))))
        ins["msg"].visible = False
        ins["pane"].object = fig
        ins["pane"].visible = True

    def _dispersion_csv(self):
        if self.results is None:
            return io.StringIO("")
        frames = []
        for b, d in self.results.series().items():
            df = pd.DataFrame({k: v for k, v in d.items() if len(v) == len(d["wavelength_um"]) and k not in M.POINT_ID_KEYS})
            df.insert(0, "branch", b)
            frames.append(df)
        return io.StringIO(pd.concat(frames).to_csv(index=False) if frames else "")

    # ================================================================== 7 sweeps explorer
    def _build_sweeps(self) -> None:
        self.x_select = pn.widgets.Select(name="Parameter sweeps in the workspace (newest first)", options={}, width=520)
        self.x_select.param.watch(lambda e: e.new and self._load_sweep(e.new), "value")
        refresh = pn.widgets.Button(name="Refresh", width=90, align="end")
        refresh.on_click(lambda e: self._refresh_sweep_list(reload=True))
        self.x_summary = pn.pane.Markdown("No parameter sweep yet. Set one up in **Run & sweeps**.")
        self.x_x = pn.widgets.Select(name="x axis", options=[], width=250)
        self.x_y = pn.widgets.Select(name="y axis", options=[], width=250)
        self.x_by = pn.widgets.Select(name="One curve per", options=["(nothing)"], width=250)
        self.x_fix = [pn.widgets.Select(name=f"fix {i}", options=["all"], value="all", width=200, visible=False)
                      for i in range(N_LEVELS + 2)]
        for w in (self.x_x, self.x_y, self.x_by, *self.x_fix):
            w.param.watch(lambda e: self._plot_sweep(), "value")
        self.x_fig = pn.pane.Plotly(height=520)
        self.x_table = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True, selectable=1, height=330,
                                            layout="fit_data_stretch", pagination="local", page_size=15, theme="simple")
        self.x_open = pn.widgets.Button(name="Open selected point in Modes", button_type="primary", width=240)
        self.x_open.on_click(self._open_sweep_point)
        self.x_csv = pn.widgets.FileDownload(callback=self._sweep_csv, filename="sweep.csv", label="Download CSV", width=160)
        self.tab_sweeps = pn.Column(
            card("Parameter sweep", pn.Row(self.x_select, refresh), self.x_summary),
            card("Plot", pn.Row(self.x_x, self.x_y, self.x_by), pn.Row(*self.x_fix), self.x_fig),
            card("Points shown (one row per point, wavelength and mode)", self.x_table, pn.Row(self.x_open, self.x_csv),
                 note("Fields of any point are saved if <b>Save sampled fields</b> was on: select a row and open it in "
                      "<b>Modes</b>.")))

    def _refresh_sweep_list(self, select: str | None = None, reload: bool = False) -> None:
        dirs = S.find_sweeps(self.workspace)
        self.x_select.options = {os.path.basename(d): d for d in dirs}
        target = select or (self.x_select.value if self.x_select.value in dirs else (dirs[0] if dirs else None))
        if target:
            same = self.x_select.value == target
            self.x_select.value = target
            if same or reload or self.sweep is None:
                self._load_sweep(target)

    def _load_sweep(self, path: str) -> None:
        try:
            self.sweep = S.SweepResults(path)
            self.sweep_rows = self.sweep.rows()
        except Exception as e:  # noqa: BLE001
            self.x_summary.object = f"**Could not load** `{path}`: {e}"
            return
        sw, rows = self.sweep, self.sweep_rows
        self.x_summary.object = sw.summary() + f"\n\n`{sw.dir}`"
        if not rows:
            self.x_fig.object = None
            self.x_table.value = pd.DataFrame()
            return
        df = pd.DataFrame(rows)
        num = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in ("point",)]
        dims = list(sw.labels) + [c for c in ("wavelength_um", "mode") if c in df and df[c].nunique() > 1]
        self._x_dims = dims
        self._syncing = True
        try:
            xs = dims + [c for c in ("frequency_THz",) if c in df and df[c].nunique() > 1]
            self.x_x.options = xs
            self.x_x.value = sw.labels[-1] if df[sw.labels[-1]].nunique() > 1 else xs[0]
            ys = [c for c in num if c not in sw.labels and c not in ("mode", "wavelength_um", "frequency_THz", "k0_per_um")]
            self.x_y.options = ys
            self.x_y.value = "neff" if "neff" in ys else (ys[0] if ys else None)
            self.x_by.options = ["(nothing)", *dims]
            others = [d for d in dims if d != self.x_x.value]
            self.x_by.value = "mode" if "mode" in others else (others[0] if others else "(nothing)")
            for w in self.x_fix:
                w.visible = False
            for w, d in zip(self.x_fix, dims):
                vals = sorted(df[d].dropna().unique().tolist())
                w.name = f"{P.label(d)} ="
                w.options = {"all": "all", **{f"{v:g}": v for v in vals}}
                w.value = "all"
        finally:
            self._syncing = False
        self._plot_sweep()

    def _sweep_filtered(self) -> pd.DataFrame:
        df = pd.DataFrame(self.sweep_rows)
        if df.empty:
            return df
        used = {self.x_x.value, self.x_by.value}
        if self.x_x.value == "frequency_THz":
            used.add("wavelength_um")
        for w, d in zip(self.x_fix, getattr(self, "_x_dims", [])):
            w.visible = d not in used
            if w.visible and w.value != "all":
                df = df[np.isclose(df[d].astype(float), float(w.value))]
        return df

    def _plot_sweep(self) -> None:
        if self._syncing or self.sweep is None or not self.sweep_rows:
            return
        df = self._sweep_filtered()
        x = self.x_x.value
        by = None if self.x_by.value in (None, "(nothing)") or self.x_by.value == x else self.x_by.value
        # every dimension that is neither the x axis nor fixed to one value separates curves
        skip = {x, "wavelength_um" if x == "frequency_THz" else x}
        free = [d for d in getattr(self, "_x_dims", []) if d not in skip and d in df and df[d].nunique() > 1]
        keys = ([by] if by else []) + [d for d in free if d != by]
        if x and self.x_y.value and not df.empty:
            rows = df.to_dict("records")
            if len(keys) == 1:
                group = keys[0]
            elif keys:
                group = "curve"
                for r in rows:
                    r["curve"] = ", ".join(f"{P.label(k)} = {r[k]:g}" for k in keys)
            else:
                group = None
            self.x_fig.object = P.sweep_figure(rows, x, self.x_y.value, group, title=self.sweep.name)
        self.x_table.value = df.reset_index(drop=True)
        self.x_table.formatters = {c: NumberFormatter(format=_num_format(c)) for c in df.columns
                                   if df[c].dtype.kind == "f" and c not in self.sweep.labels}

    def _open_sweep_point(self, event=None) -> None:
        if self.sweep is None or not self.x_table.selection:
            return
        row = self.x_table.value.iloc[self.x_table.selection[0]]
        p = self.sweep.point_results(int(row["point"]))
        if os.path.exists(p):
            self._refresh_results_list(select=p)
            self._goto("Modes")

    def _sweep_csv(self):
        return io.StringIO(self._sweep_filtered().to_csv(index=False) if self.sweep_rows else "")

    # ================================================================== 8 acoustic (elastic) modes
    def _build_acoustic(self) -> None:
        self.ac_mode = pn.widgets.RadioButtonGroup(options=["single q", "sweep"], value="sweep", button_type="primary",
                                                   button_style="outline")
        self.ac_q = pn.widgets.FloatInput(name="q (1/µm)", value=11.0, step=0.1, start=0.0, width=130)
        self.ac_q0 = pn.widgets.FloatInput(name="From (1/µm)", value=0.5, step=0.1, start=0.0, width=110)
        self.ac_q1 = pn.widgets.FloatInput(name="To (1/µm)", value=12.0, step=0.1, start=0.0, width=110)
        self.ac_nq = pn.widgets.IntInput(name="Points", value=24, start=2, end=2001, width=90)
        self.ac_neff = pn.widgets.FloatInput(name="Optical n_eff", value=None, step=0.01, width=120)
        self.ac_wl = pn.widgets.FloatInput(name="λ (µm)", value=1.55, step=0.01, start=1e-3, width=100)
        self.ac_sbs = pn.widgets.Button(name="Set q = 2β (backward SBS)", width=210, align="end")
        self.ac_sbs.on_click(self._ac_set_sbs)
        self.ac_sbs_row = pn.Row(self.ac_neff, self.ac_wl, self.ac_sbs)
        self.ac_q_note = note("")
        self.ac_modes = pn.widgets.IntInput(name="Modes per q", value=12, start=1, end=400, width=110)
        self.ac_degree = pn.widgets.IntSlider(name="Degree (Lagrange)", start=1, end=4, value=2, width=150)
        self.ac_bc = pn.widgets.Select(name="Domain edges (default)", options={"free": "free", "clamped": "fixed"},
                                       width=170)
        self.ac_bc.param.watch(self._bc_default, "value")
        self.ac_target = pn.widgets.FloatInput(name="Frequency target (GHz, blank = lowest)", value=None, step=0.5,
                                               width=230)
        self.ac_pml_on = pn.widgets.Checkbox(name="Perfectly matched layer (PML) inside the domain edges", value=False)
        self.ac_pml_shape = pn.widgets.Select(name="Shape", options=["rectangular", "circular"], value="circular",
                                              width=130)
        self.ac_pml_d = pn.widgets.FloatInput(name="Thickness (µm)", value=2.0, start=1e-3, step=0.1, width=130)
        self.ac_pml_order = pn.widgets.IntInput(name="Profile order", value=2, start=0, end=6, width=110)
        self.ac_pml_R = pn.widgets.Select(name="Target reflection", options=PML_REFLECTIONS, value="1e-8", width=130)
        self.ac_pml_kt = pn.widgets.FloatInput(name="k_t (1/µm, blank = auto)", value=None, step=0.1, width=170)
        self.ac_fields = pn.widgets.Checkbox(name="Save displacement fields: native FEM file + grid samples", value=True)
        self.ac_nx = pn.widgets.IntInput(name="grid nx", value=121, start=2, width=100)
        self.ac_ny = pn.widgets.IntInput(name="ny", value=121, start=2, width=100)
        self.ac_run = pn.widgets.Button(name="Run acoustic modes", button_type="success", width=190, height=40)
        self.ac_run.on_click(self._ac_start)
        self.ac_cancel = pn.widgets.Button(name="Cancel", button_type="danger", button_style="outline", width=100,
                                           height=40, disabled=True)
        self.ac_cancel.on_click(lambda e: self.ac_job and self.ac_job.cancel())
        self.ac_status = pn.pane.Markdown("Idle.")
        self.ac_solids = pn.pane.HTML("")
        self.ac_summary = pn.pane.Markdown("No acoustic results loaded. Run in **Run & sweeps**, or pick a result above.")
        self.ac_log = pn.pane.Markdown("", styles={"font-size": "0.82em", "overflow-y": "auto"}, height=330)
        self.ac_progress = pn.indicators.Progress(value=-1, max=100, active=False, bar_color="primary", height=10,
                                                  visible=False)
        self.ac_res_select = pn.widgets.Select(name="Acoustic results in the workspace (newest first)", options={},
                                               width=560)
        self.ac_res_select.param.watch(lambda e: e.new and not self._syncing and self._load_acoustic(e.new), "value")
        ac_refresh = pn.widgets.Button(name="Refresh", width=90, align="end")
        ac_refresh.on_click(lambda e: self._refresh_results_list())
        self.ac_y = pn.widgets.Select(name="Plot", options={"frequency (GHz)": "frequency_GHz",
                                                           "phase velocity (m/s)": "phase_velocity_m_per_s",
                                                           "group velocity (m/s)": "group_velocity_m_per_s",
                                                           "loss (dB/cm, PML)": "loss_dB_per_cm",
                                                           "quality factor (PML)": "quality_factor",
                                                           "Im frequency (GHz, PML)": "frequency_imag_GHz"},
                                      width=220)
        self.ac_y.param.watch(lambda e: self._ac_plot(), "value")
        self.ac_fig = pn.pane.Plotly(height=480)
        self.ac_fig.param.watch(self._ac_click, "click_data")
        self.ac_table = pn.widgets.Tabulator(pd.DataFrame(), height=300, show_index=False, disabled=True,
                                             selectable=1, pagination=None, layout="fit_data_table")
        self.ac_table.param.watch(lambda e: self._ac_show_mode(), "selection")
        self.ac_save = pn.widgets.FileDownload(callback=self._ac_fem_download, filename="fem_displacement.npz",
                                               embed=False, label="Save displacement (FEM triangles, .npz)",
                                               button_type="primary", width=300, disabled=True)
        self.ac_qty = pn.widgets.Select(name="Show", options=["|u|", "|u_t|", "|u_z|", "Re u_x", "Re u_y", "Re u_z"],
                                        width=130)
        self.ac_arrows = pn.widgets.Checkbox(name="In-plane displacement arrows", value=True, align="end")
        for w in (self.ac_qty, self.ac_arrows):
            w.param.watch(lambda e: self._ac_show_mode(), "value")
        self.ac_flat = pn.widgets.Checkbox(name="flat triangles", value=False, align="end")
        self.ac_flat.param.watch(lambda e: self._ac_show_mode(), "value")
        self.ac_tiles = pn.pane.HTML("")
        self.ac_field = pn.pane.Plotly(height=520)
        # ---- boundary conditions picked on the solid surface
        self.bc_spec: dict[str, Any] = {"default": "free"}
        self.bc_mesh: dict[str, np.ndarray] | None = None
        self.bc_rows: list[dict[str, Any]] = []
        self.bc_job: M.Job | None = None
        self.bc_apply = pn.widgets.RadioButtonGroup(options={"clamp (fixed)": "fixed", "free": "free"}, value="fixed",
                                                    button_type="primary", button_style="outline", width=230)
        side_opts = {"(default)": "", "free": "free", "clamped": "fixed", "symmetric (u_n = 0)": "symmetric",
                     "antisymmetric (u_t = 0)": "antisymmetric"}
        self.bc_sides = {sd: pn.widgets.Select(name=sd, options=side_opts, value="", width=165)
                         for sd in ("left", "right", "bottom", "top")}
        for w in self.bc_sides.values():
            w.param.watch(self._bc_side, "value")
        self.bc_find = pn.widgets.Button(name="Find boundary segments", button_type="primary", width=200)
        self.bc_find.on_click(self._bc_start_mesh)
        self.bc_reset = pn.widgets.Button(name="Make all free", button_type="light", width=130)
        self.bc_reset.on_click(self._bc_reset)
        self.bc_pane = pn.pane.Plotly(height=560, config={"displayModeBar": True, "scrollZoom": True})
        self.bc_pane.param.watch(self._bc_click, "click_data")
        self.bc_pane.param.watch(self._bc_select, "selected_data")
        self.bc_status = pn.pane.HTML("<div class='cx-note'>Press <b>Find boundary segments</b> to mesh the solid and "
                                      "show its surface.</div>")
        self.bc_yaml = pn.pane.Markdown("", styles={"font-size": "0.85em"})
        for w in (self.ac_mode, self.ac_fields):
            w.param.watch(lambda e: self._ac_visibility(), "value")
        self._ac_visibility()
        self.ac_pml_card = card(
            "Absorbing boundary (PML)", self.ac_pml_on,
            pn.Row(self.ac_pml_shape, self.ac_pml_d, self.ac_pml_order, self.ac_pml_R), self.ac_pml_kt,
            note("Complex coordinate stretch of the elastic equations in the outer part of the domain, which must be a "
                 "solid (the cladding the modes leak into). The problem becomes non-Hermitian: at real q, leaky modes "
                 "get a complex frequency, reported with its quality factor, a loss in dB/cm (−Im Ω / v<sub>g</sub>) "
                 "and the fraction of energy in the layer. Set the <b>Frequency target</b> (<b>Run &amp; sweeps</b>) "
                 "near the modes sought: the PML strength is tuned to the grazing bulk waves those modes radiate "
                 "(k<sub>t</sub> = √((Ω/v)² − q²), slowest radiating wave of the cladding), or give k<sub>t</sub>."))
        # Same tab order as the optical solver: Boundaries, Run & sweeps, Modes, Dispersion
        self.tab_ac_boundaries = pn.Column(
            pn.Row(
                card("Domain edges", self.ac_bc,
                     note("Default for every surface segment of the solid that touches the domain edge: "
                          "<b>free</b> (traction-free) or <b>clamped</b> (u = 0). Surfaces next to void regions are "
                          "free unless picked below."), width=440, sizing_mode="fixed"),
                card("Solid and void", self.ac_solids,
                     note("Geometry and materials come from <b>Structure</b>. Regions whose material has a density and "
                          "a stiffness tensor (<code>acoustic: {density, stiffness_voigt}</code>) are solid; the others "
                          "(vacuum, air) are left out, so the solid surface is traction-free. The full anisotropic "
                          "stiffness and the crystal orientations of <b>Materials &amp; orientation</b> are used. Twist "
                          "and symmetry are optical-only for now."))),
            card("Sides of the rectangular domain", pn.Row(*self.bc_sides.values()),
                 note("Per-side conditions where the solid touches the domain edge, over the default. Mirror planes: "
                      "<b>symmetric</b> (normal displacement 0, shear traction free) and <b>antisymmetric</b> "
                      "(tangential displacement 0). In cylindrical coordinates symmetric top and bottom give the "
                      "plane-strain and antisymmetric the anti-plane modes of an infinite cylinder.")),
            self.ac_pml_card,
            card("Boundary conditions of the solid (click a segment, or drag a box / lasso over several)",
                 pn.Row(self.bc_find, pn.pane.HTML("<div class='cx-note' style='padding-top:8px'>then set:</div>",
                                                   width=60), self.bc_apply, self.bc_reset),
                 pn.Row(self.bc_pane, pn.Column(self.bc_status, self.bc_yaml, width=330, sizing_mode="fixed")),
                 note("Segments are the curves of the geometry on the surface of the solid: domain edges it touches and "
                      "interfaces with void regions (hatched: no material). Blue is traction-free, red is clamped "
                      "(u = 0). Each picked segment is stored in the input as a point on it "
                      "(<code>solver.boundary.segments</code>), so the choice survives remeshing.")))
        left = pn.Column(
            card("Axial wavenumber / azimuthal order", self.ac_mode, self.ac_q, pn.Row(self.ac_q0, self.ac_q1, self.ac_nq),
                 self.ac_sbs_row, self.ac_q_note),
        )
        right = pn.Column(
            card("Solver", pn.Row(self.ac_modes, self.ac_degree), self.ac_target,
                 note("Domain edges and clamped surfaces are set in <b>Boundaries</b>; unknown counts are in "
                      "<b>Mesh</b>.")),
            card("Output", self.ac_fields, pn.Row(self.ac_nx, self.ac_ny)),
            card("Run", pn.Row(self.ac_run, self.ac_cancel), self.ac_progress, self.ac_status, self.ac_log),
            width=470, sizing_mode="fixed")
        self.tab_ac_run = pn.Row(left, right)
        self.tab_ac_modes = pn.Column(
            card("Results", pn.Row(self.ac_res_select, ac_refresh), self.ac_summary),
            pn.Row(card("Modes (click a row)", self.ac_table),
                   card("Displacement", pn.Row(self.ac_qty, self.ac_arrows, self.ac_flat), self.ac_tiles, self.ac_field,
                        pn.Row(self.ac_save, note("Nodes, triangles and nodal values of u in the solver's own Lagrange "
                                                  "space (exact). Read with <code>capivarax.femfield.load</code>; "
                                                  "format in <code>docs/fem_fields.md</code>.")))))
        self.tab_ac_dispersion = pn.Column(
            card("Acoustic dispersion (click a point to show the mode in Modes)", self.ac_y, self.ac_fig))
        # the acoustic forms write into the input, so the YAML editor always shows what Run solves
        for w in (self.ac_mode, self.ac_q, self.ac_q0, self.ac_q1, self.ac_nq, self.ac_modes, self.ac_degree,
                  self.ac_target, self.ac_fields, self.ac_nx, self.ac_ny, self.ac_pml_on, self.ac_pml_shape,
                  self.ac_pml_d, self.ac_pml_order, self.ac_pml_R, self.ac_pml_kt):
            w.param.watch(self._on_ac_forms, "value")

    def _ac_cylindrical(self) -> bool:
        return P.cylindrical_spec(self.cfg) is not None

    def _ac_visibility(self) -> None:
        single = self.ac_mode.value == "single q"
        cyl = self._ac_cylindrical()
        self.ac_q.visible = single
        for w in (self.ac_q0, self.ac_q1, self.ac_nq):
            w.visible = not single
        self.ac_nq.visible = not single and not cyl
        self.ac_sbs_row.visible = not cyl
        if cyl:
            self.ac_q.name, self.ac_q0.name, self.ac_q1.name = "azimuthal order m", "From m", "To m (step 1)"
            self.ac_q.step = self.ac_q0.step = self.ac_q1.step = 1
            self.ac_modes.name = "Modes per m"
            self.ac_q_note.object = (
                "<div class='cx-note'>Cylindrical coordinates (<b>Structure</b>): give the azimuthal order m, "
                "u ~ exp(i(mφ − Ωt)) with components (u<sub>r</sub>, u<sub>y</sub>, u<sub>φ</sub>); the solver returns "
                "the frequencies Ω/2π. A sweep runs every integer m in the range (<b>Dispersion</b> plots f against "
                "m). Velocities refer to the reference radius R.</div>")
        else:
            self.ac_q.name, self.ac_q0.name, self.ac_q1.name = "q (1/µm)", "From (1/µm)", "To (1/µm)"
            self.ac_q.step = self.ac_q0.step = self.ac_q1.step = 0.1
            self.ac_modes.name = "Modes per q"
            self.ac_q_note.object = (
                "<div class='cx-note'>Elastic modes at fixed axial wavenumber q: displacement u exp(i(qz − Ωt)); the "
                "solver returns the frequencies Ω/2π. Backward Brillouin scattering couples to q = 2β = "
                "4π n<sub>eff</sub>/λ. A sweep over q gives the dispersion curves (<b>Dispersion</b> tab).</div>")
        self.ac_nx.disabled = self.ac_ny.disabled = not self.ac_fields.value
        for w in (self.ac_pml_shape, self.ac_pml_d, self.ac_pml_order, self.ac_pml_R, self.ac_pml_kt):
            w.disabled = not self.ac_pml_on.value
        self.ac_target.name = ("Frequency target (GHz, required with a PML)" if self.ac_pml_on.value
                               else "Frequency target (GHz, blank = lowest)")

    def _ac_set_sbs(self, event=None) -> None:
        if not self.ac_neff.value or not self.ac_wl.value:
            self.ac_status.object = "Enter the optical n_eff and wavelength first (from the **Modes** tab)."
            return
        self.ac_mode.value = "single q"
        self.ac_q.value = round(M.backward_sbs_wavenumber(self.ac_neff.value, self.ac_wl.value), 6)

    def _on_ac_forms(self, event=None) -> None:
        """Acoustic forms (and picked boundaries) -> the input, while it is an acoustic one."""
        if self._syncing or M.physics_of(self.cfg) != "acoustic":
            return
        self._ac_visibility()
        try:
            cfg = self._ac_input()
        except Exception as e:  # noqa: BLE001  (e.g. a blank number while typing)
            self.ac_status.object = f"Input not updated: {e}"
            return
        self._set_cfg(cfg, source="ac_forms")

    def _ac_cfg_to_forms(self, cfg: dict[str, Any]) -> None:
        """An acoustic input -> the acoustic forms (without writing back)."""
        s = cfg.get("solver") or {}
        self._syncing = True
        try:
            qspec = cfg.get("azimuthal_order") if P.cylindrical_spec(cfg) is not None else cfg.get("wavenumber")
            if qspec is not None:
                qs = M.orders_of(qspec)
                if len(qs) == 1:
                    self.ac_mode.value, self.ac_q.value = "single q", qs[0]
                elif qs:
                    self.ac_mode.value = "sweep"
                    self.ac_q0.value, self.ac_q1.value, self.ac_nq.value = qs[0], qs[-1], len(qs)
            self.ac_modes.value = int(s.get("num_modes", 12))
            self.ac_degree.value = int((s.get("element") or {}).get("degree", 2))
            self.ac_target.value = s.get("frequency_target_GHz")
            pml = (cfg.get("geometry") or {}).get("pml") or {}
            self.ac_pml_on.value = bool(pml)
            if pml:
                self.ac_pml_shape.value = str(pml.get("shape", "rectangular")).lower()
                self.ac_pml_d.value = float(pml.get("thickness", 2.0))
                self.ac_pml_order.value = int(pml.get("order", 2))
                r = f"{float(pml.get('reflection', 1e-8)):.0e}".replace("e-0", "e-")
                if r not in self.ac_pml_R.options:
                    self.ac_pml_R.options = [*PML_REFLECTIONS, r]
                self.ac_pml_R.value = r
                kt = pml.get("k_transverse", "auto")
                self.ac_pml_kt.value = None if kt in (None, "auto") else float(kt)
            g = ((cfg.get("output") or {}).get("fields") or {}).get("grid")
            self.ac_fields.value = bool(g)
            if g:
                self.ac_nx.value, self.ac_ny.value = int(g[0]), int(g[1])
        finally:
            self._syncing = False
        if "boundary" in s:
            self._bc_set_spec(s["boundary"])
        self._ac_visibility()

    def _ac_refresh_solids(self, from_cfg: bool = True) -> None:
        try:
            lib = M.library_of(self.cfg, self.workspace)
            from ..elastic import is_solid

            rows = []
            for r in M.region_list(self.cfg):
                mat = r.get("material")
                ok = mat in lib and is_solid(lib[mat])
                rows.append((f"{r.get('name')} ({mat})", "solid" if ok else "void (no density/stiffness)"))
            self.ac_solids.object = kv_html(rows)
            if not any(v == "solid" for _, v in rows):
                self.ac_solids.object += ("<div class='cx-note'>No solid region: the built-in library has no elastic "
                                          "constants yet; add <code>numbat</code> to <code>materials.library</code> "
                                          "(e.g. SiO2_2013_Laude, Si_2016_Smith) or define <code>acoustic:</code> "
                                          "data inline.</div>")
            if from_cfg and M.physics_of(self.cfg) == "acoustic":
                self._ac_cfg_to_forms(self.cfg)
        except Exception as e:  # noqa: BLE001
            self.ac_solids.object = f"<div class='cx-note'>Materials could not be checked: {html.escape(str(e))}</div>"

    def _ac_input(self) -> dict[str, Any]:
        cyl = self._ac_cylindrical()
        if self.ac_mode.value == "single q":
            q: Any = float(self.ac_q.value)
            if cyl:
                q = int(round(q))
        elif cyl:
            a, b = int(round(self.ac_q0.value)), int(round(self.ac_q1.value))
            q = {"start": a, "stop": max(a, b), "step": 1}
        else:
            a, b, n = float(self.ac_q0.value), float(self.ac_q1.value), int(self.ac_nq.value)
            step = (b - a) / (n - 1)
            q = {"start": a, "stop": float(f"{a + (n - 1) * step:.12g}"), "step": float(f"{step:.12g}")}
        grid = (int(self.ac_nx.value), int(self.ac_ny.value)) if self.ac_fields.value else None
        pml = None
        if self.ac_pml_on.value:
            pml = dict(((self.cfg.get("geometry") or {}).get("pml") or {}) if M.physics_of(self.cfg) == "acoustic" else {})
            if pml.get("shape", "rectangular") != self.ac_pml_shape.value:
                for k in ("sides", "center", "inner_radius"):
                    pml.pop(k, None)
            pml.update(shape=self.ac_pml_shape.value, thickness=float(self.ac_pml_d.value or 2.0),
                       order=int(self.ac_pml_order.value), reflection=float(self.ac_pml_R.value))
            if self.ac_pml_kt.value:
                pml["k_transverse"] = float(self.ac_pml_kt.value)
            else:
                pml.pop("k_transverse", None)
        return M.acoustic_input(self.cfg, q, num_modes=int(self.ac_modes.value), degree=int(self.ac_degree.value),
                                key="azimuthal_order" if cyl else "wavenumber",
                                boundary=self._bc_input(), frequency_target_GHz=self.ac_target.value, grid=grid,
                                pml=pml)

    def _ac_start(self, event=None) -> None:
        if self.ac_job and self.ac_job.running:
            return
        if M.physics_of(self.cfg) != "acoustic":
            self.ac_status.object = "Choose **Mechanical** in the sidebar first."
            return
        cfg = self._ac_input()
        problems = M.validate_input(cfg)
        if problems:
            self.ac_status.object = "**Fix the input first:**\n" + "\n".join(f"* {p}" for p in problems)
            return
        try:
            self.ac_job, self.ac_job_dir = M.start_run(self.workspace, cfg)
        except Exception as e:  # noqa: BLE001
            self.ac_status.object = f"**Could not start:** {e}"
            return
        self.ac_run.disabled, self.ac_cancel.disabled = True, False
        self.ac_progress.visible, self.ac_progress.active = True, True
        self.ac_status.object = f"Running in `{os.path.relpath(self.ac_job_dir, self.workspace)}`"
        self._refresh_status()
        self._ac_cb = pn.state.add_periodic_callback(self._ac_poll, period=500)

    def _ac_poll(self) -> None:
        j = self.ac_job
        if j is None:
            return
        rel = os.path.relpath(self.ac_job_dir, self.workspace)
        last = next((ln for ln in reversed(j.log) if ln.startswith("q=")), "")
        self.ac_log.object = "```\n" + "\n".join(j.log[-200:]) + "\n```"
        if j.running:
            self.ac_status.object = f"Running in `{rel}` ({time.time() - j.started:.0f} s) {html.escape(last[:90])}"
            return
        self._ac_cb.stop()
        self.ac_run.disabled, self.ac_cancel.disabled = False, True
        self.ac_progress.visible, self.ac_progress.active = False, False
        res = os.path.join(self.ac_job_dir, "out", "results.json")
        if j.ok and os.path.exists(res):
            self.ac_status.object = (f"Finished in {time.time() - j.started:.0f} s. Results are loaded in **Modes** "
                                     "and **Dispersion**.")
            self._refresh_results_list(select=res)
        else:
            self.ac_status.object = f"**Run failed or was cancelled** (exit code {j.returncode}). Log below."
        self._refresh_status()

    def _load_acoustic(self, path: str) -> None:
        try:
            self.ac_results = M.AcousticResults(path)
        except Exception as e:  # noqa: BLE001
            self.ac_summary.object = f"**Could not load** `{path}`: {e}"
            return
        r = self.ac_results  # the input (and its boundary conditions) is not changed by viewing results
        self.ac_rows = r.rows()
        self.ac_summary.object = r.summary() + f"\n\n`{r.path}`"
        df = pd.DataFrame(self.ac_rows).drop(columns=["field_file", "fem_file", "solve"], errors="ignore")
        self._syncing = True
        try:
            self.ac_table.value = df
            self.ac_table.formatters = {c: NumberFormatter(format=_num_format(c)) for c in df.columns if df[c].dtype.kind == "f"}
            first = 0
            if "frequency_GHz" in df and len(df):  # skip rigid-body (zero-frequency) modes of a free solid
                f = pd.to_numeric(df["frequency_GHz"], errors="coerce").abs()
                moving = np.flatnonzero(f.to_numpy() > 1e-3 * np.nanmax(f.to_numpy()))
                first = int(moving[0]) if len(moving) else 0
            self.ac_table.selection = [first] if len(df) else []
        finally:
            self._syncing = False
        self._ac_plot()
        self._ac_show_mode()

    def _ac_plot(self) -> None:
        sel = self.ac_table.selection[0] if self.ac_table.selection else None
        cyl = bool(self.ac_results and self.ac_results.data.get("coordinates"))
        self.ac_fig.object = P.acoustic_dispersion_figure(self.ac_rows, self.ac_y.value, selected=sel,
                                                          x="azimuthal_order" if cyl else "q_per_um")

    def _ac_click(self, event) -> None:
        pts = (event.new or {}).get("points") or []
        if pts and pts[0].get("customdata"):
            self.ac_table.selection = [int(pts[0]["customdata"][0])]

    def _ac_show_mode(self) -> None:
        if self._syncing or self.ac_results is None or not self.ac_table.selection:
            return
        i = self.ac_table.selection[0]
        row = self.ac_rows[i]
        at = (f"m = {row['azimuthal_order']:g}" if self._ac_cylindrical() and row.get("azimuthal_order") is not None
              else f"q = {row['q_per_um']:g} /µm")
        tl = [("Mode", f"{row['mode']} at {at}"), ("Frequency", f"{row['frequency_GHz']:.6g} GHz"),
              ("Family", row.get("family") or "-")]
        cyl = self._ac_cylindrical()
        for k, lab, fmt in (("azimuthal_order", "azimuthal order", "{:.3f}"), ("phase_velocity_m_per_s", "v_p (m/s)", "{:.1f}"),
                            ("group_velocity_m_per_s", "v_g (m/s)", "{:.1f}"),
                            ("axial_fraction", "axial |u_z|² fraction (along the rotation axis)" if cyl
                             else "axial |u_z|² fraction", "{:.3f}"),
                            ("torsional_fraction", "azimuthal |u_φ|² fraction" if cyl else "torsional |u_θ|² fraction",
                             "{:.3f}"),
                            ("frequency_imag_GHz", "Im frequency (GHz)", "{:.4e}"),
                            ("quality_factor", "quality factor", "{:.4g}"),
                            ("loss_dB_per_cm", "leakage loss (dB/cm)", "{:.4g}"),
                            ("pml_energy_fraction", "energy in the PML", "{:.3f}")):
            if row.get(k) is not None:
                tl.append((lab, fmt.format(row[k])))
        self.ac_tiles.object = tiles_html(tl)
        self._ac_fem_row = self.ac_results.fem_file(row)
        self.ac_save.disabled = self._ac_fem_row is None
        self.ac_save.label = ("Save displacement (FEM triangles, .npz)" if self._ac_fem_row
                              else "No FEM field file for this mode (run again)")
        f = self.ac_results.fields(row)
        v = M.mesh_view(f)
        if f is not None:  # quantities named in the frame of the file (x, y, z or r, phi, z)
            opts = M.displacement_quantities(M.frame_of(f))
            if list(self.ac_qty.options) != opts:
                old = self.ac_qty.value
                self._syncing = True
                try:
                    self.ac_qty.options = opts
                    self.ac_qty.value = old if old in opts else opts[0]
                finally:
                    self._syncing = False
        if f is None:
            self.ac_field.object = None
        elif v is not None:
            z = M.displacement_quantity(v, self.ac_qty.value)
            arrows = P._arrow_segments(f, 6, "u") if self.ac_arrows.value else None
            self.ac_field.object = P.mesh_map_figure(v, z, label=self.ac_qty.value, arrows=arrows,
                                                     flat=bool(self.ac_flat.value), height=520)
        else:
            z = M.displacement_quantity(f, self.ac_qty.value)
            self.ac_field.object = P.image_figure(f, z, label=self.ac_qty.value, arrows=bool(self.ac_arrows.value),
                                                  arrow_keys="u", height=520)
        self._ac_plot()

    # ------------------------------------------------------------------ boundary conditions (segments)
    def _bc_input(self) -> Any:
        spec = B.normalise(self.bc_spec)
        return spec["default"] if set(spec) == {"default"} else spec

    def _bc_set_spec(self, b: Any) -> None:
        try:
            self.bc_spec = B.normalise(b)
        except ValueError as e:
            self.bc_status.object = f"<div class='cx-note'>Boundary input ignored: {html.escape(str(e))}</div>"
            return
        self._syncing = True
        try:
            self.ac_bc.value = self.bc_spec["default"]
            for sd, w in self.bc_sides.items():
                w.value = self.bc_spec.get(sd, "")
        finally:
            self._syncing = False
        self._bc_refresh()

    def _bc_side(self, event) -> None:
        if self._syncing:
            return
        spec = dict(B.normalise(self.bc_spec))
        for sd, w in self.bc_sides.items():
            if w.value:
                spec[sd] = w.value
            else:
                spec.pop(sd, None)
        self.bc_spec = spec
        self._bc_refresh()
        self._on_ac_forms()

    def _bc_default(self, event) -> None:
        if self._syncing:
            return
        self.bc_spec = {**B.normalise(self.bc_spec), "default": event.new}
        self._bc_refresh()
        self._on_ac_forms()

    def _bc_reset(self, event=None) -> None:
        self.bc_spec = {"default": "free"}
        self._syncing = True
        try:
            self.ac_bc.value = "free"
            for w in self.bc_sides.values():
                w.value = ""
        finally:
            self._syncing = False
        self._bc_refresh()
        self._on_ac_forms()

    def _bc_start_mesh(self, event=None) -> None:
        if self.bc_job and self.bc_job.running:
            return
        cfg = M.acoustic_input(self.cfg, 1.0, key="azimuthal_order" if self._ac_cylindrical() else "wavenumber")
        try:
            self.bc_job, self.bc_mesh_path = M.start_mesh(self.workspace, cfg, folder="_bc_mesh")
        except Exception as e:  # noqa: BLE001
            self.bc_status.object = f"<div class='cx-note'>Could not mesh: {html.escape(str(e))}</div>"
            return
        self.bc_find.disabled = True
        self.bc_status.object = "<div class='cx-note'>Meshing the cross-section...</div>"
        self._bc_cb = pn.state.add_periodic_callback(self._bc_poll, period=400)

    def _bc_poll(self) -> None:
        j = self.bc_job
        if j is None or j.running:
            return
        self._bc_cb.stop()
        self.bc_find.disabled = False
        if not j.ok or not os.path.exists(self.bc_mesh_path):
            self.bc_status.object = ("<div class='cx-note'><b>Meshing failed</b><pre>" + html.escape("\n".join(j.log[-15:]))
                                     + "</pre></div>")
            return
        self.bc_load_mesh(M.load_mesh(self.bc_mesh_path))

    def bc_load_mesh(self, m: dict[str, np.ndarray]) -> None:
        """Use mesh arrays (``capivarax mesh`` output with ``edge_xy``/``edge_curve``) for picking."""
        if "edge_xy" not in m:
            self.bc_status.object = "<div class='cx-note'>This mesh file has no boundary curves; mesh again.</div>"
            return
        from ..elastic import is_solid

        mats = dict(zip(m["region_tags"].tolist(), m["region_materials"].tolist()))
        lib = self.lib
        solid_tag = {t: (lib is not None and mt in lib and is_solid(lib[mt])) for t, mt in mats.items()}
        solid = np.array([solid_tag.get(int(t), False) for t in m["cell_tags"]], bool)
        p = m["points"][:, :2]
        self.bc_bbox = (float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))
        diag = float(np.hypot(self.bc_bbox[2] - self.bc_bbox[0], self.bc_bbox[3] - self.bc_bbox[1]))
        ends = B.solid_surface(p, m["triangles"], solid)
        curve = B.match_curves(ends, m["edge_xy"], m["edge_curve"], 1e-7 * diag)
        keep = curve >= 0
        self.bc_mesh, self.bc_solid, self.bc_ends, self.bc_curve = m, solid, ends[keep], curve[keep]
        self._bc_refresh()

    def _bc_refresh(self) -> None:
        spec = B.normalise(self.bc_spec)
        segs = spec.get("segments", [])
        txt = yaml.safe_dump({"boundary": self._bc_input()}, sort_keys=False, default_flow_style=None).strip()
        self.bc_yaml.object = f"Goes into the run input as `solver:`\n```yaml\n{txt}\n```"
        if self.bc_mesh is None:
            return
        try:
            self.bc_rows = B.segment_table(self.bc_ends, self.bc_curve, spec, self.bc_bbox)
        except ValueError as e:
            self.bc_status.object = f"<div class='cx-note cx-bad'>{html.escape(str(e))}</div>"
            return
        nfix = sum(r["condition"] == "fixed" for r in self.bc_rows)
        self.bc_pane.object = P.boundary_figure(self.bc_mesh, self.bc_solid, self.bc_ends, self.bc_rows)
        rows = [("Surface segments", str(len(self.bc_rows))), ("Clamped", str(nfix)),
                ("Free", str(len(self.bc_rows) - nfix)), ("Picked entries", str(len(segs)))]
        self.bc_status.object = kv_html(rows)

    def _bc_apply_to(self, idx: list[int]) -> None:
        if self.bc_mesh is None:
            return
        spec = B.normalise(self.bc_spec)
        for i in sorted(set(idx)):
            if 0 <= i < len(self.bc_rows):
                spec = B.set_segment(spec, self.bc_rows[i]["at"], self.bc_apply.value, self.bc_ends, self.bc_curve,
                                     self.bc_bbox)
        self.bc_spec = spec
        self._bc_refresh()
        self._on_ac_forms()

    def _bc_click(self, event) -> None:
        pts = (event.new or {}).get("points") or []
        idx = [int(p["customdata"][0]) for p in pts if p.get("customdata")]
        if idx:
            self._bc_apply_to(idx[:1])

    def _bc_select(self, event) -> None:
        pts = (event.new or {}).get("points") or []
        idx = [int(p["customdata"][0]) for p in pts if p.get("customdata")]
        if idx:
            self._bc_apply_to(idx)

    # ================================================================== layout
    def view(self) -> pn.template.FastListTemplate:
        self.tabs = pn.Tabs(*self._tab_items(), dynamic=False)
        self._shown_tabs = self._tab_names()
        self.tabs.param.watch(lambda e: self._ml_on_tab(), "active")
        if pn.state.curdoc is not None and pn.state.curdoc.session_context is not None:
            self._start_watch()  # per browser session; stopped by Panel when the session ends
        from .. import __version__

        solver = pn.Column(pn.pane.HTML("<div class='cx-side'><h4 style='margin-top:4px'>Solver</h4></div>"), self.physics,
                           note("Optical: electromagnetic modes (E, H) at a wavelength. Mechanical: elastic "
                                "(acoustic) modes at an axial wavenumber; regions without elastic data are void. "
                                "Switching converts the input: geometry and materials are kept, and each solver's "
                                "settings come back when you switch back."))
        return pn.template.FastListTemplate(
            title=f"capivarax {__version__}", main=[self.tabs], sidebar=[solver, self.status], sidebar_width=290,
            accent=ACCENT, header_background=NAVY, theme_toggle=False, main_layout=None, raw_css=[RAW_CSS])


def create_app(workspace: str | None = None, watch: bool | None = None, poll_s: float | None = None,
               lock_folder: bool | None = None):
    """The app for one browser session.  Unset arguments come from ``CAPIVARAX_WORKSPACE``,
    ``CAPIVARAX_WATCH`` (0 = off), ``CAPIVARAX_POLL`` (seconds) and ``CAPIVARAX_LOCK_FOLDER`` (1 = on)."""
    env = os.environ
    if watch is None:
        watch = env.get("CAPIVARAX_WATCH", "1").strip().lower() not in ("0", "false", "no", "off")
    if poll_s is None:
        poll_s = float(env.get("CAPIVARAX_POLL", "1.5"))
    if lock_folder is None:
        lock_folder = env.get("CAPIVARAX_LOCK_FOLDER", "0").strip().lower() in ("1", "true", "yes", "on")
    return App(workspace or env.get("CAPIVARAX_WORKSPACE", "."), watch=watch, poll_s=poll_s,
               lock_folder=lock_folder).view()


def serve(workspace: str = ".", port: int = 5006, address: str = "localhost",
          allow_websocket_origin: list[str] | None = None, show: bool = True, watch: bool = True,
          poll_s: float = 1.5, lock_folder: bool = False) -> None:
    workspace = os.path.abspath(workspace)
    if poll_s <= 0:
        raise ValueError("--poll must be positive")
    origins = allow_websocket_origin or [f"localhost:{port}", f"127.0.0.1:{port}"]
    if address not in ("localhost", "127.0.0.1") and not allow_websocket_origin:
        print(f"Serving on {address}:{port}. Browsers on other machines need "
              f"--allow-websocket-origin <host>:{port} (the host name they use).")
    print(f"capivarax UI: http://{'localhost' if address in ('0.0.0.0', 'localhost') else address}:{port}  "
          f"(workspace {workspace}); Ctrl+C to stop")
    pn.serve({"/": lambda: create_app(workspace, watch=watch, poll_s=poll_s, lock_folder=lock_folder)}, port=port, address=address, websocket_origin=origins, show=show,
             title="capivarax")


if __name__.startswith("bokeh"):  # ``panel serve .../ui/app.py``
    create_app().servable()
