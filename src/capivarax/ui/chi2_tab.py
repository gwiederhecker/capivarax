"""The chi2 tab of the browser UI: broadband dispersion, process and mode choice, d_iJ contributions,
integrand maps and phase matching (``physics: chi2``, :mod:`capivarax.chi2`).

A mixin of :class:`capivarax.ui.app.App`; it holds no physics: it writes a ``physics: chi2`` input, runs
``capivarax run`` in a subprocess and shows ``results.json`` and the ``fem_*.npz`` files.  Data handling and
figures are in :mod:`capivarax.ui.chi2_view`.
"""

from __future__ import annotations

import html
import os
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
import panel as pn
from bokeh.models.widgets.tables import NumberFormatter

from . import chi2_view as V
from . import model as M
from . import plots as P


class Chi2Tab:
    ch_job: M.Job | None = None
    ch_job_dir: str | None = None
    ch_results: V.Chi2Results | None = None  # the couplings shown
    ch_disp: V.Chi2Results | None = None  # the dispersion shown (may be another run of the same structure)
    ch_row: int | None = None  # coupling shown
    _ch_cards: list[dict[str, Any]] = []

    def _build_chi2(self) -> None:
        from .app import card, note

        self.ch_process = pn.widgets.RadioButtonGroup(options=V.PROCESS_NAMES, value="shg", button_type="primary",
                                                      button_style="outline")
        self.ch_wl = pn.widgets.FloatInput(name=V.WAVE_LABELS["shg"][0], value=1.55, step=0.01, start=1e-3, width=150)
        self.ch_sig = pn.widgets.FloatInput(name="Signal λ (µm)", value=None, step=0.01, start=1e-3, width=150, visible=False)
        self.ch_nm = pn.widgets.IntInput(name="Modes per wavelength", value=6, start=1, end=60, width=150)
        self.ch_waves_note = note("")
        self.ch_a = pn.widgets.FloatInput(name="Band from (µm, blank = auto)", value=None, step=0.05, width=190)
        self.ch_b = pn.widgets.FloatInput(name="to (µm, blank = auto)", value=None, step=0.05, width=160)
        self.ch_np = pn.widgets.IntInput(name="Wavelengths", value=21, start=5, end=400, width=110)
        self.ch_run_d = pn.widgets.Button(name="1. Solve dispersion", button_type="primary", width=190, height=40)
        self.ch_run_o = pn.widgets.Button(name="2. Compute overlaps", button_type="success", width=190, height=40)
        self.ch_cancel = pn.widgets.Button(name="Cancel", button_type="danger", button_style="outline", width=90, height=40,
                                           disabled=True)
        self.ch_run_d.on_click(lambda e: self._ch_start(True))
        self.ch_run_o.on_click(lambda e: self._ch_start(False))
        self.ch_cancel.on_click(lambda e: self.ch_job and self.ch_job.cancel())
        self.ch_status = pn.pane.Markdown("Idle.")
        self.ch_progress = pn.indicators.Progress(value=-1, max=100, active=False, bar_color="primary", height=10, visible=False)
        self.ch_log = pn.pane.Markdown("", styles={"font-size": "0.82em", "overflow-y": "auto"}, height=230)
        self.ch_process.param.watch(self._ch_process_changed, "value")
        for w in (self.ch_wl, self.ch_sig):
            w.param.watch(lambda e: self._ch_waves_changed(), "value")
        setup = card(
            "Process and wavelengths",
            note("ω₃ = ω₁ + ω₂. <b>1. Solve dispersion</b> solves every mode over the band that holds all the waves, links "
                 "them into branches, and computes the overlaps at the wavelengths below. After changing the process or a "
                 "wavelength, <b>2. Compute overlaps</b> solves only the new wavelengths and keeps the dispersion."),
            self.ch_process, pn.Row(self.ch_wl, self.ch_sig, self.ch_nm), self.ch_waves_note,
            pn.Row(self.ch_a, self.ch_b, self.ch_np), pn.Row(self.ch_run_d, self.ch_run_o, self.ch_cancel),
            self.ch_progress, self.ch_status, width=620)
        logc = card("Log", self.ch_log, width=480)

        self.ch_y = pn.widgets.Select(name="Plot", options={"n_eff": "neff", "group index": "group_index", "β₂ (ps²/km)": "beta2_ps2_per_km",
                                                            "D (ps/(nm km))": "D_ps_per_nm_km", "A_eff (µm²)": "effective_area_um2",
                                                            "TE fraction": "te_fraction"}, value="neff", width=150)
        self.ch_x = pn.widgets.Select(name="against", options={"wavelength": "wavelength_um", "frequency": "frequency_THz"},
                                      value="wavelength_um", width=130)
        self.ch_box = pn.widgets.Checkbox(name="hide modes that reach the domain edge", value=True, align="end")
        for w in (self.ch_y, self.ch_x, self.ch_box):
            w.param.watch(lambda e: self._ch_plot_dispersion(), "value")
        self.ch_dfig = pn.pane.Plotly(visible=False, height=460, sizing_mode="stretch_width")
        self.ch_dfig.param.watch(self._ch_dispersion_click, "click_data")
        self.ch_prof_note = note("Click a point of a curve to see that mode.")
        self.ch_prof = pn.pane.Plotly(visible=False, height=380, width=420)
        disp = card("Dispersion", pn.Row(self.ch_y, self.ch_x, self.ch_box),
                    pn.Row(self.ch_dfig, pn.Column(self.ch_prof_note, self.ch_prof, width=430), sizing_mode="stretch_width"),
                    sizing_mode="stretch_width")

        self.ch_qty = pn.widgets.Select(name="Show", options={"|E|²": "E2", "|E_x|": "abs(Ex)", "|E_y|": "abs(Ey)",
                                                              "|E_z|": "abs(Ez)", "S_z": "Sz"}, value="E2", width=110)
        self.ch_qty.param.watch(lambda e: self._ch_show_gallery(), "value")
        self.ch_gallery = pn.Column(sizing_mode="stretch_width")
        gallery = card("Modes of every wave: pick one per wave", self.ch_qty, self.ch_gallery, sizing_mode="stretch_width")

        self.ch_res_select = pn.widgets.Select(name="chi2 results in the workspace (newest first)", options={}, width=560)
        self.ch_res_select.param.watch(lambda e: e.new and not self._syncing and self._load_chi2(e.new), "value")
        refresh = pn.widgets.Button(name="Refresh", width=90, align="end")
        refresh.on_click(lambda e: self._refresh_results_list())
        self.ch_summary = pn.pane.Markdown("No chi2 results loaded.")
        self.ch_L = pn.widgets.FloatInput(name="Length (mm)", value=10.0, start=1e-4, step=1, width=110)
        self.ch_period = pn.widgets.FloatInput(name="Poling period (µm, blank = matched)", value=None, step=0.01, width=230)
        self.ch_order = pn.widgets.IntInput(name="QPM order", value=1, start=1, end=15, width=100)
        self.ch_duty = pn.widgets.FloatInput(name="Duty cycle", value=0.5, start=0.01, end=0.99, step=0.05, width=100)
        for w in (self.ch_L, self.ch_period, self.ch_order, self.ch_duty):
            w.param.watch(lambda e: self._ch_live(), "value")
        self.ch_tiles = pn.pane.HTML("")
        self.ch_fixed = pn.widgets.Checkbox(name="only combinations with the picked input modes", value=False)
        self.ch_fixed.param.watch(lambda e: self._ch_fill_table(), "value")
        self.ch_table = pn.widgets.Tabulator(pd.DataFrame(), height=260, show_index=False, disabled=True, selectable=1,
                                             pagination=None, layout="fit_data_table",
                                             formatters={c: NumberFormatter(format="0.0000") for c in
                                                         ("QPM period (µm)", "Δβ (1/µm)", "|sum|/sum| |")})
        self.ch_table.param.watch(lambda e: self._ch_table_pick(), "selection")
        results = card(
            "Couplings", pn.Row(self.ch_res_select, refresh), self.ch_summary,
            pn.Row(self.ch_L, self.ch_period, self.ch_order, self.ch_duty), self.ch_tiles, self.ch_fixed, self.ch_table,
            note("κ: P_gen = κ² P_a P_b L² phase matched in a uniform crystal (SPDC: parametric gain κ√P_p). η QPM includes the "
                 "grating factor (2/πm) sin(πmD). |sum|/sum| | is 1 when all contributions add in phase."),
            sizing_mode="stretch_width")

        self.ch_frame = pn.widgets.RadioButtonGroup(options={"Crystal axes": "crystal", "Lab axes": "lab"}, value="crystal",
                                                    button_type="primary", button_style="outline", width=220)
        self.ch_frame.param.watch(lambda e: self._ch_show_components(), "value")
        self.ch_comp = pn.pane.Plotly(visible=False, height=360, sizing_mode="stretch_width")
        self.ch_map_qty = pn.widgets.Select(name="Integrand", options={"total": "total"}, value="total", width=230)
        self.ch_part = pn.widgets.Select(name="Part", options=["real", "imag", "abs"], value="real", width=90)
        for w in (self.ch_map_qty, self.ch_part):
            w.param.watch(lambda e: self._ch_show_map(), "value")
        self.ch_save = pn.widgets.FileDownload(callback=self._ch_download, filename="fem_chi2_overlap.npz", embed=False,
                                               label="Save integrand maps (FEM triangles, .npz)", button_type="primary",
                                               width=300, disabled=True, align="end")
        self.ch_map_note = note("")
        self.ch_map = pn.pane.Plotly(visible=False, height=460, sizing_mode="stretch_width")
        self.ch_tune_note = note("")
        self.ch_tune = pn.pane.Plotly(visible=False, height=460, sizing_mode="stretch_width")
        detail = card(
            "Selected combination: contributions of the d components", self.ch_frame, self.ch_comp,
            note("d<sub>iJ</sub>: i is the axis of the highest-frequency field E₃*, J the pair E₁E₂. In crystal axes "
                 "the bars belong to the tabulated constants; in lab axes to the rotated tensor. Both add up to κ."),
            pn.Row(self.ch_map_qty, self.ch_part, self.ch_save), self.ch_map_note, self.ch_map, sizing_mode="stretch_width")
        tune = card("Phase matching", self.ch_tune_note, self.ch_tune, sizing_mode="stretch_width")
        for p in (self.ch_dfig, self.ch_prof, self.ch_comp, self.ch_map, self.ch_tune):  # no empty axes
            p.param.watch(lambda e, p=p: setattr(p, "visible", e.new is not None), "object")
        self.tab_chi2 = pn.Column(pn.Row(setup, logc), disp, gallery, results, detail, tune, sizing_mode="stretch_width")
        self._ch_waves_changed()

    # ------------------------------------------------------------------ input
    def _ch_cfg_to_forms(self, cfg: dict[str, Any]) -> None:
        if not V.is_chi2(cfg):
            wl = M.wavelengths_of(cfg) if M.physics_of(cfg) == "optical" else []
            if wl and self.ch_results is None:
                self.ch_wl.value = float(wl[0])
            return
        c = cfg.get("chi2") or {}
        self.ch_process.value = str(c.get("process", "shg")).lower()
        wl = M.wavelengths_of(cfg)
        if wl:
            self.ch_wl.value = float(wl[0])
        self.ch_sig.value = c.get("signal_wavelength_um")
        self.ch_nm.value = int((cfg.get("solver") or {}).get("num_modes", 4))
        d = c.get("dispersion") if isinstance(c.get("dispersion"), dict) else {}
        self.ch_a.value, self.ch_b.value, self.ch_np.value = d.get("start_um"), d.get("stop_um"), int(d.get("points", 21))
        self._ch_qpm_forms(c)

    def _ch_qpm_forms(self, c: dict[str, Any]) -> None:
        q = c.get("qpm") or {}
        self.ch_L.value = float(c.get("length_mm") or 10.0)
        self.ch_period.value = q.get("period_um")
        self.ch_order.value, self.ch_duty.value = int(q.get("order") or 1), float(q.get("duty") or 0.5)

    def _ch_input(self, dispersion: bool) -> dict[str, Any]:
        d: dict[str, Any] | bool = False
        if dispersion:
            d = {"points": int(self.ch_np.value)}
            d.update({k: float(w.value) for k, w in (("start_um", self.ch_a), ("stop_um", self.ch_b)) if w.value})
        return V.chi2_input(self.cfg, self._saved_settings.get("optical"), process=self.ch_process.value,
                            wavelength=float(self.ch_wl.value or 1.55), signal=self.ch_sig.value,
                            num_modes=int(self.ch_nm.value), dispersion=d, length_mm=float(self.ch_L.value or 10.0), qpm=self._ch_qpm())

    def _ch_qpm(self) -> dict[str, Any]:
        return {"order": int(self.ch_order.value or 1), "duty": float(self.ch_duty.value or 0.5), "period_um": self.ch_period.value or None}

    def _ch_waves(self) -> list[tuple[str, float]]:
        from ..chi2 import ROLES, process_waves

        p = self.ch_process.value
        w = process_waves(p, float(self.ch_wl.value), self.ch_sig.value if V.WAVE_LABELS[p][1] else None)
        return [(V.ROLE_NAMES[r], x) for r, x in zip(ROLES[p], w) if r != "fundamental_b"]

    def _ch_process_changed(self, event) -> None:
        """Another process: keep the same three waves (an SHG pair at 1.55 µm becomes a 0.775 µm SPDC pump)."""
        from ..chi2 import process_waves

        try:
            w = process_waves(event.old, float(self.ch_wl.value), self.ch_sig.value if V.WAVE_LABELS[event.old][1] else None)
        except Exception:  # noqa: BLE001
            w = None
        if w:
            a, b = {"shg": (2 * w[2], None), "sfg": (w[0], w[1])}.get(event.new, (w[2], w[0]))
            if event.new == "spdc" and abs(b - 2 * a) < 1e-9 * a:
                b = None  # degenerate
            self.ch_wl.value, self.ch_sig.value = float(f"{a:.9g}"), None if b is None else float(f"{b:.9g}")
        self._ch_waves_changed()

    def _ch_waves_changed(self) -> None:
        a, b = V.WAVE_LABELS[self.ch_process.value]
        self.ch_wl.name = a
        self.ch_sig.visible = b is not None
        if b:
            self.ch_sig.name, self.ch_sig.placeholder = b, "degenerate" if self.ch_process.value == "spdc" else ""
        try:
            txt = " · ".join(f"{n} {x:.6g} µm" for n, x in self._ch_waves())
        except Exception as e:  # noqa: BLE001
            txt = html.escape(str(e))
        self.ch_waves_note.object = f"<div class='cx-note'>{txt}</div>"
        self._ch_plot_dispersion()

    # ------------------------------------------------------------------ run
    def _ch_start(self, dispersion: bool) -> None:
        if self.ch_job and self.ch_job.running:
            return
        cfg = self._ch_input(dispersion)
        problems = M.validate_input(cfg)
        try:
            self._ch_waves()
        except Exception as e:  # noqa: BLE001
            problems.append(str(e))
        try:
            if not V.nonlinear_regions(cfg, M.library_of(cfg, self.workspace)):
                problems.append("no region has a second-order tensor: use LiNbO3 or KTP, or give a material nonlinear.d_pm_per_V")
        except Exception as e:  # noqa: BLE001
            problems.append(str(e))
        if problems:
            self.ch_status.object = "**Fix the input first:**\n" + "\n".join(f"* {p}" for p in problems)
            return
        try:
            self.ch_job, self.ch_job_dir = M.start_run(self.workspace, cfg)
        except Exception as e:  # noqa: BLE001
            self.ch_status.object = f"**Could not start:** {e}"
            return
        self._ch_busy(True)
        self._ch_cb = pn.state.add_periodic_callback(self._ch_poll, period=500)

    def _ch_busy(self, on: bool) -> None:
        self.ch_run_d.disabled = self.ch_run_o.disabled = on
        self.ch_cancel.disabled = not on
        self.ch_progress.visible = self.ch_progress.active = on

    def _ch_poll(self) -> None:
        j = self.ch_job
        if j is None:
            return
        self.ch_log.object = "```\n" + "\n".join(j.log[-200:]) + "\n```"
        if j.running:
            self.ch_status.object = f"Running in `{os.path.relpath(self.ch_job_dir, self.workspace)}` ({time.time() - j.started:.0f} s)"
            return
        self._ch_cb.stop()
        self._ch_busy(False)
        res = os.path.join(self.ch_job_dir, "out", "results.json")
        if j.ok and os.path.exists(res):
            self.ch_status.object = f"Finished in {time.time() - j.started:.0f} s. Results below."
            self._refresh_results_list(select=res)
        else:
            self.ch_status.object = f"**Run failed or was cancelled** (exit code {j.returncode}). Log on the right."

    # ------------------------------------------------------------------ results
    def _refresh_ch_results_list(self, opts: dict[str, str], select: str | None = None) -> None:
        if not select and opts and self.ch_res_select.value not in opts.values():
            select = next(iter(opts.values()))
        self._syncing = True
        try:
            self.ch_res_select.options = opts
            if select:
                self.ch_res_select.value = select
        finally:
            self._syncing = False
        if select and (self.ch_results is None or self.ch_results.path != os.path.abspath(select)):
            self._load_chi2(select)

    def _load_chi2(self, path: str) -> None:
        try:
            r = V.Chi2Results(path)
        except Exception as e:  # noqa: BLE001
            self.ch_summary.object = f"**Could not load** `{path}`: {e}"
            return
        self.ch_results = r
        if r.branches:
            self.ch_disp = r
        elif self.ch_disp is None or self.ch_disp.key != r.key:
            self.ch_disp = self._ch_find_dispersion(r)
        # forms follow the results, so the plots, the waves and the grating describe the same run
        wl = r.c["wavelengths_um"]
        self.ch_process.value = r.process
        self.ch_wl.value = wl[0] if r.process in ("shg", "sfg") else wl[2]
        sig = {"shg": None, "sfg": wl[1]}.get(r.process, wl[0])
        self.ch_sig.value = None if r.process == "spdc" and abs(sig - 2 * wl[2]) < 1e-9 * sig else sig
        self.ch_row = None
        self._ch_qpm_forms(r.c)
        self.ch_summary.object = r.summary() + f"\n\n`{r.path}`"
        self.ch_prof.object = None
        self._ch_show_gallery()
        self._ch_select(r.default() if r.couplings else None)

    def _ch_find_dispersion(self, r: V.Chi2Results) -> V.Chi2Results | None:
        """The newest dispersion of the same structure among the listed results."""
        for p in self.ch_res_select.options.values():
            try:
                d = V.Chi2Results(p)
            except Exception:  # noqa: BLE001
                continue
            if d.branches and d.key == r.key:
                return d
        return None

    def _ch_select(self, i: int | None) -> None:
        """Show coupling ``i`` everywhere."""
        r = self.ch_results
        if r is None or i is None:
            return
        self.ch_row = i
        self._ch_view = None
        self._ch_mark_gallery()
        c = V.complex_dict(r.couplings[i]["crystal_components"])
        l = V.complex_dict(r.couplings[i]["lab_components"])
        top = max((abs(v) for v in c.values()), default=0.0)
        opts = {"total": "total"}
        for pre, d, lab in (("f_", c, "crystal"), ("fl_", l, "lab")):
            for k in sorted(d, key=lambda k: -abs(d[k])):
                if abs(d[k]) > 1e-6 * top:
                    opts[f"{k} ({lab}): {d[k].real:.3g}"] = pre + k
        self._syncing = True
        try:
            self.ch_map_qty.options = opts
            self.ch_map_qty.value = "total"
        finally:
            self._syncing = False
        self._ch_show_components()
        self._ch_show_map()
        self._ch_live()

    def _ch_fill_table(self) -> None:
        r = self.ch_results
        if r is None or not r.couplings or self.ch_row is None:
            return
        cur = r.couplings[self.ch_row]["modes"]
        keep = list(range(len(r.couplings)))
        if self.ch_fixed.value:
            inputs = {"dfg": (0, 2), "spdc": (2,)}.get(r.process, (0, 1))
            keep = [i for i in keep if all(r.couplings[i]["modes"][k] == cur[k] for k in inputs)]
        keep.sort(key=lambda i: -r.couplings[i]["kappa_per_sqrtW_cm"])
        rows = r.rows(keep)
        from ..chi2 import qpm_numbers

        for row, i in zip(rows, keep):  # live grating settings
            c = r.couplings[i]
            q = qpm_numbers(c["kappa_per_sqrtW_cm"], c["delta_beta_per_um"], self._ch_qpm(), float(self.ch_L.value or 10))
            row["η QPM (%/W/cm²)"], row["QPM period (µm)"] = q["eta_qpm_percent_per_W_cm2"], q["qpm_period_um"]
        df = pd.DataFrame(rows)
        for c in ("kappa (1/√W/cm)", "η QPM (%/W/cm²)", "A_eff (µm²)"):
            df[c] = [f"{v:.4g}" for v in df[c]]
        self._ch_keep = keep
        self._syncing = True
        try:
            self.ch_table.value = df
            self.ch_table.selection = [keep.index(self.ch_row)] if self.ch_row in keep else []
        finally:
            self._syncing = False

    def _ch_table_pick(self) -> None:
        if self._syncing or not self.ch_table.selection:
            return
        i = self._ch_keep[self.ch_table.selection[0]]
        if i != self.ch_row:
            self._ch_select(i)

    # ------------------------------------------------------------------ dispersion
    def _ch_plot_dispersion(self) -> None:
        d = self.ch_disp
        if d is None or not hasattr(self, "ch_dfig"):
            return
        try:
            waves = self._ch_waves()
        except Exception:  # noqa: BLE001
            waves = []
        self.ch_dfig.object = V.branch_figure(d, self.ch_y.value, self.ch_x.value, waves,
                                              [b for b in getattr(self, "_ch_branches", []) if b is not None], self.ch_box.value)

    def _ch_dispersion_click(self, event) -> None:
        pts = (event.new or {}).get("points") or []
        cd = pts[0].get("customdata") if pts else None
        if not cd or self.ch_disp is None:
            return
        b, k = int(cd[0]), int(cd[1])
        t = self.ch_disp.branches[b]["table"]
        self.ch_prof_note.object = (f"<div class='cx-note'><b>Branch {b}</b> at {t['wavelength_um'][k]:.5g} µm (mode {t['mode_index'][k]}): "
                                    f"n_eff = {t['neff'][k]:.6f}, n_g = {t['group_index'][k]:.4f}, TE fraction {t['te_fraction'][k]:.2f}, "
                                    f"A_eff = {t['effective_area_um2'][k]:.3g} µm²</div>")
        self.ch_prof.object = self._ch_profile(self.ch_disp, t["fem_file"][k], 420, 380)

    def _ch_profile(self, res: V.Chi2Results, fn: str | None, width: int, height: int):
        from .expr import evaluate

        v = res.view(fn)
        if v is None:
            return None
        q = self.ch_qty.value if np.any(v["Hx"]) else self.ch_qty.value.replace("Sz", "E2")  # sweep files hold E only
        z = np.real(evaluate(q, v)).astype(float)
        fig = P.mesh_map_figure(v, z, label="", normalise=True, outlines=True, window=self._br_preview_window(v, z), height=height)
        fig.update_layout(margin=dict(l=2, r=2, t=2, b=2), showlegend=False, width=width)
        fig.update_traces(showscale=False, selector=dict(type="mesh3d"))
        return fig

    def _ch_thumbnail(self, res: V.Chi2Results, fn: str | None) -> bytes | None:
        """A gallery picture as PNG: browsers keep only about 16 WebGL plots alive, and three waves
        with six modes each already pass that."""
        from .expr import evaluate

        v = res.view(fn)
        if v is None:
            return None
        z = np.real(evaluate(self.ch_qty.value, v)).astype(float)
        return V.thumbnail(v, z, self._br_preview_window(v, z))

    # ------------------------------------------------------------------ gallery
    def _ch_show_gallery(self) -> None:
        r = self.ch_results
        self._ch_cards = []
        if r is None:
            self.ch_gallery.objects = []
            return
        rows = []
        for w in r.unique_waves():
            k = [x["role"] for x in r.waves].index(w["role"])
            boxes = []
            for md in w["modes"]:
                i = md["index"]
                info = (f"<b>Mode {i}</b> · n_eff = {md['neff'][0]:.6f}<br>TE {md['te_fraction']:.2f} · "
                        f"A_eff {md['effective_area_um2']:.3g} µm²" + (" · <i>reaches the edge</i>" if md["edge_power_fraction"] > 0.01 else ""))
                try:
                    png = self._ch_thumbnail(r, md.get("fem_file"))
                except Exception as e:  # noqa: BLE001
                    png, info = None, info + f"<br>{html.escape(str(e))}"
                plot = pn.pane.PNG(png, width=206, height=150, margin=(2, 6)) if png else \
                    pn.pane.HTML("<div class='cx-note'>No field saved.</div>", height=40)
                bt = []
                for slot in ([0, 1] if r.process == "shg" and k == 0 else [k]):
                    name = {(True, 0): "Photon a", (True, 1): "Photon b"}.get((r.process == "shg" and k == 0, slot), "Pick")
                    bn = pn.widgets.Button(name=name, width=88 if name != "Pick" else 80, button_type="primary", button_style="outline")
                    bn.on_click(lambda e, s=slot, m=i: self._ch_pick(s, m))
                    bt.append((slot, bn))
                box = pn.Column(pn.pane.HTML(f"<div style='font-size:0.82em'>{info}</div>", margin=(2, 4)), plot,
                                pn.Row(*[b for _, b in bt]), width=222, margin=(0, 8, 8, 0))
                self._ch_cards.append({"mode": i, "buttons": bt, "box": box})
                boxes.append(box)
            rows += [pn.pane.Markdown(f"**{V.ROLE_NAMES[w['role']]}**, {w['wavelength_um']:.6g} µm"),
                     pn.FlexBox(*boxes, sizing_mode="stretch_width")]
        self.ch_gallery.objects = rows

    def _ch_pick(self, slot: int, mode: int) -> None:
        r = self.ch_results
        if r is None or self.ch_row is None:
            return
        cur = list(getattr(self, "_ch_modes", r.couplings[self.ch_row]["modes"]))
        cur[slot] = mode
        i = r.find(cur)
        if i is None:
            self.ch_status.object = "That combination is not in these results (computed with `couplings: selected`)."
            return
        self._ch_modes = cur  # keeps which SHG photon is a and b
        self._ch_select(i)

    def _ch_mark_gallery(self) -> None:
        r = self.ch_results
        cur = r.couplings[self.ch_row]["modes"]
        mine = getattr(self, "_ch_modes", None)
        if mine is None or r.find(mine) != self.ch_row:
            mine = self._ch_modes = list(cur)
        for c in self._ch_cards:
            on = False
            for slot, b in c["buttons"]:
                hit = mine[slot] == c["mode"]
                b.button_style = "solid" if hit else "outline"
                on = on or hit
            c["box"].styles = {"border": "2px solid #0d6efd" if on else "1px solid #d0d7de", "border-radius": "6px"}

    # ------------------------------------------------------------------ the selected combination
    def _ch_live(self) -> None:
        """Everything that depends on length and grating: tiles, table, phase-matching curve."""
        from ..chi2 import qpm_numbers
        from .app import tiles_html

        r = self.ch_results
        if r is None or self.ch_row is None:
            return
        c = r.couplings[self.ch_row]
        L = float(self.ch_L.value or 10)
        q = qpm_numbers(c["kappa_per_sqrtW_cm"], c["delta_beta_per_um"], self._ch_qpm(), L)
        t, ids, msg = V.tuning(r, self.ch_disp, self.ch_row, L, self.ch_period.value or None, int(self.ch_order.value or 1),
                               float(self.ch_duty.value or 0.5))
        tl = [("Modes", " + ".join(str(m) for m in c["modes"][:2]) + (" → " if r.process in ("shg", "sfg") else " ← ") + str(c["modes"][2])),
              ("κ (1/(√W cm))", f"{c['kappa_per_sqrtW_cm']:.4g}"), ("η, uniform crystal (%/(W cm²))", f"{c['eta_percent_per_W_cm2']:.4g}"),
              ("η with QPM (%/(W cm²))", f"{q['eta_qpm_percent_per_W_cm2']:.4g}"), ("QPM period (µm)", f"{q['qpm_period_um']:.4f}"),
              ("A_eff (µm²)", f"{c['effective_area_um2']:.3g}")]
        gv = c.get("group_velocity_mismatch_fs_per_mm") or [None]
        if gv[0] is not None:
            tl.append(("Group delay 3 − 1 (fs/mm)", f"{gv[0]:.4g}"))
        if r.process == "spdc":
            if t is not None:
                tl.append(("Pairs/(s mW), whole band", f"{t['pairs_per_s_mW']:.3g}"))
        else:
            tl.append((f"Conversion over {L:g} mm (%/W)", f"{q['conversion_percent_per_W']:.4g}"))
        self.ch_tiles.object = tiles_html(tl)
        self._ch_branches = ids
        self._ch_plot_dispersion()
        self._ch_fill_table()
        self.ch_tune.object = V.tuning_figure(t) if t is not None else None
        axis = {"shg": "the fundamental", "sfg": "λ₁ at fixed λ₂"}.get(r.process, "the signal at fixed pump")
        self.ch_tune_note.object = "<div class='cx-note'>" + (html.escape(msg) if msg else (
            f"Along {axis}, branches {', '.join(str(b) for b in ids)}. Top: period that matches the modes (dashed: the grating). "
            "Bottom: response of that grating over the length, with the overlap of the nominal wavelengths.")) + "</div>"

    def _ch_show_components(self) -> None:
        r = self.ch_results
        if r is None or self.ch_row is None:
            return
        f = self.ch_frame.value
        reg = r.c["regions"]
        d = reg[0][f"d_{f}_pm_per_V"] if len(reg) == 1 or all(x[f"d_{f}_pm_per_V"] == reg[0][f"d_{f}_pm_per_V"] for x in reg) else None
        self.ch_comp.object = V.components_figure(r.components(self.ch_row, f), d, frame=f)

    def _ch_show_map(self) -> None:
        r = self.ch_results
        if self._syncing or r is None or self.ch_row is None:
            return
        try:
            if getattr(self, "_ch_view", None) is None:
                maps = r.maps(self.ch_row)
                self.ch_save.disabled = maps is None
                if maps is None:
                    self.ch_map.object = None
                    self.ch_map_note.object = "<div class='cx-note'>No fields were saved with this run.</div>"
                    return
                self._ch_maps = maps
                fd, tmp = tempfile.mkstemp(suffix=".npz")
                os.close(fd)
                try:
                    np.savez(tmp, **maps)
                    self._ch_view = M.fem_view(tmp)
                finally:
                    os.unlink(tmp)
            v = self._ch_view
            tot = sum(np.asarray(v[f"f_d{i}{j}"]) for i in range(1, 4) for j in range(1, 7))
            q = self.ch_map_qty.value
            z = tot if q == "total" else np.asarray(v[q])
        except Exception as e:  # noqa: BLE001
            self.ch_map_note.object = f"<div class='cx-note'>Could not draw the map: {html.escape(str(e))}</div>"
            return
        z = {"real": np.real, "imag": np.imag, "abs": np.abs}[self.ch_part.value](z)
        self.ch_map_note.object = ("<div class='cx-note'>1/(√W cm µm²). Integrated over the cross-section each map gives its bar above; "
                                   "red and blue areas cancel.</div>")
        self.ch_map.object = P.mesh_map_figure(v, z, label="integrand", symmetric=self.ch_part.value != "abs",
                                               window=self._br_preview_window(v, np.abs(tot)), height=460)

    def _ch_download(self):
        import io

        if getattr(self, "_ch_maps", None) is None:
            return None
        buf = io.BytesIO()
        np.savez_compressed(buf, **self._ch_maps)
        buf.seek(0)
        return buf
