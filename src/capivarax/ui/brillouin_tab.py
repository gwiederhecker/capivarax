"""The Brillouin tab of the browser UI: pump/Stokes choice, run, gain spectrum, per-component overlaps
and integrand maps (``physics: brillouin``, :mod:`capivarax.brillouin`).

A mixin of :class:`capivarax.ui.app.App`; like the rest of the UI it holds no physics: it writes a
``physics: brillouin`` input, runs ``capivarax run`` in a subprocess and reads ``results.json`` and the
``fem_*.npz`` files.
"""

from __future__ import annotations

import html
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import panel as pn
from bokeh.models.widgets.tables import NumberFormatter

from . import model as M
from . import plots as P


class BrillouinTab:
    br_job: M.Job | None = None
    br_job_dir: str | None = None
    br_results: M.BrillouinResults | None = None
    br_rows: list[dict[str, Any]] = []
    br_pv_job: M.Job | None = None
    br_pv_dir: str | None = None
    br_preview: M.Results | None = None
    br_preview_key: str | None = None

    def _build_brillouin(self) -> None:
        from .app import card, note

        self.br_scatter = pn.widgets.RadioButtonGroup(options={"Backward": "backward", "Forward": "forward"},
                                                      value="backward", button_type="primary", button_style="outline")
        self.br_pump = pn.widgets.IntInput(name="Pump mode", value=0, start=0, end=99, width=110)
        self.br_stokes = pn.widgets.IntInput(name="Stokes mode", value=0, start=0, end=99, width=110)
        self.br_nopt = pn.widgets.IntInput(name="Optical modes", value=4, start=1, end=100, width=110)
        self.br_wl = pn.widgets.FloatInput(name="λ (µm)", value=1.55, step=0.01, start=1e-3, width=100)
        self.br_nac = pn.widgets.IntInput(name="Acoustic modes", value=60, start=1, end=2000, width=120)
        self.br_deg = pn.widgets.IntSlider(name="Degree (Lagrange)", start=1, end=4, value=2, width=150)
        self.br_target = pn.widgets.FloatInput(name="Frequency target (GHz, blank = lowest)", value=None, step=0.5,
                                               width=230)
        self.br_qm = pn.widgets.FloatInput(name="Mechanical Q_m", value=1000.0, start=1.0, step=100, width=130)
        self.br_f0 = pn.widgets.FloatInput(name="Spectrum from (GHz)", value=None, step=0.5, width=140)
        self.br_f1 = pn.widgets.FloatInput(name="to (GHz, blank = auto)", value=None, step=0.5, width=160)
        self.br_maps = pn.widgets.Checkbox(name="Save integrand maps for the significant modes (FEM .npz)", value=True)
        self.br_q_note = note("")
        for w in (self.br_scatter, self.br_pump, self.br_stokes, self.br_wl):
            w.param.watch(lambda e: self._br_q_estimate(), "value")
        for w in (self.br_pump, self.br_stokes):
            w.param.watch(lambda e: self._br_mark_gallery(), "value")
        for w in (self.br_wl, self.br_nopt):
            w.param.watch(lambda e: self._br_preview_stale(), "value")
        # step 1: solve the optical modes alone, to see which index is which mode
        self.br_pv_run = pn.widgets.Button(name="1. Solve optical modes", button_type="primary", width=190, height=40)
        self.br_pv_run.on_click(self._br_preview_start)
        self.br_pv_cancel = pn.widgets.Button(name="Cancel", button_type="danger", button_style="outline", width=100,
                                              height=40, disabled=True)
        self.br_pv_cancel.on_click(lambda e: self.br_pv_job and self.br_pv_job.cancel())
        self.br_pv_qty = pn.widgets.Select(name="Show", options={"|E|²": "E2", "S_z": "Sz", "|E_x|": "abs(Ex)",
                                                                 "|E_y|": "abs(Ey)", "|E_z|": "abs(Ez)"},
                                           value="E2", width=110)
        self.br_pv_qty.param.watch(lambda e: self._br_show_gallery(), "value")
        self.br_pv_status = note("Solve the optical modes first to see which index is which mode, then pick the "
                                 "pump and Stokes modes below their profiles (or type the indices above).")
        self.br_pv_progress = pn.indicators.Progress(value=-1, max=100, active=False, bar_color="primary", height=10,
                                                     visible=False)
        self.br_gallery = pn.FlexBox(sizing_mode="stretch_width")
        self._br_cards: list[dict[str, Any]] = []
        self.br_run = pn.widgets.Button(name="2. Run Brillouin gain", button_type="success", width=190, height=40)
        self.br_run.on_click(self._br_start)
        self.br_cancel = pn.widgets.Button(name="Cancel", button_type="danger", button_style="outline", width=100,
                                           height=40, disabled=True)
        self.br_cancel.on_click(lambda e: self.br_job and self.br_job.cancel())
        self.br_status = pn.pane.Markdown("Idle.")
        self.br_progress = pn.indicators.Progress(value=-1, max=100, active=False, bar_color="primary", height=10,
                                                  visible=False)
        self.br_log = pn.pane.Markdown("", styles={"font-size": "0.82em", "overflow-y": "auto"}, height=200)
        setup = card(
            "Pump, Stokes and acoustic modes",
            note("Optical modes are numbered by decreasing n_eff at the pump wavelength (as in <b>Modes</b>). "
                 "Pump and Stokes may be the same mode. <b>Backward</b>: the Stokes wave travels along −z and its "
                 "backward field is used; q = β_p + |β_s|. <b>Forward</b>: q = β_p − β_s. The acoustic modes at that q "
                 "are solved on the solid cells of the same mesh (regions without elastic data are void, free "
                 "surface; the clamped edges of <b>Boundaries</b> in Mechanical mode apply), and the gain of each is "
                 "computed from the photoelastic, roto-optic and moving-boundary overlaps."),
            pn.Row(self.br_scatter),
            pn.Row(self.br_nopt, self.br_wl, self.br_pump, self.br_stokes),
            self.br_q_note,
            pn.Row(self.br_nac, self.br_deg, self.br_target),
            pn.Row(self.br_qm, self.br_f0, self.br_f1),
            self.br_maps,
            pn.Row(self.br_run, self.br_cancel), self.br_progress, self.br_status,
            width=620)
        gallery = card(
            "Optical modes at the pump wavelength",
            pn.Row(self.br_pv_run, self.br_pv_cancel, self.br_pv_qty), self.br_pv_progress, self.br_pv_status,
            self.br_gallery, sizing_mode="stretch_width")
        logc = card("Log", self.br_log, width=520)

        self.br_res_select = pn.widgets.Select(name="Brillouin results in the workspace (newest first)", options={},
                                               width=560)
        self.br_res_select.param.watch(lambda e: e.new and not self._syncing and self._load_brillouin(e.new), "value")
        br_refresh = pn.widgets.Button(name="Refresh", width=90, align="end")
        br_refresh.on_click(lambda e: self._refresh_results_list())
        self.br_summary = pn.pane.Markdown("No Brillouin results loaded.")
        self.br_tiles = pn.pane.HTML("")
        self.br_opt_table = pn.widgets.Tabulator(pd.DataFrame(), height=150, show_index=False, disabled=True,
                                                 pagination=None, layout="fit_data_table")
        self.br_logy = pn.widgets.Checkbox(name="log scale", value=True, align="end")
        self.br_qm_view = pn.widgets.FloatInput(name="Q_m for the plot", value=None, start=1.0, step=100, width=140)
        for w in (self.br_logy, self.br_qm_view):
            w.param.watch(lambda e: self._br_plot(), "value")
        self.br_fig = pn.pane.Plotly(height=420)
        self.br_fig.param.watch(self._br_click, "click_data")
        self.br_table = pn.widgets.Tabulator(pd.DataFrame(), height=280, show_index=False, disabled=True,
                                             selectable=1, pagination=None, layout="fit_data_table")
        self.br_table.param.watch(lambda e: self._br_show_mode(), "selection")
        self.br_comp_fig = pn.pane.Plotly(height=380)
        self.br_qty = pn.widgets.Select(name="Map", options=M.overlap_quantities(), value="f_pe (sum)", width=170)
        self.br_part = pn.widgets.Select(name="Part", options=["real", "imag", "abs"], value="real", width=90)
        for w in (self.br_qty, self.br_part):
            w.param.watch(lambda e: self._br_show_map(), "value")
        self.br_map = pn.pane.Plotly(height=520)
        self.br_map_note = note("")
        self.br_save = pn.widgets.FileDownload(callback=self._br_download, filename="fem_overlap.npz", embed=False,
                                               label="Save integrand maps (FEM triangles, .npz)",
                                               button_type="primary", width=300, disabled=True)
        results = card(
            "Results",
            pn.Row(self.br_res_select, br_refresh), self.br_summary, self.br_tiles,
            pn.pane.Markdown("**Optical modes** (pump and Stokes marked)"), self.br_opt_table,
            pn.Row(self.br_logy, self.br_qm_view), self.br_fig,
            note("Click a marker or a row to see that acoustic mode's overlap components and maps. Overlaps are "
                 "∫f dA = Q / (max|u| √(P_p P_s)) in mN/(W m) (APL Photonics 4, 071101, Eq. 9); G/Q_m = 2ω |∫f|² / "
                 "(m_eff Ω²). The phase of each acoustic mode makes the moving-boundary overlap real positive."),
            self.br_table, sizing_mode="stretch_width")
        detail = card(
            "Selected acoustic mode",
            self.br_comp_fig,
            note("Components: PE/RO (i j) = E_s,i* δε_ij E_p,j with δε = −ε (p:S) ε (photoelastic) and W ε − ε W "
                 "(roto-optic); MB (a b) in the interface frame n (outward from the first medium), t = z × n, z, "
                 "with F = (D_n/ε0, E_t, E_z). They add up to the totals in the table."),
            pn.Row(self.br_qty, self.br_part, self.br_save), self.br_map_note, self.br_map,
            sizing_mode="stretch_width")
        self.tab_brillouin = pn.Column(pn.Row(setup, logc), gallery, results, detail, sizing_mode="stretch_width")

    # ------------------------------------------------------------------ input
    def _br_cfg_to_forms(self, cfg: dict[str, Any]) -> None:
        """A ``physics: brillouin`` input shown in the forms."""
        if not M.is_brillouin(cfg):
            wl = M.wavelengths_of(cfg) if M.physics_of(cfg) == "optical" else []
            if wl:
                self.br_wl.value = float(wl[0])
            return
        b = cfg.get("brillouin") or {}
        a = cfg.get("acoustic_solver") or {}
        self.br_scatter.value = str(b.get("scattering", "backward"))
        self.br_pump.value = int(b.get("pump_mode", 0))
        self.br_stokes.value = int(b.get("stokes_mode", 0))
        self.br_qm.value = float(b.get("mechanical_q", 1000.0))
        sp = b.get("spectrum") or {}
        self.br_f0.value, self.br_f1.value = sp.get("start_GHz"), sp.get("stop_GHz")
        self.br_maps.value = str(b.get("maps", "significant")).lower() not in ("none", "false")
        self.br_nac.value = int(a.get("num_modes", 60))
        self.br_deg.value = int((a.get("element") or {}).get("degree", 2))
        self.br_target.value = a.get("frequency_target_GHz")
        self.br_nopt.value = int((cfg.get("solver") or {}).get("num_modes", 4))
        wl = M.wavelengths_of(cfg)
        if wl:
            self.br_wl.value = float(wl[0])

    def _br_input(self) -> dict[str, Any]:
        cfg = self.cfg
        if M.is_brillouin(cfg):
            boundary = (cfg.get("acoustic_solver") or {}).get("boundary", "free")
        elif M.physics_of(cfg) == "acoustic":
            boundary = self._bc_input()
        else:
            boundary = ((self._saved_settings.get("acoustic") or {}).get("solver") or {}).get("boundary", "free")
        return M.brillouin_input(
            cfg, self._saved_settings.get("optical"), scattering=self.br_scatter.value,
            pump_mode=int(self.br_pump.value), stokes_mode=int(self.br_stokes.value),
            optical_modes=int(self.br_nopt.value), wavelength=float(self.br_wl.value or 1.55),
            acoustic_modes=int(self.br_nac.value), degree=int(self.br_deg.value), boundary=boundary,
            frequency_target_GHz=self.br_target.value, mechanical_q=float(self.br_qm.value or 1000.0),
            spectrum=(self.br_f0.value, self.br_f1.value), maps=bool(self.br_maps.value))

    def _br_q_estimate(self) -> None:
        """q from the optical results shown in Modes, when they are at the chosen wavelength."""
        txt = "q = β_p ± β_s is computed after the optical solve."
        try:
            for r, where in ((self.br_preview if self._br_preview_current() else None, "the optical modes below"),
                             (getattr(self, "results", None), "the optical results in <b>Modes</b>")):
                if r is None:
                    continue
                found = False
                for s in r.solves:
                    wl = s.get("wavelength_um")
                    if wl is None or abs(wl - float(self.br_wl.value or 0)) > 1e-9:
                        continue
                    n = [m["neff"][0] for m in s.get("modes", [])]
                    i, j = int(self.br_pump.value), int(self.br_stokes.value)
                    if max(i, j) < len(n):
                        k0 = 2 * np.pi / wl
                        q = k0 * (n[i] + n[j] if self.br_scatter.value == "backward" else n[i] - n[j])
                        txt = (f"From {where} at {wl:g} µm: n_p = {n[i]:.6f}, "
                               f"n_s = {n[j]:.6f}, so q ≈ {q:.5g} /µm (recomputed by the run).")
                        found = True
                    break
                if found:
                    break
        except Exception:  # noqa: BLE001
            pass
        self.br_q_note.object = f"<div class='cx-note'>{txt}</div>"

    # ------------------------------------------------------------------ optical preview
    def _br_preview_current(self) -> bool:
        """The preview was solved with the optical settings the Brillouin run would use now."""
        if self.br_preview is None or self.br_preview_key is None:
            return False
        try:
            return M.preview_key(self._br_input()) == self.br_preview_key
        except Exception:  # noqa: BLE001
            return False

    def _br_preview_stale(self) -> None:
        if self.br_preview is not None and not self._br_preview_current():
            self.br_pv_status.object = ("<div class='cx-note'><b>The optical settings changed since these modes were "
                                        "solved</b>; solve them again so the indices match the Brillouin run.</div>")

    def _br_preview_start(self, event=None) -> None:
        if self.br_pv_job and self.br_pv_job.running:
            return
        bcfg = self._br_input()
        cfg = M.brillouin_preview_input(bcfg)
        problems = M.validate_input(cfg)
        if problems:
            self.br_pv_status.object = ("<div class='cx-note'><b>Fix the input first:</b> "
                                        + html.escape("; ".join(problems)) + "</div>")
            return
        try:
            self.br_pv_job, self.br_pv_dir = M.start_run(self.workspace, cfg)
        except Exception as e:  # noqa: BLE001
            self.br_pv_status.object = f"<div class='cx-note'><b>Could not start:</b> {html.escape(str(e))}</div>"
            return
        self._br_pv_key_running = M.preview_key(bcfg)
        self.br_pv_run.disabled, self.br_pv_cancel.disabled = True, False
        self.br_pv_progress.visible, self.br_pv_progress.active = True, True
        self.br_pv_status.object = (f"<div class='cx-note'>Solving {cfg['solver']['num_modes']} optical modes at "
                                    f"{cfg['wavelength']:g} µm…</div>")
        self._br_pv_cb = pn.state.add_periodic_callback(self._br_preview_poll, period=500)

    def _br_preview_poll(self) -> None:
        j = self.br_pv_job
        if j is None:
            return
        self.br_log.object = "```\n" + "\n".join(j.log[-200:]) + "\n```"
        if j.running:
            self.br_pv_status.object = (f"<div class='cx-note'>Solving the optical modes "
                                        f"({time.time() - j.started:.0f} s)…</div>")
            return
        self._br_pv_cb.stop()
        self.br_pv_run.disabled, self.br_pv_cancel.disabled = False, True
        self.br_pv_progress.visible, self.br_pv_progress.active = False, False
        res = os.path.join(self.br_pv_dir, "out", "results.json")
        if not (j.ok and os.path.exists(res)):
            self.br_pv_status.object = (f"<div class='cx-note'><b>The optical solve failed or was cancelled</b> "
                                        f"(exit code {j.returncode}). Log on the right.</div>")
            return
        self._br_load_preview(res, self._br_pv_key_running)
        self._refresh_results_list()

    def _br_load_preview(self, path: str, key: str | None = None) -> None:
        """Show the optical modes of ``path`` (an optical results.json) as the pump/Stokes choice."""
        try:
            r = M.Results(path)
        except Exception as e:  # noqa: BLE001
            self.br_pv_status.object = f"<div class='cx-note'>Could not load the modes: {html.escape(str(e))}</div>"
            return
        self.br_preview, self.br_preview_key = r, key
        n = len(r.solves[0].get("modes", [])) if r.solves else 0
        if n:
            for w in (self.br_pump, self.br_stokes):
                w.end = max(n - 1, 0)
                if w.value > n - 1:
                    w.value = 0
        self.br_pv_status.object = (f"<div class='cx-note'>{n} optical modes, numbered as in the Brillouin run "
                                    f"(decreasing n_eff). Pick the pump and Stokes modes; the same mode may be "
                                    f"both. These modes are also in the <b>Modes</b> tab.</div>")
        self._br_show_gallery()
        self._br_q_estimate()

    def _br_show_gallery(self) -> None:
        r = self.br_preview
        if r is None or not r.solves:
            self.br_gallery.objects = []
            self._br_cards = []
            return
        from .expr import evaluate

        modes = r.solves[0].get("modes", [])
        cards = []
        for i, md in enumerate(modes):
            idx = int(md.get("index", i))
            neff = md.get("neff")
            neff = neff[0] if isinstance(neff, (list, tuple)) else neff
            te = M._real(md.get("te_fraction"))
            aeff = M._real(md.get("effective_area_um2"))
            info = f"<b>Mode {idx}</b> · n_eff = {neff:.6f}" if isinstance(neff, (int, float)) else f"<b>Mode {idx}</b>"
            extra = []
            if te is not None:
                extra.append(f"TE fraction {te:.2f}")
            if aeff is not None:
                extra.append(f"A_eff {aeff:.3g} µm²")
            title = pn.pane.HTML(f"<div style='font-size:0.85em'>{info}<br>{' · '.join(extra)}</div>",
                                 margin=(2, 4))
            fig = None
            try:
                v = r.point_view(0, i)
                if v is not None:
                    z = np.real(evaluate(self.br_pv_qty.value, v)).astype(float)
                    fig = P.mesh_map_figure(v, z, label="", normalise=True, outlines=True,
                                            window=self._br_preview_window(v, z), height=220)
                    fig.update_layout(margin=dict(l=2, r=2, t=2, b=2), showlegend=False, width=250)
                    fig.update_traces(showscale=False, selector=dict(type="mesh3d"))
            except Exception as e:  # noqa: BLE001
                title.object += f"<div class='cx-note'>{html.escape(str(e))}</div>"
            plot = pn.pane.Plotly(fig, height=220, width=250, config={"displayModeBar": False}) if fig else \
                pn.pane.HTML("<div class='cx-note'>No field saved.</div>", height=40)
            bp = pn.widgets.Button(name="Pump", width=80, button_type="primary", button_style="outline")
            bs = pn.widgets.Button(name="Stokes", width=80, button_type="warning", button_style="outline")
            bp.on_click(lambda e, k=idx: setattr(self.br_pump, "value", k))
            bs.on_click(lambda e, k=idx: setattr(self.br_stokes, "value", k))
            cards.append({"index": idx, "pump": bp, "stokes": bs,
                          "box": pn.Column(title, plot, pn.Row(bp, bs), width=262, margin=(0, 8, 8, 0),
                                           styles={"border": "1px solid #d0d7de", "border-radius": "6px"})})
        self._br_cards = cards
        self.br_gallery.objects = [c["box"] for c in cards]
        self._br_mark_gallery()

    @staticmethod
    def _br_preview_window(v: dict[str, np.ndarray], z: np.ndarray) -> tuple | None:
        """Zoom on where the mode is (|value| above 1 % of its maximum), with a margin."""
        x, y = np.asarray(v["x"]), np.asarray(v["y"])
        a = np.abs(np.asarray(z))
        on = np.isfinite(a) & (a > 1e-2 * np.nanmax(a)) if np.nanmax(a) > 0 else None
        if on is None or not on.any():
            return None
        x0, x1, y0, y1 = x[on].min(), x[on].max(), y[on].min(), y[on].max()
        pad = 0.35 * max(x1 - x0, y1 - y0)
        return (x0 - pad, x1 + pad, y0 - pad, y1 + pad)

    def _br_mark_gallery(self) -> None:
        for c in getattr(self, "_br_cards", []):
            ip, is_ = c["index"] == self.br_pump.value, c["index"] == self.br_stokes.value
            c["pump"].button_style = "solid" if ip else "outline"
            c["stokes"].button_style = "solid" if is_ else "outline"
            c["box"].styles = {"border": "2px solid #0d6efd" if (ip or is_) else "1px solid #d0d7de",
                               "border-radius": "6px"}

    # ------------------------------------------------------------------ run
    def _br_start(self, event=None) -> None:
        if self.br_job and self.br_job.running:
            return
        cfg = self._br_input()
        problems = M.validate_input(cfg)
        if problems:
            self.br_status.object = "**Fix the input first:**\n" + "\n".join(f"* {p}" for p in problems)
            return
        try:
            self.br_job, self.br_job_dir = M.start_run(self.workspace, cfg)
        except Exception as e:  # noqa: BLE001
            self.br_status.object = f"**Could not start:** {e}"
            return
        self.br_run.disabled, self.br_cancel.disabled = True, False
        self.br_progress.visible, self.br_progress.active = True, True
        self.br_status.object = f"Running in `{os.path.relpath(self.br_job_dir, self.workspace)}`"
        self._br_cb = pn.state.add_periodic_callback(self._br_poll, period=500)

    def _br_poll(self) -> None:
        j = self.br_job
        if j is None:
            return
        rel = os.path.relpath(self.br_job_dir, self.workspace)
        self.br_log.object = "```\n" + "\n".join(j.log[-200:]) + "\n```"
        if j.running:
            self.br_status.object = f"Running in `{rel}` ({time.time() - j.started:.0f} s)"
            return
        self._br_cb.stop()
        self.br_run.disabled, self.br_cancel.disabled = False, True
        self.br_progress.visible, self.br_progress.active = False, False
        res = os.path.join(self.br_job_dir, "out", "results.json")
        if j.ok and os.path.exists(res):
            self.br_status.object = f"Finished in {time.time() - j.started:.0f} s. Results below."
            self._refresh_results_list(select=res)
        else:
            self.br_status.object = f"**Run failed or was cancelled** (exit code {j.returncode}). Log on the right."

    # ------------------------------------------------------------------ results
    def _refresh_br_results_list(self, opts: dict[str, str], select: str | None = None) -> None:
        self._syncing = True
        try:
            self.br_res_select.options = opts
        finally:
            self._syncing = False
        if not select and opts and self.br_res_select.value not in opts.values():
            select = next(iter(opts.values()))
        if select:
            self._syncing = True
            try:
                self.br_res_select.value = select
            finally:
                self._syncing = False
            if self.br_results is None or self.br_results.path != os.path.abspath(select):
                self._load_brillouin(select)

    def _load_brillouin(self, path: str) -> None:
        from .app import _num_format, tiles_html

        try:
            self.br_results = M.BrillouinResults(path)
        except Exception as e:  # noqa: BLE001
            self.br_summary.object = f"**Could not load** `{path}`: {e}"
            return
        r = self.br_results
        self.br_rows = r.rows()
        self.br_summary.object = r.summary() + f"\n\n`{r.path}`"
        b = r.data.get("brillouin") or {}
        opt = r.data.get("optical") or {}
        st = b.get("strongest_mode") or {}
        tl = [("Scattering", b.get("scattering", "-")),
              ("Pump n_eff", f"{opt.get('pump', {}).get('neff', float('nan')):.6f}"),
              ("Stokes n_eff", f"{opt.get('stokes', {}).get('neff', float('nan')):+.6f}"),
              ("Acoustic q", f"{b.get('wavenumber_per_um', float('nan')):.5g} /µm"),
              ("Q_m", f"{b.get('mechanical_q', float('nan')):g}")]
        if st:
            tl += [("Strongest mode", f"{st['acoustic_mode']} at {st['frequency_GHz']:.5f} GHz"),
                   ("Peak gain", f"{st['gain_peak_per_W_per_m']:.4g} 1/(W m)")]
        self.br_tiles.object = tiles_html(tl)
        od = pd.DataFrame(r.optical_rows())
        self.br_opt_table.value = od
        self.br_opt_table.formatters = {c: NumberFormatter(format=_num_format(c)) for c in od.columns
                                        if od[c].dtype.kind == "f"}
        df = pd.DataFrame(self.br_rows)
        for c in ("G_over_Qm_per_W_per_m", "G_peak_per_W_per_m", "m_eff_kg_per_m"):
            if c in df:  # numbro has no exponent format: keep 4 significant digits, shown as plain text
                df[c] = [float(f"{v:.4g}") if v is not None else None for v in df[c]]
        self._syncing = True
        try:
            self.br_table.value = df
            fm: dict[str, Any] = {c: {"type": "plaintext"} for c in ("G_over_Qm_per_W_per_m", "G_peak_per_W_per_m",
                                                                    "m_eff_kg_per_m")}
            fm.update({c: NumberFormatter(format="0.0000") for c in df.columns if c.endswith("mN_per_W_per_m")})
            fm["frequency_GHz"] = NumberFormatter(format="0.00000")
            self.br_table.formatters = {c: f for c, f in fm.items() if c in df.columns}
            best = int(np.argmax(df["G_over_Qm_per_W_per_m"].to_numpy())) if len(df) else None
            self.br_table.selection = [best] if best is not None else []
        finally:
            self._syncing = False
        self._br_plot()
        self._br_show_mode()

    def _br_plot(self) -> None:
        r = self.br_results
        if r is None:
            return
        sel = self.br_table.selection[0] if self.br_table.selection else None
        qm = self.br_qm_view.value
        f, G = r.spectrum(q_m=qm) if qm else r.spectrum()
        rows = self.br_rows
        if qm:
            rows = [{**row, "G_peak_per_W_per_m": row["G_over_Qm_per_W_per_m"] * qm} for row in rows]
        self.br_fig.object = P.gain_spectrum_figure(f, G, rows, selected=sel, log=bool(self.br_logy.value))

    def _br_click(self, event) -> None:
        pts = (event.new or {}).get("points") or []
        if pts and pts[0].get("customdata"):
            self.br_table.selection = [int(pts[0]["customdata"][0])]

    def _br_show_mode(self) -> None:
        if self._syncing or self.br_results is None or not self.br_table.selection:
            return
        i = self.br_table.selection[0]
        row = self.br_rows[i]
        self.br_comp_fig.object = P.overlap_components_figure(
            self.br_results.components(i), title=f"acoustic mode {row['mode']}, {row['frequency_GHz']:.5f} GHz "
                                                 f"({row['family']}), G/Q_m = {row['G_over_Qm_per_W_per_m']:.3g} 1/(W m)")
        self._br_show_map()
        self._br_plot()

    def _br_show_map(self) -> None:
        r = self.br_results
        if r is None or not self.br_table.selection:
            return
        i = self.br_table.selection[0]
        fn = r.overlap_file(i)
        self.br_save.disabled = fn is None
        if fn is None:
            self.br_map.object = None
            self.br_map_note.object = ("<div class='cx-note'>No integrand maps for this mode (maps are saved for the "
                                       "modes with at least 1e-3 of the strongest gain; run with maps: all for "
                                       "every mode).</div>")
            return
        try:
            v = getattr(self, "_br_view", None)
            if v is None or self._br_view_file != fn:
                v = self._br_view = M.fem_view(fn)
                self._br_view_file = fn
            z = M.overlap_quantity(v, self.br_qty.value, self.br_part.value)
        except Exception as e:  # noqa: BLE001
            self.br_map_note.object = f"<div class='cx-note'>Could not draw the map: {html.escape(str(e))}</div>"
            return
        unit = "1/µm per µm of peak displacement" if self.br_qty.value.startswith("deps") else "N/(W m µm²)"
        self.br_map_note.object = (f"<div class='cx-note'>{html.escape(self.br_qty.value)} ({self.br_part.value} part), "
                                   f"{unit}. The f maps integrate over the cross-section to the bars above.</div>")
        # zoom on the solid (where the volume integrands live), with a margin
        x, y = np.asarray(v["x"]), np.asarray(v["y"])
        f_all = sum(np.abs(np.asarray(v[k])) for k in v if str(k).startswith("f_pe_"))
        on = f_all > 1e-6 * (f_all.max() or 1.0)
        window = None
        if on.any():
            x0, x1, y0, y1 = x[on].min(), x[on].max(), y[on].min(), y[on].max()
            pad = 0.25 * max(x1 - x0, y1 - y0)
            window = (x0 - pad, x1 + pad, y0 - pad, y1 + pad)
        self.br_map.object = P.mesh_map_figure(v, z, label=self.br_qty.value, symmetric=self.br_part.value != "abs",
                                               window=window, height=520)

    def _br_download(self):
        r = self.br_results
        if r is None or not self.br_table.selection:
            return None
        fn = r.overlap_file(self.br_table.selection[0])
        return open(fn, "rb") if fn else None
