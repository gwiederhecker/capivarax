"""Panel application: structure, materials and orientation, mesh, run and sweep, modes, dispersion.

Launch with ``capivarax ui [--workspace DIR]``.  For a server deployment either
``capivarax ui --address 0.0.0.0 --allow-websocket-origin host:port --no-browser`` or
``panel serve path/to/capivarax/ui/app.py`` with ``CAPIVARAX_WORKSPACE`` set.

Everything heavy runs in a subprocess through the ``capivarax`` CLI, so the server stays
responsive, a run can be cancelled, and a run from the UI is exactly a run from the shell
(its ``input.yaml`` is kept in the run directory).
"""

from __future__ import annotations

import copy
import io
import json
import os
from typing import Any

import numpy as np
import pandas as pd
import panel as pn
import yaml
from bokeh.models.widgets.tables import NumberFormatter

from ..rotations import orientation_matrix
from . import model as M
from . import plots as P

# Columns with a fixed width but content-driven height are intended; silence Bokeh's W-1005 about them.
from bokeh.core.validation import silence  # noqa: E402
from bokeh.core.validation.warnings import FIXED_SIZING_MODE  # noqa: E402

silence(FIXED_SIZING_MODE, True)

pn.extension("plotly", "tabulator", "codeeditor", sizing_mode="stretch_width")

def _num_format(col: str) -> str:
    if col in ("neff", "group_index"):
        return "0.0000000"
    if col in ("wavelength_um", "frequency_THz"):
        return "0.000000"
    if col in ("neff_imag", "loss_dB_per_cm", "residual", "beta2_ps2_per_km", "D_ps_per_nm_km", "beta3_ps3_per_km",
               "beta4_ps4_per_km", "gamma_per_W_per_m"):
        return "0.000e+0"
    return "0.0000"


FIELD_PARTS = {"|E|^2": None, "|E|": None, "|Et|": None, "Sz": None}
SPACINGS = {"uniform in wavelength": "wavelength", "uniform in frequency": "frequency"}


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


class App:
    def __init__(self, workspace: str = "."):
        self.workspace = os.path.abspath(workspace)
        os.makedirs(self.workspace, exist_ok=True)
        self.cfg: dict[str, Any] = M.parse_input(M.DEFAULT_INPUT)
        self.lib = None
        self.results: M.Results | None = None
        self.job: M.Job | None = None
        self.job_dir: str | None = None
        self.mesh_job: M.Job | None = None
        self.mesh_path: str | None = None
        self._syncing = False
        self.examples = _examples(self.workspace)
        self._build_structure()
        self._build_orientation()
        self._build_mesh()
        self._build_run()
        self._build_modes()
        self._build_dispersion()
        self._set_cfg(self.cfg, source="init")
        self._refresh_results_list()

    # ================================================================== state sync
    def _set_cfg(self, cfg: dict[str, Any], source: str) -> None:
        """Make ``cfg`` the current input and refresh every view that depends on it."""
        self.cfg = cfg
        self._syncing = True
        try:
            if source != "editor":
                self.editor.value = M.dump_input(cfg)
            if source != "forms":
                self._cfg_to_forms(cfg)
            if source != "mesh":
                g = cfg.get("geometry", {}).get("mesh", {}) or {}
                self.mesh_size.value = float(g.get("size", 0.1))
                self.mesh_order.value = int(g.get("order", 1))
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
        self.messages.object = ("**Input problems**\n\n" + "\n".join(f"* {p}" for p in problems)) if problems else "Input is valid."
        self.messages.alert_type = "warning" if problems else "success"
        self._refresh_geometry()
        self._refresh_region_table()
        names = [r["name"] for r in M.region_list(cfg)]
        cur = self.or_region.value
        self.or_region.options = names
        if cur in names:
            self.or_region.value = cur
        elif names:
            self.or_region.value = next((r["name"] for r in M.region_list(cfg) if r.get("orientation")), names[-1])
        self._refresh_orientation()
        self.sweep_preview.object = self._sweep_text(cfg)

    # ================================================================== 1 structure
    def _build_structure(self) -> None:
        self.editor = pn.widgets.CodeEditor(value="", language="yaml", theme="chrome", height=620,
                                            sizing_mode="stretch_width")
        self.editor.param.watch(self._on_editor, "value")
        self.file_in = pn.widgets.FileInput(accept=".yaml,.yml,.json", multiple=False, width=260)
        self.file_in.param.watch(self._on_file, "value")
        self.example = pn.widgets.Select(name="Example", options=list(self.examples), width=260)
        load_ex = pn.widgets.Button(name="Load example", button_type="primary", button_style="outline", width=120)
        load_ex.on_click(lambda e: self._load_text(self.examples[self.example.value]))
        self.download = pn.widgets.FileDownload(callback=self._download_input, filename="input.yaml",
                                                label="Save input (YAML)", button_type="primary", width=200)
        self.messages = pn.pane.Alert("", alert_type="success")
        self.geom_pane = pn.pane.Plotly(height=520)
        self.region_table = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, height=230, layout="fit_data_stretch",
                                                 selectable=1)
        self.region_table.on_edit(self._on_region_edit)
        self.region_table.param.watch(self._on_region_select, "selection")
        help_md = pn.pane.Markdown(
            "Edit the input on the left (same YAML as `capivarax run`). The forms in the other tabs write into it. "
            "In the table, *material*, *mesh_size* and *edge_mesh_size* are editable; orientation is set in "
            "**Materials & orientation**. Later regions override earlier ones where they overlap.",
            styles={"font-size": "0.9em"})
        self.tab_structure = pn.Row(
            pn.Column(pn.Row(self.file_in, self.download), pn.Row(self.example, load_ex), self.editor, width=560,
                      sizing_mode="fixed"),
            pn.Column(self.messages, self.geom_pane, help_md, self.region_table),
        )

    def _on_editor(self, event) -> None:
        if self._syncing:
            return
        try:
            cfg = M.parse_input(event.new)
        except Exception as e:  # noqa: BLE001
            self.messages.object = f"**YAML error**: {e}"
            self.messages.alert_type = "danger"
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

    def _download_input(self):
        name = M._SAFE.sub("_", str(self.cfg.get("name") or "input")).strip("_") or "input"
        self.download.filename = f"{name}.yaml"
        return io.StringIO(M.dump_input(self.cfg))

    def _refresh_geometry(self) -> None:
        try:
            self.geom_pane.object = P.geometry_figure(self.cfg, highlight=self.or_region.value if hasattr(self, "or_region") else None)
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
        name = self.region_table.value.iloc[event.new[0]]["name"]
        self.or_region.value = name

    # ================================================================== 2 materials & orientation
    def _build_orientation(self) -> None:
        self.or_region = pn.widgets.Select(name="Region", options=[], width=220)
        self.or_material = pn.widgets.Select(name="Material", options=[], width=220)
        self.or_preset = pn.widgets.Select(name="Base orientation", options=["identity"], width=220)
        self.or_axis = pn.widgets.RadioButtonGroup(name="then rotate about lab axis", options=["x", "y", "z"], value="y",
                                                   button_type="primary", button_style="outline", width=150)
        self.or_angle = pn.widgets.FloatSlider(name="by angle (deg, right-hand rule)", start=-180, end=180, step=0.5,
                                               value=0.0, width=320)
        self.or_custom = pn.widgets.TextAreaInput(
            name="Or any orientation spec (YAML: named, euler, axis_angle, lab_axes, crystal_axes, matrix, numbat, sequence)",
            height=110, placeholder="{euler: {seq: ZXZ, angles_deg: [0, 30, 0]}}")
        self.or_use_custom = pn.widgets.Checkbox(name="use the spec above instead of base + rotation", value=False)
        self.or_wl = pn.widgets.FloatInput(name="Wavelength (µm) for ε", value=1.55, step=0.01, width=180)
        self.or_apply = pn.widgets.Button(name="Apply to region", button_type="primary", width=160)
        self.or_apply.on_click(self._apply_orientation)
        self.or_spec_md = pn.pane.Markdown("")
        self.or_mats_md = pn.pane.Markdown("")
        self.or_axes = pn.pane.Plotly(height=460)
        self.or_index = pn.pane.Plotly(height=360)
        self.or_ref_md = pn.pane.Markdown("", styles={"font-size": "0.85em"})
        self.or_region.param.watch(self._on_or_region, "value")
        for w in (self.or_material, self.or_preset, self.or_axis, self.or_angle, self.or_custom, self.or_use_custom, self.or_wl):
            w.param.watch(lambda e: self._refresh_orientation(from_widgets=True), "value")
        conv = pn.pane.Markdown(
            "**Frame**: x, y transverse (y = wafer normal), z = propagation. "
            "R is active: its columns are the crystal axes X, Y, Z in lab coordinates, ε<sub>lab</sub> = R ε<sub>crystal</sub> Rᵀ. "
            "A sequence applies its steps in order about the fixed lab axes (R = Rₙ…R₁). "
            "Here the extra rotation is applied after the base orientation.",
            styles={"font-size": "0.85em"})
        self.tab_orientation = pn.Row(
            pn.Column(self.or_region, self.or_material, self.or_preset, pn.pane.Markdown("then rotate about lab axis"),
                      self.or_axis, self.or_angle, self.or_custom, self.or_use_custom, self.or_wl, self.or_apply, conv,
                      width=380, sizing_mode="fixed"),
            pn.Column(pn.Row(self.or_axes, pn.Column(self.or_spec_md, self.or_mats_md)), self.or_index, self.or_ref_md),
        )

    def _region(self, name: str) -> dict[str, Any] | None:
        return next((r for r in M.region_list(self.cfg) if r["name"] == name), None)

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
            self.or_use_custom.value = False
            self.or_custom.value = ""
            if ori is None or (isinstance(ori, str) and ori in self.or_preset.options):
                self.or_preset.value = ori or "identity"
            elif (isinstance(ori, dict) and list(ori) == ["sequence"] and len(ori["sequence"]) == 2
                  and isinstance(ori["sequence"][0], str) and ori["sequence"][0] in self.or_preset.options
                  and isinstance(ori["sequence"][1], dict) and "axis_angle" in ori["sequence"][1]
                  and ori["sequence"][1]["axis_angle"].get("axis") in ("x", "y", "z")):
                self.or_preset.value = ori["sequence"][0]
                self.or_axis.value = ori["sequence"][1]["axis_angle"]["axis"]
                self.or_angle.value = float(ori["sequence"][1]["axis_angle"]["angle_deg"])
            else:
                self.or_custom.value = yaml.safe_dump(ori, default_flow_style=True).strip()
                self.or_use_custom.value = True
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
        if self.or_use_custom.value and self.or_custom.value.strip():
            return yaml.safe_load(self.or_custom.value)
        base = None if self.or_preset.value == "identity" else self.or_preset.value
        if abs(self.or_angle.value) < 1e-12:
            return base
        rot = {"axis_angle": {"axis": self.or_axis.value, "angle_deg": float(self.or_angle.value)}}
        return {"sequence": [base or "identity", rot]}

    def _refresh_orientation(self, from_widgets: bool = False) -> None:
        if self._syncing or not hasattr(self, "or_region"):
            return
        if not from_widgets and self.or_region.value:
            # cfg changed elsewhere: reload the widgets from the region
            self._on_or_region(type("E", (), {"new": self.or_region.value})())
            return
        mat_name = self.or_material.value
        if self.lib is None or mat_name not in self.lib:
            self.or_spec_md.object = "Pick a material from the library."
            return
        if mat_name and self.or_preset.options and self.or_preset.value not in (["identity"] + list(self.lib[mat_name].orientations)):
            self._presets_for(mat_name)
        mat = self.lib[mat_name]
        try:
            spec = self._spec_from_widgets()
            R = mat.rotation(spec)
        except Exception as e:  # noqa: BLE001
            self.or_spec_md.object = f"**Orientation error**: {e}"
            return
        wl = float(self.or_wl.value or 1.55)
        try:
            ec = mat.eps_crystal(wl)
            el = mat.eps_lab(wl, spec)
            nc = np.sqrt(np.diag(ec))
            eps_txt = (f"**ε crystal** at {wl:g} µm (n = {', '.join(f'{v.real:.5f}' for v in nc)}):\n{_fmt_matrix(ec)}\n"
                       f"**ε lab** = R ε Rᵀ:\n{_fmt_matrix(el)}")
        except Exception as e:  # noqa: BLE001
            eps_txt = f"ε at {wl:g} µm: {e}"
        spec_txt = yaml.safe_dump({"orientation": spec}, default_flow_style=None, sort_keys=False).strip()
        self.or_spec_md.object = (f"**Spec written to the input**\n```yaml\n{spec_txt}\n```\n**R** (columns = crystal X, Y, Z in lab):\n"
                                  f"{_fmt_matrix(R)}")
        self.or_mats_md.object = eps_txt
        self.or_axes.object = P.axes_figure(R, f"{self.or_region.value}: {mat_name}")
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
        self.or_ref_md.object = f"*{mat.description}* · class: {mat.crystal_class or '-'} · source: {mat.source or '-'} · refs: {refs}"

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
        cfg = M.set_region(self.cfg, name, material=self.or_material.value, orientation=spec)
        self._set_cfg(cfg, source="orientation")

    # ================================================================== 3 mesh
    def _build_mesh(self) -> None:
        self.mesh_size = pn.widgets.FloatInput(name="Global max element size (µm)", value=0.25, step=0.01, start=1e-4, width=220)
        self.mesh_order = pn.widgets.Select(name="Geometric order (2 = curved cells)", options=[1, 2, 3], value=1, width=220)
        for w in (self.mesh_size, self.mesh_order):
            w.param.watch(self._on_mesh_settings, "value")
        self.mesh_btn = pn.widgets.Button(name="Generate mesh", button_type="primary", width=160)
        self.mesh_btn.on_click(self._start_mesh)
        self.mesh_status = pn.pane.Markdown("Mesh not generated yet. Per-region sizes are in the **Structure** table.")
        self.mesh_pane = pn.pane.Plotly(height=620)
        self.mesh_stats = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True, height=200,
                                               layout="fit_data_stretch")
        self.tab_mesh = pn.Row(pn.Column(self.mesh_size, self.mesh_order, self.mesh_btn, self.mesh_status, width=300,
                                         sizing_mode="fixed"),
                               pn.Column(self.mesh_pane, self.mesh_stats))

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
        m = M.load_mesh(self.mesh_path)
        self.mesh_pane.object = P.mesh_figure(m)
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
        self.mesh_status.object = (f"{len(t)} triangles, {len(np.unique(t))} vertices. Quality = 4√3·area/Σedge² "
                                   f"(1 = equilateral), worst {quality.min():.3f}.\n\n" + (j.log[-1] if j.log else ""))

    # ================================================================== 4 run & sweep
    def _build_run(self) -> None:
        self.sw_mode = pn.widgets.RadioButtonGroup(options=["single wavelength", "sweep"], value="single wavelength",
                                                   button_type="primary", button_style="outline")
        self.sw_wl = pn.widgets.FloatInput(name="Wavelength (µm)", value=1.55, step=0.01, start=1e-3, width=150)
        self.sw_start = pn.widgets.FloatInput(name="From (µm)", value=1.45, step=0.01, start=1e-3, width=120)
        self.sw_stop = pn.widgets.FloatInput(name="To (µm)", value=1.65, step=0.01, start=1e-3, width=120)
        self.sw_n = pn.widgets.IntInput(name="Points", value=11, start=2, end=2001, width=100)
        self.sw_spacing = pn.widgets.Select(name="Spacing", options=list(SPACINGS), width=200)
        self.sw_disp = pn.widgets.Checkbox(name="Track one mode and compute dispersion (β₂…β₄, D, γ)", value=False)
        self.sw_track = pn.widgets.IntInput(name="Mode to track (index at first point)", value=0, start=0, width=200)
        self.sw_cand = pn.widgets.IntInput(name="Candidates per point", value=4, start=1, width=150)
        self.sw_ring = pn.widgets.FloatInput(name="Ring radius (µm), 0 = no resonator", value=0.0, start=0.0, step=1.0, width=220)
        self.sw_pump = pn.widgets.FloatInput(name="Pump wavelength (µm)", value=None, step=0.01, width=180)
        self.sw_mumax = pn.widgets.IntInput(name="µ max", value=100, start=1, width=100)
        self.so_modes = pn.widgets.IntInput(name="Modes per wavelength", value=4, start=1, end=200, width=150)
        self.so_family = pn.widgets.Select(name="Element", options=["N1curl", "N2curl"], width=120)
        self.so_degree = pn.widgets.IntSlider(name="Degree", start=1, end=4, value=2, width=180)
        self.so_target = pn.widgets.FloatInput(name="n target (blank = max index)", value=None, step=0.01, width=200)
        self.so_bc = pn.widgets.Select(name="Outer boundary", options=["pec", "pmc"], width=120)
        self.so_ng = pn.widgets.Checkbox(name="Group index per mode", value=True)
        self.so_fields = pn.widgets.Checkbox(name="Save sampled fields", value=True)
        self.so_nx = pn.widgets.IntInput(name="Field grid nx", value=161, start=2, width=110)
        self.so_ny = pn.widgets.IntInput(name="ny", value=101, start=2, width=110)
        self._form_widgets = [self.sw_mode, self.sw_wl, self.sw_start, self.sw_stop, self.sw_n, self.sw_spacing, self.sw_disp,
                              self.sw_track, self.sw_cand, self.sw_ring, self.sw_pump, self.sw_mumax, self.so_modes,
                              self.so_family, self.so_degree, self.so_target, self.so_bc, self.so_ng, self.so_fields,
                              self.so_nx, self.so_ny]
        for w in self._form_widgets:
            w.param.watch(self._on_forms, "value")
        self.sweep_preview = pn.pane.Markdown("")
        self.sw_disp_head = pn.pane.Markdown("### Dispersion (tracked mode)")
        self.sw_disp_note = pn.pane.Markdown(
            "Dispersion runs need a uniform-in-wavelength sweep; derivatives and D<sub>int</sub> are "
            "computed by the solver. Fields are not saved in dispersion runs.", styles={"font-size": "0.85em"})
        self.run_btn = pn.widgets.Button(name="Run", button_type="success", width=120)
        self.run_btn.on_click(self._start_run)
        self.cancel_btn = pn.widgets.Button(name="Cancel", button_type="danger", width=120, disabled=True)
        self.cancel_btn.on_click(lambda e: self.job and self.job.cancel())
        self.run_status = pn.pane.Markdown("Idle.")
        self.run_log = pn.pane.Markdown("", styles={"font-size": "0.85em", "overflow-y": "auto"}, height=360)
        sweep_box = pn.Column(
            "### Wavelengths", self.sw_mode, self.sw_wl,
            pn.Row(self.sw_start, self.sw_stop, self.sw_n), self.sw_spacing, self.sweep_preview,
            self.sw_disp_head, self.sw_disp, pn.Row(self.sw_track, self.sw_cand),
            pn.Row(self.sw_ring, self.sw_pump, self.sw_mumax),
            self.sw_disp_note, width=520, sizing_mode="fixed")
        solver_box = pn.Column(
            "### Solver", pn.Row(self.so_modes, self.so_target), pn.Row(self.so_family, self.so_degree, self.so_bc),
            self.so_ng, pn.Row(self.so_fields, self.so_nx, self.so_ny),
            "### Run", pn.Row(self.run_btn, self.cancel_btn), self.run_status, self.run_log)
        self.tab_run = pn.Row(sweep_box, solver_box)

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
        self.so_family.value = el.get("family", "N1curl")
        self.so_degree.value = int(el.get("degree", 2))
        self.so_target.value = s.get("n_target")
        b = s.get("boundary", "pec")
        self.so_bc.value = b if isinstance(b, str) else b.get("default", "pec")
        o = cfg.get("output", {}) or {}
        self.so_ng.value = bool(o.get("group_index", True))
        g = (o.get("fields") or {}).get("grid") if o.get("fields") else None
        self.so_fields.value = bool(g)
        if g:
            self.so_nx.value, self.so_ny.value = int(g[0]), int(g[1])
        self._update_form_visibility()

    def _update_form_visibility(self) -> None:
        sweep = self.sw_mode.value == "sweep"
        self.sw_wl.visible = not sweep
        for w in (self.sw_start, self.sw_stop, self.sw_n, self.sw_spacing, self.sw_disp, self.sw_disp_head, self.sw_disp_note):
            w.visible = sweep
        disp = sweep and self.sw_disp.value
        for w in (self.sw_track, self.sw_cand, self.sw_ring, self.sw_pump, self.sw_mumax):
            w.visible = disp
        if disp:
            self.sw_spacing.value = "uniform in wavelength"
        self.sw_spacing.disabled = disp

    def _on_forms(self, event) -> None:
        if self._syncing:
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
        self._set_cfg(cfg, source="forms")

    def _start_run(self, event=None) -> None:
        if self.job and self.job.running:
            return
        problems = M.validate_input(self.cfg)
        if problems and not ("dispersion" in self.cfg and all("dispersion" in p or "wavelength" in p for p in problems)):
            self.run_status.object = "**Fix the input first:**\n" + "\n".join(f"* {p}" for p in problems)
            return
        self.job, self.job_dir = M.start_run(self.workspace, self.cfg)
        self.run_btn.disabled, self.cancel_btn.disabled = True, False
        self.run_status.object = f"Running in `{self.job_dir}`"
        self._run_cb = pn.state.add_periodic_callback(self._poll_run, period=500)

    def _poll_run(self) -> None:
        import time

        j = self.job
        if j is None:
            return
        self.run_log.object = "```\n" + "\n".join(j.log[-200:]) + "\n```"
        if j.running:
            self.run_status.object = f"Running in `{self.job_dir}` ({time.time() - j.started:.0f} s)"
            return
        self._run_cb.stop()
        self.run_btn.disabled, self.cancel_btn.disabled = False, True
        res = os.path.join(self.job_dir, "out", "results.json")
        if j.ok and os.path.exists(res):
            self.run_status.object = f"Finished in {time.time() - j.started:.0f} s. Results loaded in **Modes** and **Dispersion**."
            self._refresh_results_list(select=res)
        else:
            self.run_status.object = f"**Run failed or was cancelled** (exit code {j.returncode}). Log below."

    # ================================================================== 5 modes
    def _build_modes(self) -> None:
        self.res_select = pn.widgets.Select(name="Results in workspace", options={}, width=520)
        self.res_select.param.watch(lambda e: e.new and self._load_results(e.new), "value")
        refresh = pn.widgets.Button(name="Refresh", width=90)
        refresh.on_click(lambda e: self._refresh_results_list())
        self.res_path = pn.widgets.TextInput(name="Or a path to results.json (or its directory)", width=520)
        load = pn.widgets.Button(name="Load", width=90, button_type="primary")
        load.on_click(lambda e: self._load_results(self.res_path.value.strip()))
        self.res_upload = pn.widgets.FileInput(accept=".json", multiple=False, width=260)
        self.res_upload.param.watch(self._on_res_upload, "value")
        self.res_summary = pn.pane.Markdown("No results loaded.")
        self.mode_table = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True, selectable=1, height=300,
                                               layout="fit_data_stretch", pagination=None)
        self.mode_table.param.watch(self._on_mode_select, "selection")
        self.f_quantity = pn.widgets.Select(name="Quantity", options=M.FIELD_QUANTITIES, value="|E|^2", width=140)
        self.f_part = pn.widgets.Select(name="Part", options={"abs": "abs", "real, phase-aligned": "aligned", "real": "real",
                                                              "imag": "imag", "phase": "phase"}, value="abs", width=170)
        self.f_arrows = pn.widgets.Checkbox(name="Eₜ arrows", value=False)
        self.f_stride = pn.widgets.IntInput(name="arrow spacing", value=8, start=1, width=110)
        self.f_outline = pn.widgets.Checkbox(name="region outlines", value=True)
        for w in (self.f_quantity, self.f_part, self.f_arrows, self.f_stride, self.f_outline):
            w.param.watch(lambda e: self._show_field(), "value")
        self.field_pane = pn.pane.Plotly(height=560)
        self.comp_pane = pn.pane.Plotly(height=330)
        self.field_msg = pn.pane.Markdown("")
        self.region_eps = pn.pane.Markdown("", styles={"font-size": "0.85em"})
        self.tab_modes = pn.Column(
            pn.Row(self.res_select, refresh), pn.Row(self.res_path, load, pn.Column("or upload results.json", self.res_upload)),
            self.res_summary, self.mode_table,
            pn.Row(self.f_quantity, self.f_part, self.f_arrows, self.f_stride, self.f_outline),
            self.field_msg, self.field_pane, self.comp_pane, self.region_eps)

    def _refresh_results_list(self, select: str | None = None) -> None:
        paths = M.find_results(self.workspace)
        opts = {os.path.relpath(p, self.workspace): p for p in paths}
        self.res_select.options = opts
        if select:
            self.res_select.value = select
            if self.results is None or self.results.path != os.path.abspath(select):
                self._load_results(select)

    def _on_res_upload(self, event) -> None:
        if not event.new:
            return
        d = os.path.join(self.workspace, "runs", "_uploaded")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "results.json")
        with open(p, "wb") as fh:
            fh.write(event.new)
        self._load_results(p)

    def _load_results(self, path: str) -> None:
        if os.path.isdir(path):
            for cand in (os.path.join(path, "results.json"), os.path.join(path, "out", "results.json")):
                if os.path.exists(cand):
                    path = cand
                    break
        try:
            self.results = M.Results(path)
        except Exception as e:  # noqa: BLE001
            self.res_summary.object = f"**Could not load** `{path}`: {e}"
            return
        r = self.results
        self.res_summary.object = r.summary() + f"\n\n`{r.path}`"
        df = pd.DataFrame(r.mode_rows())
        first = [c for c in ("solve", "mode", "wavelength_um", "neff", "neff_imag", "group_index", "te_fraction",
                             "loss_dB_per_cm", "effective_area_um2", "beta2_ps2_per_km", "D_ps_per_nm_km") if c in df]
        drop = [c for c in df.columns if c in ("field_file",)]
        df = df[first + [c for c in df.columns if c not in first and c not in drop]]
        self.mode_table.value = df
        self.mode_table.formatters = {c: NumberFormatter(format=_num_format(c)) for c in df.columns if df[c].dtype.kind == "f"}
        self.mode_table.selection = [0] if len(df) else []
        self._show_field()
        self._update_dispersion()

    def _on_mode_select(self, event) -> None:
        self._show_field()

    def _show_field(self) -> None:
        r = self.results
        if r is None or not self.mode_table.selection:
            return
        row = self.mode_table.value.iloc[self.mode_table.selection[0]]
        si, mi = int(row["solve"]), int(row["mode"])
        self.f_part.disabled = self.f_quantity.value in FIELD_PARTS
        regs = r.regions(si) if r.solves else []
        if regs:
            lines = []
            for g in regs:
                e = np.asarray(g["eps_lab_real"]) + 1j * np.asarray(g["eps_lab_imag"])
                lines.append(f"**{g['name']}** ({g['material']}, orientation {g.get('orientation') or 'identity'}): "
                             f"diag ε<sub>lab</sub> = {', '.join(f'{v.real:.5f}' for v in np.diag(e))}"
                             + (f", off-diag max {np.abs(e - np.diag(np.diag(e))).max():.2e}" if np.abs(e - np.diag(np.diag(e))).max() > 1e-12 else ""))
            self.region_eps.object = "\n\n".join(lines)
        ff = r.field_file(si, mi)
        if not ff or not os.path.exists(ff):
            self.field_msg.object = ("No sampled fields for this mode (enable *Save sampled fields* before running; "
                                     "dispersion runs do not save fields).")
            self.field_pane.object = None
            self.comp_pane.object = None
            return
        f = M.load_fields(ff)
        wl = row.get("wavelength_um", np.nan)
        title = f"mode {mi} at {wl:g} µm: n_eff = {row.get('neff', np.nan):.6f}"
        if "group_index" in row and np.isfinite(row["group_index"]):
            title += f", n_g = {row['group_index']:.5f}"
        if "te_fraction" in row:
            title += f", TE fraction {row['te_fraction']:.3f}"
        self.field_msg.object = ""
        self.field_pane.object = P.field_figure(f, self.f_quantity.value, self.f_part.value, title, arrows=self.f_arrows.value,
                                                outlines=self.f_outline.value, arrow_stride=self.f_stride.value)
        self.comp_pane.object = P.field_components_figure(f)

    # ================================================================== 6 dispersion
    def _build_dispersion(self) -> None:
        self.d_x = pn.widgets.RadioButtonGroup(name="x axis", options={"wavelength": "wavelength_um", "frequency": "frequency_THz"},
                                               value="wavelength_um", button_type="primary", button_style="outline")
        self.d_y1 = pn.widgets.Select(name="Left plot", options=["neff"], width=220)
        self.d_y2 = pn.widgets.Select(name="Right plot", options=["neff"], width=220)
        self.d_branches = pn.widgets.MultiChoice(name="Modes / branches", options=[], width=500)
        for w in (self.d_x, self.d_y1, self.d_y2, self.d_branches):
            w.param.watch(lambda e: self._plot_dispersion(), "value")
        self.d_fig1 = pn.pane.Plotly(height=480)
        self.d_fig2 = pn.pane.Plotly(height=480)
        self.d_dint = pn.pane.Plotly(height=480, visible=False)
        self.d_note = pn.pane.Markdown("")
        self.d_csv = pn.widgets.FileDownload(callback=self._dispersion_csv, filename="dispersion.csv", label="Download CSV",
                                             width=160)
        self.tab_dispersion = pn.Column(
            pn.Row(self.d_x, self.d_y1, self.d_y2, self.d_csv), self.d_branches, self.d_note,
            pn.Row(self.d_fig1, self.d_fig2), self.d_dint)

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
            self.d_note.object = "Single wavelength: run a sweep to see dispersion curves."
        res = r.resonator()
        self.d_dint.visible = res is not None
        if res is not None:
            self.d_dint.object = P.dint_figure(res)
        self._plot_dispersion()

    def _plot_dispersion(self) -> None:
        if self._syncing or self.results is None:
            return
        ser = self.results.series()
        br = self.d_branches.value or None
        if self.d_y1.value:
            self.d_fig1.object = P.dispersion_figure(ser, self.d_y1.value, self.d_x.value, br)
        if self.d_y2.value:
            self.d_fig2.object = P.dispersion_figure(ser, self.d_y2.value, self.d_x.value, br)

    def _dispersion_csv(self):
        if self.results is None:
            return io.StringIO("")
        frames = []
        for b, d in self.results.series().items():
            df = pd.DataFrame({k: v for k, v in d.items() if len(v) == len(d["wavelength_um"])})
            df.insert(0, "branch", b)
            frames.append(df)
        return io.StringIO(pd.concat(frames).to_csv(index=False) if frames else "")

    # ================================================================== layout
    def view(self) -> pn.template.FastListTemplate:
        self.tabs = pn.Tabs(
            ("Structure", self.tab_structure), ("Materials & orientation", self.tab_orientation), ("Mesh", self.tab_mesh),
            ("Run & sweep", self.tab_run), ("Modes", self.tab_modes), ("Dispersion", self.tab_dispersion),
            dynamic=False)
        side = pn.Column(
            pn.pane.Markdown(
                f"**Workspace**\n\n`{self.workspace}`\n\nRuns are saved under `runs/` with their `input.yaml`, so each "
                "can be repeated with `capivarax run input.yaml`.\n\n"
                "**Workflow**: Structure → Materials & orientation → Mesh → Run & sweep → Modes → Dispersion."),
            width=260)
        from .. import __version__

        return pn.template.FastListTemplate(title=f"capivarax {__version__}", main=[self.tabs], sidebar=[side],
                                            sidebar_width=280, accent="#4C78A8", header_background="#2F4858")


def create_app(workspace: str | None = None):
    return App(workspace or os.environ.get("CAPIVARAX_WORKSPACE", ".")).view()


def serve(workspace: str = ".", port: int = 5006, address: str = "localhost",
          allow_websocket_origin: list[str] | None = None, show: bool = True) -> None:
    workspace = os.path.abspath(workspace)
    origins = allow_websocket_origin or [f"localhost:{port}", f"127.0.0.1:{port}"]
    if address not in ("localhost", "127.0.0.1") and not allow_websocket_origin:
        print(f"Serving on {address}:{port}. Browsers on other machines need "
              f"--allow-websocket-origin <host>:{port} (the host name they use).")
    print(f"capivarax UI: http://{'localhost' if address in ('0.0.0.0', 'localhost') else address}:{port}  "
          f"(workspace {workspace}); Ctrl+C to stop")
    pn.serve({"/": lambda: create_app(workspace)}, port=port, address=address, websocket_origin=origins, show=show,
             title="capivarax")


if __name__.startswith("bokeh"):  # ``panel serve .../ui/app.py``
    create_app().servable()
