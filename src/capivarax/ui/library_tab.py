"""The material-library tab of the browser UI: list and search, dispersion and Sellmeier coefficients, index and
slowness surfaces, tensor components against in-plane direction, tensors in crystal and lab axes.

A mixin of :class:`capivarax.ui.app.App`.  Figures and catalogue are in :mod:`capivarax.ui.library_view`, the
physics in :mod:`capivarax.crystal`.  Nothing is computed until the tab is opened, and only the visible inner
page is redrawn.
"""

from __future__ import annotations

import html
import io
import warnings
from typing import Any

import numpy as np
import pandas as pd
import panel as pn
import yaml

from .. import crystal as K
from ..materials import describe_model
from . import library_view as V
from . import model as M
from . import plots as P
from . import sweeps as S

TAB_NAME = "Material library"


class LibraryTab:
    ml_entries: dict[str, dict[str, Any]] = {}
    ml_key: str | None = None
    _ml_loading = False
    _ml_stale = True

    def _build_library(self) -> None:
        from .app import card, note

        # ---- list
        self.ml_search = pn.widgets.TextInput(name="Search", placeholder="name, class, author …",
                                              width=235)
        self.ml_source = pn.widgets.Select(name="Library", options={"all": "all"}, value="all", width=135)
        self.ml_needs = pn.widgets.MultiChoice(name="Only materials with", options=list(V.DATA_FILTERS), value=[], width=380)
        for w in (self.ml_search, self.ml_source, self.ml_needs):
            w.param.watch(lambda e: self._ml_loading or self._ml_fill_list(), "value_input" if w is self.ml_search else "value")
        self.ml_table = pn.widgets.Tabulator(
            pd.DataFrame(columns=["key", "Material", "Library", "n(λ)", "Δn", "c", "p", "η", "n₂", "d"]), height=390, width=380, show_index=False, disabled=True,
            selectable=1, pagination=None, hidden_columns=["key"], layout="fit_data", 
            widths={"Material": 146, "Library": 56, "n(λ)": 34, "Δn": 28, "c": 22, "p": 22, "η": 22, "n₂": 26, "d": 22},
            configuration={"headerSort": False, "columnDefaults": {"headerSort": False, "minWidth": 20, "tooltip": True}},
            text_align={c: "center" for c in ("n(λ)", "Δn", "c", "p", "η", "n₂", "d")}, header_align="center",
            stylesheets=[":host .tabulator {font-size: 12px} .tabulator .tabulator-cell, "
                         ".tabulator .tabulator-header .tabulator-col .tabulator-col-content {padding: 4px 3px !important}"], sizing_mode="fixed")
        self.ml_table.param.watch(self._ml_pick, "selection")
        self.ml_count = note("")
        lst = card("Materials", pn.Row(self.ml_search, self.ml_source), self.ml_needs, self.ml_table, self.ml_count)

        # ---- orientation
        self.ml_region = pn.widgets.Select(name="Region of the input", options=[], width=170)
        self.ml_from = pn.widgets.Button(name="Show this region", width=170, align="end")
        self.ml_from.on_click(self._ml_from_region)
        self.ml_cut = pn.widgets.Select(name="Crystal cut (base orientation)", options=["identity"], width=350)
        self.ml_axis = pn.widgets.RadioButtonGroup(options=["x", "y", "z"], value="y", button_type="primary",
                                                   button_style="outline", width=150)
        self.ml_angle = pn.widgets.EditableFloatSlider(name="then rotate about that lab axis (deg)", start=-180, end=180, step=0.5,
                                                       value=0.0, width=350, format="0.0[000]")
        self.ml_spec = pn.widgets.TextInput(name="or any orientation spec (YAML), replaces the above", value="", width=350,
                                            placeholder="{euler: {seq: ZXZ, angles_deg: [30, 54.7, 0]}}")
        self.ml_frame = pn.widgets.RadioButtonGroup(options=V.FRAMES, value="cartesian",
                                                    button_type="primary", button_style="outline", width=205)
        self.ml_wl = pn.widgets.FloatInput(name="Wavelength (µm)", value=1.55, start=1e-3, step=0.01, width=130)
        self.ml_or_msg = note("")
        self.ml_use = pn.widgets.Button(name="Use in this region", button_type="primary", width=170)
        self.ml_use.on_click(self._ml_assign)
        self.ml_use_msg = note("")
        for w in (self.ml_spec, self.ml_frame, self.ml_wl):
            w.param.watch(lambda e: self._ml_changed(), "value")
        for w in (self.ml_cut, self.ml_axis, self.ml_angle):
            w.param.watch(self._ml_cut_changed, "value")
        orient = card("Orientation and wavelength", self.ml_cut, self.ml_axis, self.ml_angle, self.ml_spec,
                      pn.Row(self.ml_wl, pn.Column(note("Name lab axes as"), self.ml_frame)), self.ml_or_msg)
        use = card("Use it", pn.Row(self.ml_region, self.ml_from), self.ml_use, self.ml_use_msg)

        # ---- summary
        self.ml_head = pn.pane.HTML("")

        # ---- page: dispersion
        self.ml_disp_q = pn.widgets.CheckButtonGroup(options=V.QUANTITIES, value=["n", "group_index", "beta2_ps2_per_km"],
                                                     button_type="primary", button_style="outline", width=760)
        self.ml_lo = pn.widgets.FloatInput(name="from (µm)", value=0.5, step=0.05, width=110)
        self.ml_hi = pn.widgets.FloatInput(name="to (µm)", value=2.5, step=0.05, width=110)
        self.ml_full = pn.widgets.Button(name="Full range", width=100, align="end")
        self.ml_full.on_click(lambda e: self._ml_reset_range())
        for w in (self.ml_disp_q, self.ml_lo, self.ml_hi):
            w.param.watch(lambda e: self._ml_changed(), "value")
        self.ml_disp = pn.pane.Plotly(None, visible=False, sizing_mode="stretch_width")
        self.ml_disp_note = note("")
        self.ml_models = pn.pane.HTML("", sizing_mode="stretch_width")
        self.ml_n2 = pn.pane.Plotly(None, visible=False, height=280, sizing_mode="stretch_width")
        self.ml_n2_note = note("")
        page_disp = pn.Column(
            self.ml_disp_q, pn.Row(self.ml_lo, self.ml_hi, self.ml_full),
            self.ml_disp, self.ml_disp_note, card("Model and coefficients", self.ml_models, margin=(8, 0, 12, 0)),
            card("Kerr coefficient", self.ml_n2_note, self.ml_n2, margin=(0, 0, 12, 0)))

        # ---- pages: surfaces
        self.ml_surf: dict[str, dict[str, Any]] = {}
        pages = {}
        for kind, factor in (("optical", 5.0), ("acoustic", 1.0)):
            u: dict[str, Any] = {
                "view": pn.widgets.Select(name="Surface", options=V.VIEWS[kind], value="slowness", width=260),
                "waves": pn.widgets.CheckButtonGroup(
                    options={n.split(" (")[0]: i for i, n in enumerate(V.OPTICAL_WAVES if kind == "optical" else V.ACOUSTIC_WAVES)},
                    value=list(range(2 if kind == "optical" else 3)), button_type="primary", button_style="outline",
                    width=300 if kind == "optical" else 460),
                "colour": pn.widgets.Select(name="Colour", options={"by wave": "sheet", "by energy–k angle": "angle"}, value="sheet", width=170),
                "stretch": pn.widgets.Select(name="Anisotropy drawn", options={"true size": 1.0, "× 2": 2.0, "× 5": 5.0, "× 10": 10.0},
                                             value=factor, width=130),
                "cut": pn.widgets.Checkbox(name="cut open", value=True, align="end"),
                "fig3": pn.pane.Plotly(None, visible=False, height=560, sizing_mode="stretch_width"),
                "fig2": pn.pane.Plotly(None, visible=False, height=430, sizing_mode="stretch_width"),
                "table": pn.pane.HTML(""), "note": note(""),
            }
            for k in ("view", "waves", "colour", "stretch", "cut"):
                u[k].param.watch(lambda e: self._ml_changed(), "value")
            self.ml_surf[kind] = u
            pages[kind] = pn.Column(
                pn.Row(u["view"], u["colour"], u["stretch"], u["cut"]), u["waves"], u["note"], u["fig3"],
                card("Sections by the lab planes", u["fig2"], margin=(8, 0, 12, 0)),
                card("Plane waves along the lab axes", u["table"], margin=(0, 0, 12, 0)))

        # ---- page: in-plane rotation
        self.ml_prop = pn.widgets.Select(name="Tensor", options={"ε": "eps"}, value="eps", width=260)
        self.ml_plane = pn.widgets.Select(name="Plane in which the direction turns",
                                          options={v[0]: k for k, v in V.PLANES.items()}, value="y", width=230)
        self.ml_zoom = pn.widgets.Checkbox(name="zoom radial axis (not from 0)", value=False, align="end")
        self.ml_comps = pn.widgets.MultiChoice(name="Components (up to 8)", options=[], value=[], max_items=8, width=760)
        self._ml_colours: dict[str, str] = {}
        self.ml_prop.param.watch(lambda e: self._ml_changed(reset_components=True), "value")
        for w in (self.ml_plane, self.ml_zoom, self.ml_comps):
            w.param.watch(lambda e: self._ml_changed(), "value")
        self.ml_polar = pn.pane.Plotly(None, visible=False, height=500, sizing_mode="stretch_width")
        self.ml_polar_note = note("")
        page_polar = pn.Column(pn.Row(self.ml_prop, self.ml_plane, self.ml_zoom), self.ml_comps, self.ml_polar, self.ml_polar_note)

        # ---- pages: tensors, data
        self.ml_tensors = pn.Column(sizing_mode="stretch_width")
        self.ml_yaml = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.ml_save = pn.widgets.FileDownload(callback=self._ml_download, filename="material.yaml", embed=False,
                                               label="Download as capivarax material file", button_type="primary", width=300)
        page_data = pn.Column(note("The entry in crystal axes, SI units, as a <code>capivarax-materials/1</code> file. Edit a copy "
                                   "and list it under <code>materials.library</code> to use your own values."),
                              self.ml_save, self.ml_yaml)
        self._ml_pages = [("Dispersion", page_disp, self._ml_draw_dispersion),
                          ("Index surface (optics)", pages["optical"], lambda: self._ml_draw_surface("optical")),
                          ("Slowness surface (acoustics)", pages["acoustic"], lambda: self._ml_draw_surface("acoustic")),
                          ("Components vs direction", page_polar, self._ml_draw_polar),
                          ("Tensors", self.ml_tensors, self._ml_draw_tensors),
                          ("Data sheet", page_data, self._ml_draw_data)]
        self.ml_tabs = pn.Tabs(*[(n, p) for n, p, _ in self._ml_pages], dynamic=False, sizing_mode="stretch_width")
        self.ml_tabs.param.watch(lambda e: self._ml_draw(), "active")
        self.tab_library = pn.Row(
            pn.Column(lst, orient, use, width=430, sizing_mode="fixed"),
            pn.Column(self.ml_head, card("", self.ml_tabs, margin=(12, 12, 12, 0)), sizing_mode="stretch_width",
                      styles={"min-width": "0"}))

    # ------------------------------------------------------------------ visibility
    def _ml_visible(self) -> bool:
        shown = getattr(self, "_shown_tabs", [])
        return bool(self.tabs is not None and 0 <= self.tabs.active < len(shown) and shown[self.tabs.active] == TAB_NAME)

    def _ml_on_tab(self) -> None:
        """The main tab changed: load the catalogue when the library is opened (again, if the input changed)."""
        if self._ml_stale and self._ml_visible():
            self._ml_reload()

    def _ml_cfg_changed(self) -> None:
        """The input changed (called from ``_set_cfg``)."""
        self._ml_stale = True
        if self._ml_visible():
            self._ml_reload()

    def _ml_reload(self) -> None:
        self._ml_stale = False
        entries, problems = V.catalogue(self.cfg, self.workspace)
        self.ml_entries = {e["key"]: e for e in entries}
        self._ml_problems = problems
        first = self.ml_key is None
        self._ml_loading = True
        try:
            sources = list(dict.fromkeys(e["source"] for e in entries))
            self.ml_source.options = {"all": "all", **{s: s for s in sources}}
            names = [r["name"] for r in M.region_list(self.cfg)]
            cur = self.ml_region.value
            self.ml_region.options = names
            if cur not in names and names:
                self.ml_region.value = self.or_region.value if self.or_region.value in names else names[-1]
        finally:
            self._ml_loading = False
        self._ml_fill_list()
        if first:
            wls = M.wavelengths_of(self.cfg)
            self._ml_loading = True
            if wls:
                self.ml_wl.value = float(wls[len(wls) // 2])
            self.ml_frame.value = "cylindrical" if P.cylindrical_spec(self.cfg) is not None else "cartesian"
            self._ml_loading = False
            self._ml_from_region()
        elif self.ml_key not in self.ml_entries:
            self._ml_show(next(iter(self.ml_entries), None))

    # ------------------------------------------------------------------ list
    def _ml_fill_list(self) -> None:
        rows = V.table_rows(list(self.ml_entries.values()), self.ml_search.value_input or self.ml_search.value,
                            self.ml_source.value, self.ml_needs.value)
        cols = ["key", "Material", "Library", "n(λ)", "Δn", "c", "p", "η", "n₂", "d"]
        self._ml_loading = True
        try:
            self.ml_table.selection = []
            self.ml_table.value = pd.DataFrame(rows, columns=cols)
            keys = [r["key"] for r in rows]
            if self.ml_key in keys:
                self.ml_table.selection = [keys.index(self.ml_key)]
        finally:
            self._ml_loading = False
        extra = "".join(f"<br><span class='cx-bad'>{html.escape(p)}</span>" for p in getattr(self, "_ml_problems", []))
        self.ml_count.object = (
            f"<div class='cx-note'>{len(rows)} of {len(self.ml_entries)} materials. Marks: n(λ) dispersive index, Δn birefringent, "
            f"c stiffness and density, p photoelastic, η viscosity, n₂ Kerr, d second-order.{extra}</div>")

    def _ml_pick(self, event) -> None:
        if self._ml_loading or not event.new:
            return
        i = int(event.new[0])
        if i < len(self.ml_table.value):
            self._ml_show(str(self.ml_table.value.iloc[i]["key"]))

    @property
    def ml_material(self):
        e = self.ml_entries.get(self.ml_key or "")
        return e["material"] if e else None

    def _ml_show(self, key: str | None, orientation: Any = None) -> None:
        """Show another material, in ``orientation``; by default the present one is kept when both have the same
        crystal class (so another LiNbO3 entry stays x-cut), otherwise only a cut of the same name."""
        if key is None or key not in self.ml_entries:
            return
        old, spec = self.ml_material, None
        try:
            spec = self._ml_orientation()
        except yaml.YAMLError:
            pass
        self.ml_key = key
        mat = self.ml_material
        if orientation is None and old is not None and spec is not None and old.crystal_class == mat.crystal_class:
            orientation = self._ml_spelled(spec, old.orientations, mat.orientations)
        self._ml_loading = True
        try:
            keep = self.ml_cut.value
            self.ml_cut.options = ["identity", *mat.orientations]
            self.ml_cut.value = keep if keep in self.ml_cut.options else "identity"
            if orientation is not None:
                self._ml_set_orientation(orientation)
            else:
                self.ml_spec.value, self.ml_angle.value = "", 0.0
            lo, hi = V.wavelength_window(mat, self.ml_wl.value or 1.55)
            self.ml_lo.value, self.ml_hi.value = round(lo, 4), round(hi, 4)
            props = K.available_properties(mat)
            self.ml_prop.options = {f"{K.PROPERTIES[p]['symbol']}  {K.PROPERTIES[p]['name']}": p for p in props}
            if self.ml_prop.value not in props:
                self.ml_prop.value = "eps"
            keys = list(self.ml_table.value["key"]) if "key" in self.ml_table.value else []
            self.ml_table.selection = [keys.index(key)] if key in keys else []
            self.ml_use_msg.object = ""
        finally:
            self._ml_loading = False
        self._ml_changed(reset_components=True)

    # ------------------------------------------------------------------ orientation
    def _ml_orientation(self) -> Any:
        if self.ml_spec.value.strip():
            return yaml.safe_load(self.ml_spec.value)
        base = None if self.ml_cut.value == "identity" else self.ml_cut.value
        ang = float(self.ml_angle.value or 0.0)
        if abs(ang) < 1e-12:
            return base
        return {"sequence": [base or "identity", {"axis_angle": {"axis": self.ml_axis.value, "angle_deg": ang}}]}

    @staticmethod
    def _ml_spelled(spec: Any, old: dict[str, Any], new: dict[str, Any]) -> Any:
        """``spec`` with named cuts replaced by their definition where ``new`` has no identical one."""
        if isinstance(spec, dict) and spec in list(new.values()):
            return next(k for k, v in new.items() if v == spec)
        if isinstance(spec, str):
            return old[spec] if spec in old and new.get(spec) != old[spec] else spec
        if isinstance(spec, dict) and list(spec) == ["sequence"]:
            return {"sequence": [LibraryTab._ml_spelled(s, old, new) for s in spec["sequence"]]}
        return spec

    def _ml_set_orientation(self, spec: Any) -> None:
        self.ml_spec.value, self.ml_angle.value = "", 0.0
        base, axis, ang = spec, None, None
        for ax in "xyz":
            b, a = S._rotation_step(spec, ax)
            if a is not None:
                base, axis, ang = b, ax, a
                break
        if base in (None, "identity") or (isinstance(base, str) and base in self.ml_cut.options):
            self.ml_cut.value = base or "identity"
            if axis is not None:
                self.ml_axis.value, self.ml_angle.value = axis, float(ang)
        else:
            self.ml_spec.value = yaml.safe_dump(spec, default_flow_style=True, width=1000).strip()

    def _ml_from_region(self, event=None) -> None:
        """Show the material and orientation a region of the input has now."""
        r = next((r for r in M.region_list(self.cfg) if r["name"] == self.ml_region.value), None)
        if r is None:
            return
        name = r.get("material")
        same = [e for e in self.ml_entries.values() if e["name"] == name]
        if self.lib is not None and name in self.lib:
            same = [e for e in same if V._same(e["material"], self.lib[name])] or same
        if not same:
            self.ml_use_msg.object = f"<div class='cx-note'>Material {html.escape(str(name))} was not found in any library.</div>"
            self._ml_show(next(iter(self.ml_entries), None))
            return
        self._ml_show(same[-1]["key"], orientation=r.get("orientation") or "identity")

    def _ml_assign(self, event=None) -> None:
        e = self.ml_entries.get(self.ml_key or "")
        region = self.ml_region.value
        if e is None or not region:
            return
        try:
            spec = self._ml_orientation()
            e["material"].rotation(spec)
            cfg, msg = V.assign_material(self.cfg, e, region, spec, self.workspace)
        except Exception as err:  # noqa: BLE001 - shown to the user, the input is unchanged
            self.ml_use_msg.object = f"<div class='cx-note'><span class='cx-bad'>Not applied</span>: {html.escape(str(err))}</div>"
            return
        self._set_cfg(cfg, source="orientation")
        self.ml_use_msg.object = (f"<div class='cx-note'><span class='cx-ok'>Region {html.escape(region)}</span> is now "
                                  f"{html.escape(e['name'])}, orientation {html.escape(yaml.safe_dump(spec, default_flow_style=True, width=1000).split(chr(10))[0]) if spec else 'identity'}{'; ' + html.escape(msg) if msg else ''}.</div>")

    # ------------------------------------------------------------------ drawing
    def _ml_cut_changed(self, event=None) -> None:
        """Cut, axis or angle: these take over from a typed orientation spec."""
        if self._ml_loading:
            return
        if self.ml_spec.value:
            self.ml_spec.value = ""  # redraws
        else:
            self._ml_changed()

    def _ml_changed(self, reset_components: bool = False) -> None:
        if reset_components:
            self._ml_reset_comps = True
        if self._ml_loading or self.ml_material is None:
            return
        self._ml_draw(head=True)

    def _ml_draw(self, head: bool = False) -> None:
        mat = self.ml_material
        if mat is None:
            return
        try:
            self._ml_R = mat.rotation(self._ml_orientation())
            self.ml_or_msg.object = ""
        except Exception as e:  # noqa: BLE001
            self.ml_or_msg.object = f"<div class='cx-note'><span class='cx-bad'>Orientation</span>: {html.escape(str(e))}</div>"
            return
        if head:
            self.ml_head.object = self._ml_head_html(mat)
        self._ml_pages[self.ml_tabs.active][2]()

    def _ml_args(self) -> tuple[Any, float, str]:
        return self._ml_orientation(), float(self.ml_wl.value or 1.55), self.ml_frame.value

    def _ml_head_html(self, mat) -> str:
        from .app import tiles_html

        spec, wl, _ = self._ml_args()
        tiles = [("material", mat.name), ("crystal class", str(mat.crystal_class or "-"))]
        out_of_range = [m.wavelength_range for m in K.axis_models(mat).values()
                        if m.wavelength_range and not m.wavelength_range[0] <= wl <= m.wavelength_range[1]]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                e = mat.eps_crystal(wl)
            n = np.sqrt(np.linalg.eigvals(e)).real
            n = np.sort(n)
            n = n[np.r_[True, np.diff(n) > 1e-9]]
            tiles.append((f"n at {wl:g} µm", ", ".join(f"{v:.4f}" for v in n)))
        except Exception:  # noqa: BLE001
            pass
        if mat.density is not None:
            tiles.append(("density (kg/m³)", f"{mat.density:g}"))
        notes = []
        if K.has_elastic(mat):
            try:
                v = K.acoustic_waves(mat.stiffness_lab(spec), mat.density, np.array([0.0, 0.0, 1.0]))["v"]
                tiles.append(("bulk velocities along lab z (m/s)", ", ".join(f"{x:.0f}" for x in v)))
            except ValueError as err:
                notes.append(str(err))
            C = np.asarray(mat.stiffness)
            if str(mat.crystal_class).lower() in ("cubic", "isotropic"):
                A = 2 * C[3, 3] / (C[0, 0] - C[0, 1])
                tiles.append(("Zener anisotropy 2c₄₄/(c₁₁−c₁₂)", f"{A:.4g}"))
                if str(mat.crystal_class).lower() == "isotropic" and abs(A - 1) > 1e-3:
                    notes.append(f"labelled isotropic, but its stiffness is cubic (2c₄₄/(c₁₁−c₁₂) = {A:.4g}); the solver uses the full tensor")
        if mat.n2 is not None and np.isscalar(mat.n2):
            tiles.append(("n₂ (m²/W)", f"{mat.n2:.3g}"))
        if out_of_range:
            r = out_of_range[0]
            notes.append(f"{wl:g} µm is outside the range of the index data, {r[0]:g} to {r[1]:g} µm: the value is an extrapolation")
        entry = self.ml_entries[self.ml_key]
        refs = "".join(f"<li>{html.escape(str(r))}</li>" for r in mat.references)
        src = mat.extra.get("data_source")
        txt = (f"<div class='cx-note' style='margin-top:8px'>{html.escape(str(mat.description or ''))} · library "
               f"<b>{html.escape(entry['source'])}</b>" + (f" · {html.escape(str(src))}" if src else "")
               + (f"<ul style='margin:4px 0 0 0; padding-left:18px'>{refs}</ul>" if refs else "") + "</div>")
        txt += "".join(f"<div class='cx-note'><span class='cx-bad'>Note</span>: {html.escape(t)}.</div>" for t in notes)
        return tiles_html(tiles) + txt

    def _ml_reset_range(self) -> None:
        mat = self.ml_material
        if mat is not None:
            lo, hi = V.wavelength_window(mat, self.ml_wl.value or 1.55)
            self._ml_loading = True
            self.ml_lo.value, self.ml_hi.value = round(lo, 4), round(hi, 4)
            self._ml_loading = False
            self._ml_changed()

    @staticmethod
    def _ml_set(pane, fig) -> None:
        if fig is not None and fig.layout.height:
            pane.height = int(fig.layout.height)
        pane.object = fig
        pane.visible = fig is not None

    def _ml_draw_dispersion(self) -> None:
        mat, wl = self.ml_material, float(self.ml_wl.value or 1.55)
        models = K.axis_models(mat)
        lo, hi = float(self.ml_lo.value or 0), float(self.ml_hi.value or 0)
        txt = ""
        if not V.is_dispersive(mat):
            self._ml_set(self.ml_disp, None)
            txt = ("The library has one constant value of the index for this material, no dispersion: it is right only near the "
                   "wavelength it was taken at.")
        elif not 0 < lo < hi:
            self._ml_set(self.ml_disp, None)
            txt = "Give a wavelength range with 0 &lt; from &lt; to."
        else:
            self._ml_set(self.ml_disp, V.dispersion_figure(mat, wl, lo, hi, self.ml_disp_q.value))
            zd = {a: K.zero_dispersion(m) for a, m in models.items()}
            zd = {a: z for a, z in zd.items() if z}
            if zd:
                txt += "Zero-dispersion wavelength of the bulk material: " + "; ".join(
                    (f"{V.AXIS_LABEL.get(a, a)} " if len(models) > 1 else "") + ", ".join(f"{z:.4f}" for z in v) + " µm" for a, v in zd.items()) + ". "
            fits = [K.material_dispersion(m, [wl]) for m in models.values()]
            if any(f["method"] == "fit" for f in fits):
                rms = max(f["fit_rms"] or 0 for f in fits)
                txt += (f"The index is a table: group index, β₂ and D are estimates from a smooth fit of n² in even powers of λ "
                        f"(rms residual {rms:.1e} in n); the solver itself interpolates the table linearly. ")
            if any(f["method"] == "none" for f in fits):
                txt += "The index table is too short or not smooth enough for derivatives. "
            txt += "Dotted line: the chosen wavelength."
        self.ml_disp_note.object = f"<div class='cx-note'>{txt}</div>"
        self.ml_models.object = self._ml_models_html(mat)
        self._ml_set(self.ml_n2, V.n2_figure(mat, wl))
        if mat.n2 is None:
            t = "No Kerr coefficient in the library."
        else:
            t = (f"n₂ = {mat.n2:.3g} m²/W. " if np.isscalar(mat.n2) else "Tabulated n₂, interpolated linearly. ") + html.escape(
                str(mat.n2_info.get("reference", "")))
        self.ml_n2_note.object = f"<div class='cx-note'>{t}</div>"

    def _ml_models_html(self, mat) -> str:
        """Equation, coefficients and range of each axis, side by side."""
        models = K.axis_models(mat)
        if not models:
            return "<div class='cx-note'>Constant permittivity tensor; see <b>Tensors</b>.</div>"
        out = []
        for a, m in models.items():
            d = describe_model(m)
            title = {"n": "n (isotropic)"}.get(a, V.AXIS_LABEL.get(a, a))
            rng = f"{d['range'][0]:g} to {d['range'][1]:g} µm" if d["range"] else "not stated"
            body = "".join(
                f"<tr><td>{html.escape(str(s))}</td><td style='text-align:left;padding-right:12px'><b>{v if isinstance(v, str) else format(v, '.10g')}</b></td>"
                f"<td style='text-align:left;color:#6b7a8c'>{html.escape(str(t))}</td></tr>" for s, v, t in d["rows"])
            out.append(
                f"<div style='flex:1 1 300px;min-width:290px'><div class='cx-title'>{html.escape(title)}</div>"
                f"<div class='cx-note'>{html.escape(d['kind'])}</div><div style='font-size:1.02rem;margin:6px 0;color:#1f2d3d'>{d['equation']}</div>"
                f"<table class='cx-kv'>{body}</table><div class='cx-note'>λ in µm · valid range {rng}</div></div>")
        return "<div style='display:flex;flex-wrap:wrap;gap:24px'>" + "".join(out) + "</div>"

    def _ml_draw_surface(self, kind: str) -> None:
        mat, u = self.ml_material, self.ml_surf[kind]
        spec, wl, frame = self._ml_args()
        if kind == "acoustic" and not K.has_elastic(mat):
            for k in ("fig3", "fig2"):
                self._ml_set(u[k], None)
            u["table"].object = ""
            other = [e["name"] for e in self.ml_entries.values() if K.has_elastic(e["material"])
                     and e["name"].split("_")[0] == mat.name.split("_")[0]]
            u["note"].object = ("<div class='cx-note'>No density or stiffness for this material in this library."
                                + (f" Entries that have them: {html.escape(', '.join(other))}." if other else "") + "</div>")
            return
        view = u["view"].value
        u["stretch"].disabled = view == "group"
        f = 1.0 if view == "group" else float(u["stretch"].value)
        try:
            fig3 = V.surface_figure(mat, kind, view, spec, wl, f, sorted(u["waves"].value), u["cut"].value, u["colour"].value, frame)
            fig2 = V.section_figure(mat, kind, view, spec, wl, f, frame)
            rows = V.axis_summary(mat, kind, spec, wl)
        except ValueError as e:
            for k in ("fig3", "fig2"):
                self._ml_set(u[k], None)
            u["table"].object = ""
            u["note"].object = f"<div class='cx-note'><span class='cx-bad'>No surface</span>: {html.escape(str(e))}</div>"
            return
        self._ml_set(u["fig3"], fig3)
        self._ml_set(u["fig2"], fig2)
        head = "".join(f"<th style='text-align:left;padding:2px 14px 2px 0;color:#6b7a8c;font-weight:500'>{html.escape(c)}</th>" for c in rows[0])
        body = "".join("<tr>" + "".join(f"<td style='text-align:left;color:#1f2d3d;padding-right:14px'>{html.escape(str(v))}</td>"
                                        for v in r.values()) + "</tr>" for r in rows)
        u["table"].object = f"<table class='cx-kv'><tr>{head}</tr>{body}</table>"
        t = []
        if f != 1.0:
            t.append(f"<b>Differences between directions and waves are drawn {f:g}× larger</b> (less if a surface would reach the "
                     "origin); hover and tick labels give true values.")
        if kind == "optical":
            axes = len(K.optic_axes(K.crystal_tensor(mat, "eps", wl)))
            t.append({0: "Optically isotropic: both waves have the same index in every direction.", 1: "Uniaxial: one optic axis (dashed).",
                      2: "Biaxial: two optic axes (dashed)."}[axes] + " Absorption is ignored.")
        else:
            t.append("Velocities follow from the tabulated stiffness; the library has no piezoelectric constants, so piezoelectric "
                     "stiffening is not included.")
        if view == "group":
            t.append("Points are the ends of the energy-velocity vectors; folds of the shear sheets are real (phonon focusing). In the "
                     "sections, k lies in the plane and the vector is projected on it." if kind == "acoustic" else
                     "Points are the ends of the ray-velocity vectors, without material dispersion.")
        u["note"].object = "<div class='cx-note'>" + " ".join(t) + "</div>"

    def _ml_draw_polar(self) -> None:
        mat = self.ml_material
        spec, wl, frame = self._ml_args()
        cyl = frame == "cylindrical"
        prop = self.ml_prop.value
        self.ml_plane.disabled = cyl
        normal = "y" if cyl else self.ml_plane.value
        t, T = V.in_plane(mat, prop, spec, wl, normal)
        names = list(V.components(prop, frame))
        if getattr(self, "_ml_reset_comps", True) or self.ml_comps.options != names:
            self._ml_reset_comps = False
            self._ml_loading = True
            try:
                self.ml_comps.value = []
                self.ml_comps.options = names
                self.ml_comps.value = V.default_components(prop, T, frame)
            finally:
                self._ml_loading = False
        chosen = list(self.ml_comps.value)
        self._ml_colours = {k: c for k, c in self._ml_colours.items() if k in chosen}  # a curve keeps its colour while shown
        for k in chosen:
            if k not in self._ml_colours:
                self._ml_colours[k] = next(c for c in V.SLOTS if c not in self._ml_colours.values())
        self._ml_set(self.ml_polar, V.polar_figure(t, T, prop, chosen, normal, frame, self._ml_colours, self.ml_zoom.value) if chosen else None)
        if cyl:
            txt = ("Components along r, φ, z (z = rotation axis, lab y) around a ring in a <b>fixed</b> crystal, at the azimuth φ measured "
                   "from lab +x counter-clockwise seen from above. A resonator is axisymmetric only if these curves are constant. "
                   "Signs of components with an odd number of φ follow the solver frame (docs/cylindrical.md).")
        else:
            _, a, b = V.PLANES[normal]
            txt = (f"Components in axes that turn with the guide: at angle θ the axis called {a} points along {a} cos θ + {b} sin θ, and "
                   f"{normal} stays fixed. " + ("With the wafer plane, z is the direction of a straight guide cut at θ in this wafer "
                                                "and x its in-plane transverse direction." if normal == "y" else ""))
        if prop == "eps" and np.abs(np.imag(K.crystal_tensor(mat, "eps", wl))).max() > 1e-12:
            txt += " Real part shown."
        self.ml_polar_note.object = f"<div class='cx-note'>{txt}</div>"

    def _ml_draw_tensors(self) -> None:
        from .app import card, note

        mat = self.ml_material
        spec, wl, frame = self._ml_args()
        out: list[Any] = [pn.pane.HTML("<div class='cx-note'>Rows and columns are Voigt pairs; the lab tensor is the crystal one turned "
                                       "by the orientation chosen on the left. Blue is negative, red positive.</div>")]
        for p in K.available_properties(mat):
            q = K.PROPERTIES[p]
            fig = V.tensor_figure(mat, p, spec, wl, frame)
            title = f"{q['symbol']}: {q['name']}" + (f" ({q['unit']})" if q["unit"] else "") + (f" at {wl:g} µm" if p == "eps" else "")
            obj = [pn.pane.Plotly(fig, height=int(fig.layout.height), sizing_mode="stretch_width")]
            if p == "d_voigt" and mat.d_info.get("d_reference"):
                obj.append(note(html.escape(str(mat.d_info["d_reference"]))))
            out.append(card("", pn.pane.HTML(f"<b>{title}</b>"), *obj, margin=(6, 0, 10, 0)))
        self.ml_tensors.objects = out

    def _ml_sheet(self) -> str:
        from ..materials.library import FORMAT

        return yaml.safe_dump({"format": FORMAT, "materials": V.data_sheet(self.ml_material)}, sort_keys=False, allow_unicode=True,
                              default_flow_style=None, width=110)

    def _ml_draw_data(self) -> None:
        self.ml_save.filename = f"{self.ml_material.name}.yaml"
        self.ml_yaml.object = f"```yaml\n{self._ml_sheet()}\n```"

    def _ml_download(self):
        return io.StringIO(self._ml_sheet())
