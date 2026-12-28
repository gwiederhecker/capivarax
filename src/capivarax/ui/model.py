"""UI state and I/O without any GUI dependency: inputs, sweeps, jobs, results."""

from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import yaml

C_UM_THZ = 299.792458  # speed of light in um * THz:  f[THz] = C_UM_THZ / wavelength[um]

DEFAULT_INPUT = """\
# x-cut thin-film LiNbO3 ridge on SiO2 (y = wafer normal, z = propagation)
name: x-cut TFLN ridge
geometry:
  domain: {shape: rectangle, center: [0, 0.5], width: 8.0, height: 5.0, material: Air}
  regions:
    - {name: box, shape: rectangle, center: [0, -1.0], width: 8.0, height: 2.0, material: SiO2}
    - {name: slab, shape: rectangle, center: [0, 0.15], width: 8.0, height: 0.3,
       material: LiNbO3, orientation: x-cut-y-prop, mesh_size: 0.04}
    - {name: ridge, shape: trapezoid, center: [0, 0.45], bottom_width: 1.546, top_width: 1.2,
       height: 0.3, material: LiNbO3, orientation: x-cut-y-prop, mesh_size: 0.04}
  mesh: {size: 0.25}
wavelength: 1.55
solver:
  num_modes: 4
  element: {family: N1curl, degree: 2}
output:
  directory: out
  fields: {grid: [161, 101]}
"""


# ----------------------------------------------------------------------------- input
def parse_input(text: str) -> dict[str, Any]:
    cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise ValueError("the input must be a YAML mapping")
    return cfg


def dump_input(cfg: dict[str, Any]) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=100)


def validate_input(cfg: dict[str, Any]) -> list[str]:
    """Problems found by the package's JSON Schema (empty list = valid, or jsonschema missing)."""
    try:
        import jsonschema
    except ImportError:  # pragma: no cover
        return []
    from importlib import resources

    schema = json.loads(resources.files("capivarax").joinpath("schema/input.schema.json").read_text("utf-8"))
    v = jsonschema.Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}" for e in v.iter_errors(cfg)]


def wavelengths_of(cfg: dict[str, Any]) -> list[float]:
    """The wavelengths of an input: a number, a list, or ``{start, stop, step}`` (inclusive stop)."""
    wl = cfg.get("wavelength", cfg.get("wavelengths"))
    if wl is None:
        return []
    if isinstance(wl, dict):
        a, b, h = float(wl["start"]), float(wl["stop"]), float(wl["step"])
        n = int(np.floor((b - a) / h + 1e-9)) + 1
        return [float(f"{a + i * h:.10g}") for i in range(max(n, 1))]
    return [float(w) for w in (wl if isinstance(wl, (list, tuple)) else [wl])]


def sweep_wavelengths(start_um: float, stop_um: float, n: int, spacing: str = "wavelength") -> list[float]:
    """``n`` vacuum wavelengths from ``start`` to ``stop`` (um), uniform in wavelength or in frequency."""
    n = max(int(n), 1)
    if n == 1:
        return [float(start_um)]
    if spacing == "frequency":
        f = np.linspace(C_UM_THZ / start_um, C_UM_THZ / stop_um, n)
        wl = C_UM_THZ / f
    elif spacing == "wavelength":
        wl = np.linspace(start_um, stop_um, n)
    else:
        raise ValueError("spacing must be 'wavelength' or 'frequency'")
    return [float(f"{w:.10g}") for w in wl]


def library_of(cfg: dict[str, Any], base_dir: str | None = None):
    """The material library an input resolves to (same code path as the runner)."""
    from ..runner import _library

    return _library(cfg, base_dir or os.getcwd())


def region_list(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    g = cfg.get("geometry", {}) or {}
    out = []
    if "domain" in g:
        out.append({"name": g["domain"].get("name", "domain"), **g["domain"]})
    for i, r in enumerate(g.get("regions", []) or []):
        out.append({"name": r.get("name", f"region{i + 1}"), **r})
    return out


def set_region(cfg: dict[str, Any], name: str, **changes: Any) -> dict[str, Any]:
    """Return a copy of ``cfg`` with keys of region ``name`` changed (``None`` removes a key)."""
    cfg = copy.deepcopy(cfg)
    g = cfg["geometry"]
    targets = [g["domain"]] if g["domain"].get("name", "domain") == name else []
    targets += [r for i, r in enumerate(g.get("regions", []) or []) if r.get("name", f"region{i + 1}") == name]
    if not targets:
        raise KeyError(name)
    for t in targets:
        for k, v in changes.items():
            if v is None:
                t.pop(k, None)
            else:
                t[k] = v
    return cfg


# ----------------------------------------------------------------------------- jobs
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def new_run_dir(workspace: str, cfg: dict[str, Any]) -> str:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = _SAFE.sub("_", str(cfg.get("name") or "run")).strip("_")[:40] or "run"
    d = os.path.join(os.path.abspath(workspace), "runs", f"{stamp}_{base}")
    os.makedirs(d, exist_ok=False)
    return d


def write_run_input(run_dir: str, cfg: dict[str, Any]) -> str:
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("output", {})
    cfg["output"]["directory"] = "out"
    path = os.path.join(run_dir, "input.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dump_input(cfg))
    return path


@dataclass
class Job:
    """A ``capivarax`` CLI call in a subprocess, with its output collected line by line."""

    args: list[str]
    cwd: str
    kind: str = "run"
    log: list[str] = field(default_factory=list)
    returncode: int | None = None
    proc: subprocess.Popen | None = None
    started: float = 0.0

    def start(self) -> "Job":
        import time

        self.started = time.time()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "capivarax.cli", *self.args], cwd=self.cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, creationflags=flags,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        return self

    def _pump(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            self.log.append(line.rstrip("\n"))
        self.returncode = self.proc.wait()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.returncode is None

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def cancel(self) -> None:
        if self.running and self.proc:
            self.proc.terminate()

    def wait(self, timeout: float | None = None) -> int | None:
        if self.proc:
            self.proc.wait(timeout)
            import time

            t0 = time.time()
            while self.returncode is None and time.time() - t0 < 5:
                time.sleep(0.01)
        return self.returncode


def start_run(workspace: str, cfg: dict[str, Any]) -> tuple[Job, str]:
    run_dir = new_run_dir(workspace, cfg)
    write_run_input(run_dir, cfg)
    return Job(["run", "input.yaml"], run_dir, "run").start(), run_dir


def start_mesh(workspace: str, cfg: dict[str, Any], folder: str = "_mesh_preview") -> tuple[Job, str]:
    d = os.path.join(os.path.abspath(workspace), "runs", folder)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "input.yaml"), "w", encoding="utf-8") as fh:
        fh.write(dump_input(cfg))
    out = os.path.join(d, "mesh.npz")
    if os.path.exists(out):
        os.remove(out)
    return Job(["mesh", "input.yaml", "--out", "mesh.npz"], d, "mesh").start(), out


def load_mesh(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


# ----------------------------------------------------------------------------- results
def find_results(workspace: str, max_depth: int = 4) -> list[str]:
    """``results.json`` files under ``workspace``, newest first."""
    root = os.path.abspath(workspace)
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath[len(root):].count(os.sep) >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
        if "results.json" in filenames:
            found.append(os.path.join(dirpath, "results.json"))
    return sorted(found, key=os.path.getmtime, reverse=True)


def _real(v: Any) -> float | None:
    """A plotting scalar from a results value: numbers as they are, ``[re, im]`` pairs -> re."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(t, (int, float)) for t in v):
        return float(v[0])
    return None


#: keys that identify a mode across a sweep, in order of preference (the first present is used)
BRANCH_KEYS = ("track_id", "branch", "family", "tracked_index", "index")
#: keys never offered as plot quantities
_NOT_QUANTITIES = {"index", "track_id", "branch", "family", "tracked_index", "wavelength_um", "k0_per_um"}


# dispersion-table columns that D_int needs (resonator_at): present in every tracked run's results.json
RESONATOR_TABLE_KEYS = ("omega_rad_per_s", "beta_per_m", "beta1_s_per_m", "beta2_ps2_per_km", "beta3_ps3_per_km")


class Results:
    """A ``results.json`` and the field files next to it."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.dir = os.path.dirname(self.path)
        with open(self.path, encoding="utf-8") as fh:
            self.data: dict[str, Any] = json.load(fh)

    @property
    def name(self) -> str:
        return self.data.get("name") or os.path.basename(os.path.dirname(self.dir)) or self.path

    @property
    def input(self) -> dict[str, Any]:
        return self.data.get("input", {})

    @property
    def solves(self) -> list[dict[str, Any]]:
        return self.data.get("solves", [])

    def summary(self) -> str:
        m = self.data.get("mesh", {})
        el = m.get("element", {})
        wls = [s.get("wavelength_um") for s in self.solves if "wavelength_um" in s]
        if not wls and self.is_dispersion_run():
            wls = [float(w) for w in self.dispersion["table"].get("wavelength_um", [])]
        n = len(wls) if self.is_dispersion_run() else len(self.solves)
        parts = [f"**{self.name}**", f"{n} wavelength(s)" + (", tracked dispersion run" if self.is_dispersion_run() else "")]
        if wls:
            parts.append(f"wavelength {min(wls):.6g} to {max(wls):.6g} um" if len(wls) > 1 else f"wavelength {wls[0]:.6g} um")
        if m:
            parts.append(f"{m.get('num_cells', '?')} cells, {m.get('num_dofs', '?')} dofs, {el.get('family', '')} degree {el.get('degree', '')}")
        if "elapsed_s" in self.data:
            parts.append(f"{self.data['elapsed_s']:.1f} s")
        text = " · ".join(parts)
        if self.dispersion and self.dispersion.get("warning"):
            text += f"\n\n**Solver warning:** {self.dispersion['warning']}"
        return text

    def mode_rows(self) -> list[dict[str, Any]]:
        """One flat row per (solve, mode) with the scalar quantities, for a table."""
        rows = []
        for si, s in enumerate(self.solves):
            for mi, md in enumerate(s.get("modes", [])):
                row: dict[str, Any] = {"solve": si, "mode": md.get("index", mi)}
                if "wavelength_um" in s:
                    row["wavelength_um"] = s["wavelength_um"]
                if "beta_per_um" in s:
                    row["beta_fixed_per_um"] = s["beta_per_um"]
                for k, v in md.items():
                    if k in ("index", "wavelength_um"):
                        continue
                    if k == "neff" and isinstance(v, (list, tuple)):
                        row["neff"] = v[0]
                        row["neff_imag"] = v[1]
                        continue
                    if k == "azimuthal_order" and isinstance(v, (list, tuple)):  # cylindrical: complex m
                        row["m"] = v[0]
                        row["m_imag"] = v[1]
                        continue
                    r = _real(v)
                    if r is not None:
                        row[k] = r
                    elif isinstance(v, str):
                        row[k] = v
                rows.append(row)
        if not rows and self.is_dispersion_run():
            tab = self.dispersion["table"]
            keys = [k for k, v in tab.items() if isinstance(v, list)]
            for i in range(len(tab.get("wavelength_um", []))):
                row = {"solve": i, "mode": self.dispersion.get("track_mode", 0)}
                row.update({k: _real(tab[k][i]) for k in keys if i < len(tab[k])})
                rows.append(row)
        return rows

    def field_file(self, solve: int, mode: int) -> str | None:
        """Sampled-field file of a table row (``solve`` is the row's wavelength index in dispersion runs)."""
        if not self.solves and self.is_dispersion_run():
            files = self.dispersion.get("field_files") or []
            return os.path.join(self.dir, files[solve]) if solve < len(files) else None
        md = self._mode(solve, mode)
        fn = md.get("field_file") if md else None
        return os.path.join(self.dir, fn) if fn else None

    def fem_file(self, solve: int, mode: int) -> str | None:
        """Native FEM field file (``fem_*.npz``, :mod:`capivarax.femfield`) of a table row, if written."""
        if not self.solves and self.is_dispersion_run():
            files = self.dispersion.get("fem_files") or []
            fn = files[solve] if solve < len(files) else None
        else:
            md = self._mode(solve, mode)
            fn = md.get("fem_file") if md else None
        p = os.path.join(self.dir, fn) if fn else None
        return p if p and os.path.exists(p) else None

    @property
    def symmetry(self) -> dict[str, Any] | None:
        s = self.data.get("symmetry")
        return s if isinstance(s, dict) and s.get("planes") else None

    def fields(self, solve: int, mode: int, unfold: bool = True) -> dict[str, np.ndarray] | None:
        """Sampled fields of a row, mirrored onto the full cross-section for symmetry-reduced solves."""
        ff = self.field_file(solve, mode)
        if not ff or not os.path.exists(ff):
            return None
        f = load_fields(ff)
        if unfold and self.symmetry:
            from ..symmetry import unfold as _unfold

            f = _unfold(f, self.symmetry)
        return f

    def info_rows(self) -> list[tuple[str, str]]:
        """Label/value pairs describing the discretisation and the eigen-solve."""
        m, sv = self.data.get("mesh", {}), self.data.get("solver", {})
        el = m.get("element", {})
        rows: list[tuple[str, str]] = []

        def add(label: str, val: Any, fmt: str = "{}") -> None:
            if val is not None and val != "":
                rows.append((label, fmt.format(val)))

        add("Element", f"{el.get('family', '?')} degree {el.get('degree', '?')} × Lagrange" if el else None)
        add("Triangles", m.get("num_cells"), "{:,}")
        add("Vertices", m.get("num_vertices"), "{:,}")
        add("Geometric order", m.get("geometric_order"))
        add("Degrees of freedom", m.get("num_dofs"), "{:,}")
        add("  transverse e_t (Nedelec)", m.get("num_dofs_transverse"), "{:,}")
        add("  longitudinal e_z (Lagrange)", m.get("num_dofs_longitudinal"), "{:,}")
        add("  constrained by walls", m.get("num_constrained_dofs"), "{:,}")
        add("Eigenproblem", sv.get("eigenproblem"))
        if sv.get("boundary"):
            add("Boundary", ", ".join(f"{k}: {v.upper()}" for k, v in sv["boundary"].items()))
        if self.symmetry:
            add("Symmetry", ", ".join(f"plane ⟂ {a}: {k.upper()}" for a, k in self.symmetry["planes"].items())
                + f" (1/{self.symmetry['factor']} of the domain solved)")
        if sv.get("pml"):
            pm = sv["pml"]
            add("PML", f"{pm.get('thickness_um')} µm, order {pm.get('order')}, R = {pm.get('reflection'):.0e}, "
                f"sides {', '.join(pm.get('sides', []))}, sigma0 = {pm.get('sigma0') or 0:.3g}")
        add("Tolerance", sv.get("tolerance"), "{:.0e}")
        add("Shift n_target", sv.get("n_target") if sv.get("n_target") is not None else ("1.001 × max index" if sv else None))
        times = [s["solve_time_s"] for s in self.solves if "solve_time_s" in s]
        if times:
            add("Eigen-solve time", f"{np.mean(times):.2f} s per wavelength")
        add("Total time", self.data.get("elapsed_s"), "{:.1f} s")
        res = [md.get("residual") for s in self.solves for md in s.get("modes", []) if md.get("residual") is not None]
        if res:
            add("Largest residual", max(res), "{:.1e}")
        add("capivarax version", self.data.get("code_version"))
        return rows

    def _mode(self, solve: int, mode: int) -> dict[str, Any] | None:
        try:
            modes = self.solves[solve]["modes"]
        except (IndexError, KeyError):
            return None
        for i, md in enumerate(modes):
            if md.get("index", i) == mode:
                return md
        return None

    def regions(self, solve: int = 0) -> list[dict[str, Any]]:
        return self.solves[solve].get("regions", []) if self.solves else []

    # ---- dispersion
    def branch_key(self) -> str:
        for k in BRANCH_KEYS:
            if any(k in md for s in self.solves for md in s.get("modes", [])):
                return k
        return "index"

    def series(self) -> dict[str, dict[str, np.ndarray]]:
        """Per mode branch: arrays of every numeric per-mode quantity versus wavelength.

        Modes are grouped by the first of :data:`BRANCH_KEYS` the solver wrote (a tracked
        branch id once mode tracking exists, otherwise the sorted mode index).  If the
        results carry a precomputed ``dispersion`` block (``{"branches": {name: {key: [..]}}}``)
        its arrays are merged in, so derived quantities (beta2, D, ...) are shown exactly as
        the solver computed them.
        """
        key = self.branch_key()
        acc: dict[str, dict[str, list[float]]] = {}
        qty_keys: set[str] = set()
        for si, s in enumerate(self.solves):
            wl = s.get("wavelength_um")
            for i, md in enumerate(s.get("modes", [])):
                w = md.get("wavelength_um", wl)
                if w is None:
                    continue
                b = str(md.get(key, i))
                for k, v in md.items():
                    if k not in _NOT_QUANTITIES and _real(v) is not None:
                        qty_keys.add(k)
                acc.setdefault(b, {"_rows": []})["_rows"].append((float(w), md, si, md.get("index", i)))
        out: dict[str, dict[str, np.ndarray]] = {}
        for b, d in acc.items():
            rows = sorted(d["_rows"], key=lambda t: t[0])
            arr = {"wavelength_um": np.array([t[0] for t in rows])}
            for k in sorted(qty_keys):
                arr[k] = np.array([(_real(t[1].get(k)) if _real(t[1].get(k)) is not None else np.nan) for t in rows])
            if "neff" in qty_keys:
                arr["neff_imag"] = np.array([t[1]["neff"][1] if isinstance(t[1].get("neff"), (list, tuple)) else np.nan
                                             for t in rows])
            arr["frequency_THz"] = C_UM_THZ / arr["wavelength_um"]
            arr.update(_point_ids([t[2] for t in rows], [t[3] for t in rows], tracked=False))
            out[b] = arr
        disp = self.data.get("dispersion")
        if isinstance(disp, dict) and isinstance(disp.get("table"), dict):
            # Tracked dispersion run: one branch, arrays computed by the solver (capivarax.dispersion).
            tab = {}
            for k, v in disp["table"].items():
                try:
                    a = np.asarray(v, float)
                except (TypeError, ValueError):
                    continue
                if a.ndim == 1:
                    tab[k] = a
            if "wavelength_um" in tab:
                tab.setdefault("frequency_THz", C_UM_THZ / tab["wavelength_um"])
                n = len(tab["wavelength_um"])
                tab.update(_point_ids(range(n), [int(disp.get("track_mode", 0))] * n, tracked=True))
                out[f"tracked mode {disp.get('track_mode', 0)}"] = tab
        return dict(sorted(out.items(), key=lambda kv: (len(kv[0]), kv[0])))

    def quantities(self) -> list[str]:
        """Plot quantities available in this result, most useful first."""
        keys: set[str] = set()
        for d in self.series().values():
            keys.update(k for k, a in d.items() if k not in ("wavelength_um", "frequency_THz", *POINT_ID_KEYS)
                        and np.isfinite(a).any())
        first = [k for k in ("neff", "group_index", "beta2_ps2_per_km", "D_ps_per_nm_km", "beta3_ps3_per_km",
                             "beta4_ps4_per_km", "gamma_per_W_per_m", "loss_dB_per_cm", "effective_area_um2",
                             "te_fraction", "overlap_with_previous") if k in keys]
        return first + sorted(keys - set(first) - {"omega_rad_per_s"})

    def point_files(self, solve: int, mode: int, tracked: bool = False) -> tuple[str | None, str | None]:
        """``(fem_file, grid_file)`` of a point of :meth:`series` (its ``_solve``, ``_mode``, ``_tracked``),
        each ``None`` when it was not saved.  Tracked points index ``dispersion.fem_files`` / ``field_files``."""
        if tracked:
            d = self.dispersion or {}
            out = []
            for key in ("fem_files", "field_files"):
                files = d.get(key) or []
                fn = files[solve] if 0 <= solve < len(files) else None
                p = os.path.join(self.dir, fn) if fn else None
                out.append(p if p and os.path.exists(p) else None)
            return out[0], out[1]
        if not self.solves:
            return None, None
        ff = self.field_file(solve, mode)
        return self.fem_file(solve, mode), (ff if ff and os.path.exists(ff) else None)

    def point_view(self, solve: int, mode: int, tracked: bool = False, unfold: bool = True,
                   level: int | None = None) -> dict[str, np.ndarray] | None:
        """Mesh view (as :func:`mesh_view`) of a dispersion point, from its native FEM file when
        there is one (:func:`fem_view`), else from the triangulation copy in its grid file."""
        fem, grid = self.point_files(solve, mode, tracked)
        sym = self.symmetry if unfold else None
        if fem:
            return fem_view(fem, sym, level)
        if grid:
            f = load_fields(grid)
            if sym:
                from ..symmetry import unfold as _unfold

                f = _unfold(f, sym)
            return mesh_view(f)
        return None

    @property
    def dispersion(self) -> dict[str, Any] | None:
        d = self.data.get("dispersion")
        return d if isinstance(d, dict) else None

    def resonator(self) -> dict[str, Any] | None:
        d = self.dispersion
        r = d.get("resonator") if d else None
        return r if isinstance(r, dict) and r.get("mu") is not None else None

    def is_dispersion_run(self) -> bool:
        return bool(self.dispersion and self.dispersion.get("table"))

    def pump_range(self) -> tuple[float, float] | None:
        """Swept wavelength band (um) of a tracked dispersion run: where a pump can be placed."""
        t = self.dispersion.get("table") if self.is_dispersion_run() else None
        if not t or not all(k in t for k in RESONATOR_TABLE_KEYS):
            return None
        wl = np.asarray(t.get("wavelength_um", []), float)
        wl = wl[np.isfinite(wl)]
        return (float(wl.min()), float(wl.max())) if len(wl) >= 4 else None

    def resonator_defaults(self) -> dict[str, float]:
        """Pump, ring radius and mu_max of the run's own D_int, or sensible ones when the run had none
        (band centre, 100 um, 100)."""
        lo, hi = self.pump_range() or (np.nan, np.nan)
        res = self.resonator() or {}
        L = res.get("round_trip_length_um")
        return {"pump_wavelength_um": float(res.get("pump_wavelength_um", (lo + hi) / 2)),
                "radius_um": float(L) / (2 * np.pi) if L else 100.0,
                "mu_max": int(len(res["mu"]) // 2) if res.get("mu") else 100}

    def resonator_at(self, pump_wavelength_um: float, radius_um: float, mu_max: int = 100) -> dict[str, Any]:
        """D_1..D_3 and D_int(mu) recomputed from the saved sweep for another pump or ring radius,
        without solving again (:func:`capivarax.dispersion.resonator_dispersion` on the stored
        table: values between sweep samples come from cubic splines of beta(omega) and beta_k).
        The pump is clamped to the swept band; ``clamped`` in the result says when that happened."""
        from ..dispersion import resonator_dispersion

        band = self.pump_range()
        if band is None:
            raise ValueError("D_int needs a tracked dispersion run with at least 4 wavelengths")
        eps = 1e-9 * (band[1] - band[0])  # stay inside the band after the um -> rad/s round trip
        p = float(min(max(float(pump_wavelength_um), band[0] + eps), band[1] - eps))
        t = self.dispersion["table"]
        keys = RESONATOR_TABLE_KEYS + tuple(k for k in ("gamma_per_W_per_m", "group_index") if k in t)
        tab = {k: np.asarray(t[k], float) for k in keys}
        o = np.argsort(tab["omega_rad_per_s"])
        tab = {k: v[o] for k, v in tab.items()}
        out = resonator_dispersion(tab, p, radius_um=float(radius_um), mu_max=int(mu_max))
        out["clamped"] = abs(p - float(pump_wavelength_um)) > 2 * eps
        return out


def dof_estimate(num_vertices: int, num_cells: int, family: str = "N1curl", degree: int = 2,
                 holes: int = 0) -> dict[str, int]:
    """DOF counts of the mixed space on a triangulation (Euler: edges = V + T - 1 + holes).

    N1curl degree k: k per edge + k(k-1) per cell, with Lagrange k.  N2curl degree k: (k+1) per
    edge + (k+1)(k-1) per cell, with Lagrange k+1.  Counts are before boundary conditions.
    """
    V, T = int(num_vertices), int(num_cells)
    E = V + T - 1 + holes
    k = int(degree)
    if family == "N2curl":
        ned, p = (k + 1) * E + (k + 1) * (k - 1) * T, k + 1
    else:
        ned, p = k * E + k * (k - 1) * T, k
    lag = V + (p - 1) * E + (p - 1) * (p - 2) // 2 * T
    return {"edges": E, "transverse": ned, "longitudinal": lag, "total": ned + lag}


def load_fields(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


#: per-point identifiers that :meth:`Results.series` adds to every branch (not plot quantities)
POINT_ID_KEYS = ("_solve", "_mode", "_tracked")


def _point_ids(solves, modes, tracked: bool) -> dict[str, np.ndarray]:
    solves = np.asarray(list(solves), float)
    return {"_solve": solves, "_mode": np.asarray(list(modes), float),
            "_tracked": np.full(len(solves), 1.0 if tracked else 0.0)}


def fem_view(path: str, symmetry: dict[str, Any] | None = None, level: int | None = None) -> dict[str, np.ndarray]:
    """A native FEM field file (``fem_*.npz``, :mod:`capivarax.femfield`) as a mesh view (the dict of
    :func:`mesh_view`): every cell split into ``level**2`` sub-triangles (default: the degree) with
    the field evaluated by its own FEM interpolation, region outlines from the gmsh cells, and the
    cross-section mirrored back to full size for symmetry-reduced solves."""
    from ..femfield import FEMField
    from ..meshfields import region_edges

    ff = FEMField.load(path)
    X, Y, tri, vals = ff.refine(level)
    v: dict[str, np.ndarray] = {"x": np.asarray(X, float), "y": np.asarray(Y, float), "tri": np.asarray(tri, np.int64)}
    npc = len(X) // max(len(ff.cells), 1)
    v["tag"] = np.repeat(ff.cell_tag, npc)
    v.update({k: np.asarray(a) for k, a in vals.items()})
    nodes = np.asarray(ff.data.get("mesh_nodes", np.zeros((0, 2))), float)
    mc = np.asarray(ff.data.get("mesh_cells", np.zeros((0, 3))), np.int64)
    v["edges"] = region_edges(nodes[:, :2], mc[:, :3], ff.cell_tag) if len(mc) else np.zeros((0, 2, 2))
    v["void"] = np.zeros((0, 3, 2))
    if "axis" in ff.meta and frame_of(ff) == "cylindrical":
        v["cyl_axis"] = float(ff.meta["axis"])
    if symmetry and symmetry.get("planes"):
        from ..components import frame_of
        from ..symmetry import parity

        xc, yc = symmetry["center"]
        for axis, kind in symmetry["planes"].items():
            j, c0 = (0, xc) if axis == "x" else (1, yc)
            key, other = ("x", "y") if axis == "x" else ("y", "x")
            n = len(v[key])
            v[key] = np.concatenate([v[key], 2 * c0 - v[key]])
            v[other] = np.concatenate([v[other], v[other]])
            v["tri"] = np.concatenate([v["tri"], v["tri"][:, ::-1] + n])
            v["tag"] = np.concatenate([v["tag"], v["tag"]])
            for k, par in parity(axis, kind, frame_of(ff)).items():
                if k in v:
                    v[k] = np.concatenate([v[k], par * v[k]])
            if len(v["edges"]):
                m = np.array(v["edges"], float)
                m[..., j] = 2 * c0 - m[..., j]
                both = np.concatenate([v["edges"], m])
                span = np.ptp(both[..., j]) or 1.0  # the symmetry wall is not a boundary of the full section
                v["edges"] = both[~np.all(np.abs(both[..., j] - c0) < 1e-9 * span, axis=1)]
    return v


def mesh_view(f: dict[str, np.ndarray] | None) -> dict[str, np.ndarray] | None:
    """The triangulation copy of sampled fields (``mesh_*`` arrays written by the runner) as a field
    dict with the usual names (``x``, ``y`` per point, ``Ex`` ..., ``ux`` ...) plus ``tri``, ``tag``,
    ``edges`` and ``void``; ``None`` for files written before the solver stored it."""
    if not f or "mesh_tri" not in f:
        return None
    v: dict[str, np.ndarray] = {"x": np.real(f["mesh_x"]).astype(float), "y": np.real(f["mesh_y"]).astype(float),
                                "tri": np.asarray(f["mesh_tri"], np.int64), "tag": np.asarray(f["mesh_tag"]),
                                "edges": np.asarray(f.get("mesh_edges", np.zeros((0, 2, 2))), float),
                                "void": np.asarray(f.get("mesh_void", np.zeros((0, 3, 2))), float)}
    if "cyl_axis" in f:
        v["cyl_axis"] = float(np.real(f["cyl_axis"]))
    for k in ALL_COMPONENTS:
        if "mesh_" + k in f:
            v[k] = f["mesh_" + k]
    return v


FIELD_QUANTITIES = ["|E|", "|E|^2", "|Et|", "Sz", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
#: cylindrical coordinates (r, phi, z): E_t is the part in the mesh plane (E_r, E_z), S_phi the azimuthal flux
FIELD_QUANTITIES_CYL = ["|E|", "|E|^2", "|Et|", "Sphi", "Er", "Ephi", "Ez", "Hr", "Hphi", "Hz"]
ALL_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "ux", "uy", "uz",
                  "Er", "Ephi", "Hr", "Hphi", "ur", "uphi")


def frame_of(f: Any) -> str:
    """``cartesian`` or ``cylindrical`` (components ``Er, Ephi, Ez``, ...) for sampled fields."""
    from ..components import frame_of as _frame_of

    return _frame_of(f)


def field_quantities(frame: str = "cartesian") -> list[str]:
    return FIELD_QUANTITIES_CYL if frame == "cylindrical" else FIELD_QUANTITIES


def roles(name: str, frame: str) -> tuple[str, str, str]:
    """Component names along mesh x, mesh y and propagation (z, or phi in cylindrical coordinates)."""
    from ..components import mesh_order

    return mesh_order(name, frame)


def poynting(f: dict[str, np.ndarray]) -> np.ndarray:
    """Time-averaged flux along the propagation direction (S_z, or S_phi = 0.5 Re(E_z H_r* - E_r H_z*)
    in cylindrical coordinates), with H stored as Z0*H (units of 1/Z0)."""
    fr = frame_of(f)
    e1, e2, _ = roles("E", fr)
    h1, h2, _ = roles("H", fr)
    s = 0.5 * np.real(f[e1] * np.conj(f[h2]) - f[e2] * np.conj(f[h1]))
    return -s if fr == "cylindrical" else s  # (r, z, phi) is left-handed: see capivarax.components
PARTS = ["abs", "aligned", "real", "imag", "phase"]


def phase_aligned(a: np.ndarray) -> np.ndarray:
    """``Re(a e^{-i phi0})`` with ``phi0`` the phase at the peak of ``|a|``: the real-valued shape of a component.

    The solver fixes one global phase per mode (largest dof real), so transverse and longitudinal
    components sit 90 degrees apart and the plain real part of one of them is numerically zero.
    """
    k = np.nanargmax(np.abs(np.nan_to_num(a)))
    v = a.ravel()[k]
    return np.real(a * (np.conj(v) / abs(v))) if abs(v) > 0 else np.real(a)


def field_quantity(f: dict[str, np.ndarray], quantity: str, part: str = "abs") -> np.ndarray:
    """A 2D array to display from sampled fields (E and Z0*H, as written by the runner).

    ``part`` (components only): abs, aligned (see :func:`phase_aligned`), real, imag, phase.
    """
    e1, e2, e3 = roles("E", frame_of(f))
    if quantity == "|E|^2":
        return np.abs(f[e1]) ** 2 + np.abs(f[e2]) ** 2 + np.abs(f[e3]) ** 2
    if quantity == "|E|":
        return np.sqrt(np.abs(f[e1]) ** 2 + np.abs(f[e2]) ** 2 + np.abs(f[e3]) ** 2)
    if quantity == "|Et|":
        return np.sqrt(np.abs(f[e1]) ** 2 + np.abs(f[e2]) ** 2)
    if quantity in ("Sz", "Sphi"):  # time-averaged Poynting flux along the propagation direction
        return poynting(f)
    a = f[quantity]
    return {"abs": np.abs, "aligned": phase_aligned, "real": np.real, "imag": np.imag, "phase": np.angle}[part](a)


# ----------------------------------------------------------------------------- acoustic (elastic) modes
ACOUSTIC_FAMILIES = {"L": "longitudinal (n = 0)", "T": "torsional (n = 0)", "F": "flexural (n = 1)"}


def backward_sbs_wavenumber(neff: float, wavelength_um: float) -> float:
    """Acoustic wavenumber of backward Brillouin scattering, q = 2 beta = 4 pi n_eff / lambda (1/um)."""
    return 4 * np.pi * float(neff) / float(wavelength_um)


# Physics-specific parts of an input.  Name, materials and geometry are shared by both solvers.
OPTICAL_KEYS = ("wavelength", "wavelengths", "dispersion")
OPTICAL_GEOMETRY_KEYS = ("pml", "twist", "symmetry", "clip")
ACOUSTIC_KEYS = ("wavenumber", "wavenumbers", "azimuthal_order")
ACOUSTIC_GEOMETRY_KEYS = ("pml",)  # each solver keeps its own PML (thickness and strength differ)
DEFAULT_SETTINGS: dict[str, dict[str, Any]] = {
    "optical": {"wavelength": 1.55,
                "solver": {"num_modes": 4, "element": {"family": "N1curl", "degree": 2}},
                "output": {"fields": {"grid": [161, 101]}}},
    "acoustic": {"wavenumber": {"start": 0.5, "stop": 12.0, "step": 0.5},
                 "solver": {"num_modes": 12, "element": {"degree": 2}, "boundary": "free"},
                 "output": {"fields": {"grid": [121, 121]}}},
}


def physics_of(cfg: dict[str, Any]) -> str:
    """``'acoustic'`` or ``'optical'`` (the default when ``physics`` is absent)."""
    return "acoustic" if str(cfg.get("physics", "optical")).lower() == "acoustic" else "optical"


def physics_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """The part of ``cfg`` that belongs to its solver only (wavelengths or wavenumbers, solver,
    output, and the solver's own geometry keys: PML / twist / symmetry for optics, PML for
    acoustics), to be restored later."""
    phys = physics_of(cfg)
    keys = OPTICAL_KEYS if phys == "optical" else ACOUSTIC_KEYS
    out: dict[str, Any] = {k: copy.deepcopy(cfg[k]) for k in (*keys, "solver", "output") if k in cfg}
    g = cfg.get("geometry") or {}
    geo = {k: copy.deepcopy(g[k]) for k in (OPTICAL_GEOMETRY_KEYS if phys == "optical" else ACOUSTIC_GEOMETRY_KEYS)
           if k in g}
    if geo:
        out["geometry"] = geo
    return out


def convert_physics(cfg: dict[str, Any], target: str, saved: dict[str, Any] | None = None) -> dict[str, Any]:
    """``cfg`` rewritten for the ``target`` solver (``'optical'`` or ``'acoustic'``).

    Name, materials and geometry are kept; the settings of the other solver are dropped and the
    target's settings are taken from ``saved`` (a :func:`physics_settings` of an earlier input
    for that solver) or from :data:`DEFAULT_SETTINGS`.  So an acoustic example can be solved
    optically (and back) without editing the YAML by hand."""
    target = "acoustic" if target in ("acoustic", "mechanical") else "optical"
    out = copy.deepcopy(cfg)
    for k in (*OPTICAL_KEYS, *ACOUSTIC_KEYS, "chi2", "physics", "solver"):
        out.pop(k, None)
    directory = (cfg.get("output") or {}).get("directory")
    out.pop("output", None)
    g = out.get("geometry")
    if isinstance(g, dict):
        for k in OPTICAL_GEOMETRY_KEYS:
            g.pop(k, None)
    settings = copy.deepcopy(saved) if saved else copy.deepcopy(DEFAULT_SETTINGS[target])
    geo = settings.pop("geometry", None)
    if geo and isinstance(g, dict):
        g.update(geo)
    if directory and isinstance(settings.get("output"), dict):
        settings["output"] = {"directory": directory,
                              **{k: v for k, v in settings["output"].items() if k != "directory"}}
    # readable key order: name, physics, materials, geometry, ..., then the solver settings
    ordered: dict[str, Any] = {"name": out.pop("name")} if "name" in out else {}
    if target == "acoustic":
        ordered["physics"] = "acoustic"
    ordered.update(out)
    ordered.update(settings)
    coords = (ordered.get("geometry") or {}).get("coordinates")
    cyl = str(coords if isinstance(coords, str) else (coords or {}).get("system", "")).lower() == "cylindrical"
    if target == "acoustic" and cyl and "azimuthal_order" not in ordered:
        ordered.pop("wavenumber", None)  # axisymmetric resonator: the input is the azimuthal order
        ordered["azimuthal_order"] = 10
    if target == "acoustic" and not cyl and "wavenumber" not in ordered and "azimuthal_order" in ordered:
        ordered["wavenumber"] = DEFAULT_SETTINGS["acoustic"].get("wavenumber", 11.0)
        ordered.pop("azimuthal_order")
    return ordered


def orders_of(spec: Any) -> list[float]:
    """Values of a wavenumber or azimuthal-order input: number, list or ``{start, stop, step}``."""
    if isinstance(spec, dict):
        a, b, st = float(spec["start"]), float(spec["stop"]), float(spec.get("step", 1))
        n = int(np.floor((b - a) / st + 1e-9)) + 1 if st else 1
        return [a + i * st for i in range(max(n, 1))]
    return [float(v) for v in np.atleast_1d(spec)]


def acoustic_input(cfg: dict[str, Any], wavenumber: Any, num_modes: int = 12, degree: int = 2,
                   boundary: Any = "free", frequency_target_GHz: float | None = None,
                   grid: tuple[int, int] | None = (121, 121), pml: dict[str, Any] | None = None,
                   key: str = "wavenumber") -> dict[str, Any]:
    """An acoustic run from the current (optical) input: same name, materials and geometry, with
    ``physics: acoustic``, the wavenumber(s) and elastic solver settings.  Optical-only keys
    (wavelength, dispersion, twist, symmetry, Nedelec element, the optical PML) are dropped;
    ``pml`` (a ``geometry.pml`` block) adds the acoustic PML."""
    name = str(cfg.get("name") or "run")
    out: dict[str, Any] = {"name": name if cfg.get("physics") == "acoustic" else f"{name} (acoustic)",
                           "physics": "acoustic"}
    if cfg.get("materials"):
        out["materials"] = copy.deepcopy(cfg["materials"])
    g = copy.deepcopy(cfg.get("geometry") or {})
    for k in ("pml", "twist", "symmetry", "clip"):
        g.pop(k, None)
    if pml:
        g["pml"] = copy.deepcopy(pml)
    out["geometry"] = g
    out[key] = wavenumber  # "wavenumber" (q, 1/um) or "azimuthal_order" (m, cylindrical coordinates)
    acoustic = physics_of(cfg) == "acoustic"
    s: dict[str, Any] = copy.deepcopy(cfg.get("solver") or {}) if acoustic else {}  # keeps e.g. solver.center
    s.update({"num_modes": int(num_modes), "element": {"degree": int(degree)}, "boundary": copy.deepcopy(boundary)})
    if frequency_target_GHz:
        s["frequency_target_GHz"] = float(frequency_target_GHz)
    else:
        s.pop("frequency_target_GHz", None)
    out["solver"] = s
    o: dict[str, Any] = {k: v for k, v in (cfg.get("output") or {}).items() if k == "directory"} if acoustic else {}
    if grid:
        o["fields"] = {"grid": [int(grid[0]), int(grid[1])]}
    out["output"] = o
    return out


class AcousticResults:
    """A ``results.json`` written by ``physics: acoustic`` and its displacement files."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.dir = os.path.dirname(self.path)
        with open(self.path, encoding="utf-8") as fh:
            self.data: dict[str, Any] = json.load(fh)
        if self.data.get("physics") != "acoustic":
            raise ValueError("not an acoustic results file")

    @staticmethod
    def is_acoustic(path: str) -> bool:
        try:
            with open(path, encoding="utf-8") as fh:
                head = fh.read(400)
            return '"physics": "acoustic"' in head
        except OSError:
            return False

    @property
    def name(self) -> str:
        return self.data.get("name") or self.path

    def rows(self) -> list[dict[str, Any]]:
        rows = []
        for i, s in enumerate(self.data.get("solves", [])):
            for m in s.get("modes", []):
                rows.append({
                    "solve": i, "mode": m["index"], "q_per_um": s["wavenumber_per_um"],
                    "frequency_GHz": m["frequency_GHz"], "family": m.get("family", ""),
                    "azimuthal_order": m.get("azimuthal_order"),
                    "phase_velocity_m_per_s": m.get("phase_velocity_m_per_s"),
                    "group_velocity_m_per_s": m.get("group_velocity_m_per_s"),
                    "axial_fraction": m.get("axial_fraction"), "torsional_fraction": m.get("torsional_fraction"),
                    "residual": m.get("residual"), "field_file": m.get("field_file"),
                    "fem_file": m.get("fem_file"),
                })
                if "frequency_imag_GHz" in m:  # PML: leaky modes
                    rows[-1].update({k: m.get(k) for k in ("frequency_imag_GHz", "quality_factor", "loss_dB_per_cm",
                                                           "pml_energy_fraction")})
        return rows

    def summary(self) -> str:
        m = self.data.get("mesh", {})
        qs = [s["wavenumber_per_um"] for s in self.data.get("solves", [])]
        ms = [s["azimuthal_order"] for s in self.data.get("solves", []) if "azimuthal_order" in s]
        parts = [f"**{self.name}**", f"{len(qs)} wavenumber(s)"]
        if ms:
            R = (self.data.get("coordinates") or {}).get("reference_radius")
            parts[1] = (f"cylindrical, m = {min(ms):g} to {max(ms):g}" if len(ms) > 1 else f"cylindrical, m = {ms[0]:g}")
            if R:
                parts[1] += f" (R = {R:g} µm)"
        elif qs:
            parts.append(f"q {min(qs):.4g} to {max(qs):.4g} /µm" if len(qs) > 1 else f"q = {qs[0]:.4g} /µm")
        if m:
            parts.append(f"{m.get('num_cells_solid', '?')} solid cells, {m.get('num_dofs', '?')} dofs, "
                         f"P{(m.get('element') or {}).get('degree', '')}")
        sv = self.data.get("solver", {})
        if sv.get("void_regions"):
            parts.append("void (traction-free): " + ", ".join(sv["void_regions"]))
        if sv.get("pml"):
            pm = sv["pml"]
            kt = pm.get("k_transverse_used_per_um")
            parts.append(f"PML {pm.get('shape', '')} {pm.get('thickness_um', '?')} µm"
                         + (f", k_t = {kt:.3g} /µm" if kt else "") + " (leaky modes: complex frequency)")
        if "elapsed_s" in self.data:
            parts.append(f"{self.data['elapsed_s']:.1f} s")
        return " · ".join(parts)

    def fem_file(self, row: dict[str, Any]) -> str | None:
        """Native FEM field file (``fem_*.npz``) of a row, if written."""
        fn = row.get("fem_file")
        p = os.path.join(self.dir, fn) if fn else None
        return p if p and os.path.exists(p) else None

    def fields(self, row: dict[str, Any]) -> dict[str, np.ndarray] | None:
        fn = row.get("field_file")
        if not fn:
            return None
        p = os.path.join(self.dir, fn)
        return load_fields(p) if os.path.exists(p) else None


DISPLACEMENT_QUANTITIES = ["|u|", "|u_t|", "|u_z|", "Re u_x", "Re u_y", "Re u_z"]
#: cylindrical: u_t is the part in the mesh plane (u_r, u_z), u_phi the azimuthal component
DISPLACEMENT_QUANTITIES_CYL = ["|u|", "|u_t|", "|u_phi|", "Re u_r", "Re u_phi", "Re u_z"]


def displacement_quantities(frame: str = "cartesian") -> list[str]:
    return DISPLACEMENT_QUANTITIES_CYL if frame == "cylindrical" else DISPLACEMENT_QUANTITIES


def displacement_quantity(f: dict[str, np.ndarray], quantity: str) -> np.ndarray:
    """``|u|``, ``|u_t|`` (in the mesh plane), ``|u_z|`` (or ``|u_phi|``), and phase-aligned real parts
    ``Re u_x`` ... (``Re u_r``, ``Re u_phi``, ``Re u_z`` in cylindrical coordinates) of a sampled mode."""
    a, b, c = roles("u", frame_of(f))  # mesh x, mesh y, propagation
    ua, ub, uc = f[a], f[b], f[c]
    if quantity == "|u|":
        return np.sqrt(np.abs(ua) ** 2 + np.abs(ub) ** 2 + np.abs(uc) ** 2)
    if quantity == "|u_t|":
        return np.sqrt(np.abs(ua) ** 2 + np.abs(ub) ** 2)
    if quantity in ("|u_z|", "|u_phi|"):
        return np.abs(uc)
    if quantity not in ("Re u_" + a[1:], "Re u_" + b[1:], "Re u_" + c[1:]):  # e.g. a Cartesian name on cylindrical data
        quantity = {"Re u_x": "Re u_" + a[1:], "Re u_y": "Re u_" + b[1:], "Re u_z": "Re u_" + c[1:],
                    "Re u_r": "Re u_" + a[1:], "Re u_phi": "Re u_" + c[1:]}.get(quantity, quantity)
    comp = f["u" + quantity[len("Re u_"):]]
    # common phase: the solver makes the largest dof real; transverse and axial parts are 90 deg apart
    return phase_aligned(comp)


# ------------------------------------------------------------------ Brillouin gain (physics: brillouin)
BRILLOUIN_KEYS = ("brillouin", "acoustic_solver")


def is_brillouin(cfg: dict[str, Any]) -> bool:
    return str(cfg.get("physics", "")).lower() == "brillouin"


def brillouin_input(cfg: dict[str, Any], optical: dict[str, Any] | None, *, scattering: str = "backward",
                    pump_mode: int = 0, stokes_mode: int = 0, optical_modes: int = 4, wavelength: float = 1.55,
                    acoustic_modes: int = 60, degree: int = 2, boundary: Any = "free",
                    frequency_target_GHz: float | None = None, mechanical_q: float | None = 1000.0,
                    spectrum: tuple[float, float] | None = None, maps: bool = True, method: str = "auto",
                    viscosity: bool = False, pml: bool = False, driven: bool = False,
                    driven_points: int | None = None) -> dict[str, Any]:
    """A ``physics: brillouin`` run from the current input: name, materials and geometry are kept
    (without twist, symmetry, cylindrical coordinates; ``geometry.pml`` only with ``pml``, where it
    acts on the acoustic problem); the optical solver settings come from the input when it is optical
    (or Brillouin), else from ``optical`` (the settings put aside by the Optical | Mechanical switch)
    or the defaults; the elastic settings, the pump/Stokes choice and the gain method from the
    arguments (``mechanical_q=None``: no uniform loss; ``driven``: also solve the driven problem for
    comparison, always done for ``method="driven"``).  Fields are written as native FEM files only."""
    name = str(cfg.get("name") or "run")
    out: dict[str, Any] = {"name": name if is_brillouin(cfg) else f"{name} (Brillouin)", "physics": "brillouin"}
    if cfg.get("materials"):
        out["materials"] = copy.deepcopy(cfg["materials"])
    g = copy.deepcopy(cfg.get("geometry") or {})
    for k in ("twist", "symmetry", "clip", "coordinates") + (() if pml else ("pml",)):
        g.pop(k, None)
    out["geometry"] = g
    src = cfg if physics_of(cfg) == "optical" else (optical or DEFAULT_SETTINGS["optical"])
    s = copy.deepcopy(src.get("solver") or {})
    for k in ("driver", "beta", "neff", "material_wavelength", "azimuthal_order", "transform", "select"):
        s.pop(k, None)
    s.setdefault("element", {"family": "N1curl", "degree": 2})
    s["num_modes"] = max(int(optical_modes), int(pump_mode) + 1, int(stokes_mode) + 1)
    out["wavelength"] = float(wavelength)
    out["solver"] = s
    a: dict[str, Any] = {"num_modes": int(acoustic_modes), "element": {"degree": int(degree)},
                         "boundary": copy.deepcopy(boundary)}
    if frequency_target_GHz:
        a["frequency_target_GHz"] = float(frequency_target_GHz)
    out["acoustic_solver"] = a
    b: dict[str, Any] = {"scattering": scattering, "pump_mode": int(pump_mode), "stokes_mode": int(stokes_mode),
                         "mechanical_q": None if not mechanical_q else float(mechanical_q),
                         "maps": "significant" if maps else "none", "method": str(method or "auto")}
    if viscosity:
        b["viscosity"] = True
    if spectrum and spectrum[0] is not None and spectrum[1] is not None and spectrum[1] > spectrum[0]:
        b["spectrum"] = {"start_GHz": float(spectrum[0]), "stop_GHz": float(spectrum[1]), "points": 4001}
    if driven or method == "driven" or driven_points:
        b["driven"] = {"points": int(driven_points)} if driven_points else True
    out["brillouin"] = b
    out["output"] = {"fields": {"grid": None}}
    return out


def brillouin_preview_input(bcfg: dict[str, Any]) -> dict[str, Any]:
    """The optical part of a ``physics: brillouin`` input (:func:`brillouin_input`) as an ordinary
    optical run: same materials, geometry, mesh, wavelength and solver settings, so its modes come in
    the same order as the pump/Stokes indices of the Brillouin run.  Fields are written as FEM files."""
    out = copy.deepcopy(bcfg)
    out.pop("brillouin", None)
    out.pop("acoustic_solver", None)
    out["physics"] = "optical"
    name = str(bcfg.get("name") or "run")
    if name.endswith(" (Brillouin)"):
        name = name[: -len(" (Brillouin)")]
    out["name"] = f"{name} (Brillouin optical modes)"
    out["output"] = {"fields": {"grid": None}}
    return out


def preview_key(bcfg: dict[str, Any]) -> str:
    """What the optical modes of a Brillouin input depend on, to tell when a preview is out of date."""
    p = brillouin_preview_input(bcfg)
    p.pop("name", None)
    return json.dumps(p, sort_keys=True, default=str)


class BrillouinResults:
    """A ``results.json`` written by ``physics: brillouin`` and its FEM files."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.dir = os.path.dirname(self.path)
        with open(self.path, encoding="utf-8") as fh:
            self.data: dict[str, Any] = json.load(fh)
        if self.data.get("physics") != "brillouin":
            raise ValueError("not a Brillouin results file")

    @staticmethod
    def is_brillouin(path: str) -> bool:
        try:
            with open(path, encoding="utf-8") as fh:
                head = fh.read(400)
            return '"physics": "brillouin"' in head
        except OSError:
            return False

    @property
    def name(self) -> str:
        return self.data.get("name") or self.path

    @property
    def modes(self) -> list[dict[str, Any]]:
        return (self.data.get("brillouin") or {}).get("modes", [])

    def rows(self) -> list[dict[str, Any]]:
        """One row per acoustic mode: frequency, gain and the overlap totals (real parts, N/(W m))."""
        rows = []
        for c in self.modes:
            o = c["overlap_N_per_W_per_m"]
            rows.append({
                "mode": c["acoustic_mode"], "frequency_GHz": c["frequency_GHz"], "family": c.get("family") or "",
                "Q": c.get("mechanical_q_total") if c.get("mechanical_q_total") is not None else c.get("mechanical_q"),
                "linewidth_MHz": c.get("linewidth_MHz"),
                "G_peak_LR_per_W_per_m": c.get("gain_peak_biorthogonal_per_W_per_m"),
                "G_over_Qm_per_W_per_m": c["gain_over_Qm_per_W_per_m"], "G_peak_per_W_per_m": c["gain_peak_per_W_per_m"],
                "total_mN_per_W_per_m": o["total"][0] * 1e3, "photoelastic_mN_per_W_per_m": o["photoelastic"][0] * 1e3,
                "moving_boundary_mN_per_W_per_m": o["moving_boundary"][0] * 1e3,
                "roto_optic_mN_per_W_per_m": o["roto_optic"][0] * 1e3,
                "fano": c.get("fano_asymmetry"),
                "m_eff_kg_per_m": c.get("effective_mass_kg_per_m"), "maps": bool(c.get("overlap_file")),
            })
        return rows

    def optical_rows(self) -> list[dict[str, Any]]:
        opt = self.data.get("optical") or {}
        pi, si = (opt.get("pump") or {}).get("index"), (opt.get("stokes") or {}).get("index")
        rows = []
        for m in opt.get("modes", []):
            n = m.get("neff")
            n = n[0] if isinstance(n, (list, tuple)) else n
            role = " + ".join(r for r, i in (("pump", pi), ("Stokes", si)) if i == m.get("index"))
            rows.append({"mode": m.get("index"), "neff": n, "role": role, "TE_fraction": m.get("te_fraction"),
                         "longitudinal_fraction": m.get("longitudinal_fraction"),
                         "A_eff_um2": m.get("effective_area_um2")})
        return rows

    def summary(self) -> str:
        d, b, opt = self.data, self.data.get("brillouin") or {}, self.data.get("optical") or {}
        m = d.get("mesh", {})
        parts = [f"**{self.name}**", f"{b.get('scattering', '?')} scattering",
                 f"λ = {opt.get('wavelength_um', '?')} µm",
                 f"pump {opt.get('pump', {}).get('index')} → Stokes {opt.get('stokes', {}).get('index')}",
                 f"q = {b.get('wavenumber_per_um', float('nan')):.5g} /µm",
                 f"{len(self.modes)} acoustic modes",
                 f"{m.get('num_cells', '?')} cells ({m.get('num_cells_solid', '?')} solid)"]
        if "elapsed_s" in d:
            parts.append(f"{d['elapsed_s']:.1f} s")
        return " · ".join(parts)

    def spectrum(self, q_m: float | None = None, start: float | None = None, stop: float | None = None,
                 points: int = 4001) -> tuple[np.ndarray, np.ndarray]:
        """Gain spectrum (GHz, 1/(W m)); recomputed for another ``q_m`` or range (sum of Lorentzians)."""
        from ..brillouin import gain_spectrum

        sp = (self.data.get("brillouin") or {}).get("spectrum") or {}
        if q_m is None and start is None and sp:
            return np.asarray(sp["frequency_GHz"]), np.asarray(sp["gain_per_W_per_m"])
        fs = [c["frequency_GHz"] for c in self.modes] or [0.0, 1.0]
        lo = start if start is not None else (sp["frequency_GHz"][0] if sp else min(fs) * 0.95)
        hi = stop if stop is not None else (sp["frequency_GHz"][-1] if sp else max(fs) * 1.05)
        f = np.linspace(lo, hi, int(points))
        return f, gain_spectrum(f, self.modes, q_m)

    @property
    def method(self) -> dict[str, Any]:
        """``{"requested", "used", "reason", "label"}`` (results before ``brillouin.method``: energy)."""
        b = self.data.get("brillouin") or {}
        return b.get("method") or {"requested": "energy", "used": "energy", "reason": "results without a gain method",
                                   "label": "energy-normalised Lorentzians"}

    @property
    def warnings(self) -> list[str]:
        return list((self.data.get("brillouin") or {}).get("warnings") or [])

    @property
    def nonhermitian(self) -> bool:
        return not ((self.data.get("brillouin") or {}).get("loss") or {}).get("hermitian", True)

    def curves(self, q_m: float | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Every gain spectrum in the file by method: ``energy`` (Lorentzians; recomputed for ``q_m``),
        ``modal`` (left/right sum) and ``driven`` (when solved), each (GHz, 1/(W m))."""
        b = self.data.get("brillouin") or {}
        sp = b.get("spectrum") or {}
        out = {"energy": self.spectrum(q_m=q_m)}
        if sp.get("gain_modal_per_W_per_m"):
            out["modal"] = (np.asarray(sp["frequency_GHz"]), np.asarray(sp["gain_modal_per_W_per_m"]))
        sd = b.get("spectrum_driven")
        if sd:
            out["driven"] = (np.asarray(sd["frequency_GHz"]), np.asarray(sd["gain_per_W_per_m"]))
        return out

    def peak(self) -> tuple[float, float] | None:
        """(GHz, 1/(W m)) of the peak of the spectrum of the method used."""
        gs = (self.data.get("brillouin") or {}).get("gain_spectrum")
        if gs:
            return gs["peak_frequency_GHz"], gs["peak_gain_per_W_per_m"]
        f, G = self.spectrum()
        if not len(G):
            return None
        k = int(np.argmax(G))
        return float(f[k]), float(G[k])

    def components(self, i: int) -> dict[str, dict[str, complex]]:
        """Per-component overlaps (N/(W m)) of the ``i``-th coupled mode, by mechanism."""
        c = self.modes[i]
        out = {}
        for key, lab in (("photoelastic_components_N_per_W_per_m", "photoelastic"),
                         ("roto_optic_components_N_per_W_per_m", "roto-optic"),
                         ("moving_boundary_components_N_per_W_per_m", "moving boundary")):
            out[lab] = {k: complex(*v) for k, v in (c.get(key) or {}).items()}
        return out

    def file(self, name: str | None) -> str | None:
        p = os.path.join(self.dir, name) if name else None
        return p if p and os.path.exists(p) else None

    def overlap_file(self, i: int) -> str | None:
        return self.file(self.modes[i].get("overlap_file"))

    def displacement_file(self, i: int) -> str | None:
        return self.file(self.modes[i].get("fem_file"))


#: map quantities of an overlap file: f (normalised integrand) and dEps (permittivity change) components
def overlap_quantities() -> list[str]:
    from ..brillouin import COMPONENTS

    q = ["f_pe (sum)"] + [f"f_pe_{c}" for c in COMPONENTS] + [f"deps_pe_{c}" for c in COMPONENTS]
    return q + ["f_ro (sum)"] + [f"f_ro_{c}" for c in COMPONENTS] + [f"deps_ro_{c}" for c in COMPONENTS]


def overlap_quantity(v: dict[str, np.ndarray], quantity: str, part: str = "real") -> np.ndarray:
    """A map from an overlap-file view (:func:`fem_view`): one component, or the sum of the nine."""
    from ..brillouin import COMPONENTS

    if quantity.endswith("(sum)"):
        base = quantity.split()[0]
        z = sum(np.asarray(v[f"{base}_{c}"]) for c in COMPONENTS)
    else:
        z = np.asarray(v[quantity])
    return {"real": np.real, "imag": np.imag, "abs": np.abs}[part](z)
