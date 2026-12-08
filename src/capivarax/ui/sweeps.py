"""Parameter sweeps over any numeric input (no GUI dependency).

A sweep is a list of *levels*; each level varies one parameter over a list of values.  Levels are
nested (cascaded): the first is the outermost loop.  Every point is an ordinary capivarax input
written to its own directory, so a point can itself be a wavelength sweep or a dispersion run, and
any point can be re-run alone with ``capivarax run``::

    <sweep dir>/sweep.json            parameters, values and the directory of every point
    <sweep dir>/p0000/input.yaml      one complete input per point
    <sweep dir>/p0000/out/results.json

``capivarax batch <sweep dir>`` runs the points in order and skips finished ones (resumable).

Parameter paths
---------------
``geometry.regions.<name>.<key>`` (regions by name), ``geometry.domain.<key>``, list items by
index (``...center.0``), any numeric leaf of the input, and two shorthands:

* ``@rotate/<region>/<axis>``: angle (deg) of an extra rotation of the region's crystal about the
  lab axis x, y or z, applied after its current orientation;
* ``@wavelength``: a single wavelength (um).
"""

from __future__ import annotations

import copy
import datetime as _dt
import itertools
import json
import os
from typing import Any

import numpy as np

from . import model as M

__all__ = ["numeric_paths", "get_param", "set_param", "level_values", "expand", "write_sweep", "SweepResults",
           "param_label"]

_GEOM_SKIP = {"algorithm", "order"}


def _region_key(g: dict[str, Any], name: str) -> dict[str, Any]:
    if g.get("domain", {}).get("name", "domain") == name:
        return g["domain"]
    for i, r in enumerate(g.get("regions", []) or []):
        if r.get("name", f"region{i + 1}") == name:
            return r
    raise KeyError(f"no region named {name!r}")


def _walk(node: Any, prefix: str, out: list[str]) -> None:
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, (int, float)):
        out.append(prefix)
    elif isinstance(node, dict):
        for k, v in node.items():
            if k not in _GEOM_SKIP:
                _walk(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(node, list) and len(node) <= 4 and all(isinstance(v, (int, float, dict, list)) for v in node):
        for i, v in enumerate(node):
            _walk(v, f"{prefix}.{i}", out)


def numeric_paths(cfg: dict[str, Any]) -> list[str]:
    """Parameters of ``cfg`` that can be swept, most useful first."""
    out: list[str] = []
    g = cfg.get("geometry", {}) or {}
    regs = M.region_list(cfg)
    for r in regs:
        if r["name"] != g.get("domain", {}).get("name", "domain"):
            out += [f"@rotate/{r['name']}/{a}" for a in "xyz"]
    for r in regs:
        sub: list[str] = []
        node = {k: v for k, v in r.items() if k not in ("name", "material", "shape")}
        _walk(node, "", sub)
        base = "geometry.domain" if r is regs[0] and "domain" in g else f"geometry.regions.{r['name']}"
        out += [f"{base}.{s}" for s in sub]
    _walk(g.get("mesh", {}) or {}, "geometry.mesh", out)
    out.append("@wavelength")
    sub = []
    _walk({k: v for k, v in (cfg.get("solver", {}) or {}).items() if k in ("n_target",)}, "solver", sub)
    out += sub
    sub = []
    _walk((cfg.get("materials", {}) or {}).get("define", {}) or {}, "materials.define", sub)
    out += sub
    sub = []
    _walk({k: v for k, v in (cfg.get("dispersion") or {}).items() if k == "resonator"}, "dispersion", sub)
    return out + sub


def param_label(path: str) -> str:
    if path.startswith("@rotate/"):
        _, reg, ax = path.split("/")
        return f"rotation of {reg} about lab {ax} (deg)"
    if path == "@wavelength":
        return "wavelength (um)"
    p = path.replace("geometry.regions.", "").replace("geometry.", "")
    return p


def _resolve(cfg: dict[str, Any], path: str) -> tuple[Any, Any]:
    """(container, key) of the leaf that ``path`` addresses."""
    parts = path.split(".")
    node: Any = cfg
    i = 0
    if parts[:2] == ["geometry", "regions"]:
        node = _region_key(cfg["geometry"], parts[2])
        i = 3
    while i < len(parts) - 1:
        k: Any = parts[i]
        node = node[int(k)] if isinstance(node, list) else node[k]
        i += 1
    k = parts[-1]
    return node, (int(k) if isinstance(node, list) else k)


def _rotation_step(o: Any, axis: str) -> tuple[Any, float | None]:
    """Split an orientation into (base, angle) if it ends with a rotation about lab ``axis``."""
    seq = o["sequence"] if isinstance(o, dict) and list(o) == ["sequence"] else (o if isinstance(o, list) else None)
    if seq and isinstance(seq[-1], dict) and "axis_angle" in seq[-1] and seq[-1]["axis_angle"].get("axis") == axis:
        base = seq[:-1]
        return (base[0] if len(base) == 1 else {"sequence": list(base)}), float(seq[-1]["axis_angle"]["angle_deg"])
    return o, None


def get_param(cfg: dict[str, Any], path: str) -> float | None:
    try:
        if path == "@wavelength":
            w = M.wavelengths_of(cfg)
            return w[0] if w else None
        if path.startswith("@rotate/"):
            _, reg, ax = path.split("/")
            _, ang = _rotation_step(_region_key(cfg["geometry"], reg).get("orientation"), ax)
            return 0.0 if ang is None else ang
        node, k = _resolve(cfg, path)
        return float(node[k])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def set_param(cfg: dict[str, Any], path: str, value: float) -> dict[str, Any]:
    """A copy of ``cfg`` with the parameter set."""
    cfg = copy.deepcopy(cfg)
    value = float(value)
    if path == "@wavelength":
        cfg.pop("wavelengths", None)
        cfg["wavelength"] = value
        return cfg
    if path.startswith("@rotate/"):
        _, reg, ax = path.split("/")
        r = _region_key(cfg["geometry"], reg)
        base, _ = _rotation_step(r.get("orientation"), ax)
        step = {"axis_angle": {"axis": ax, "angle_deg": value}}
        if isinstance(base, dict) and list(base) == ["sequence"]:
            r["orientation"] = {"sequence": [*base["sequence"], step]}
        else:
            r["orientation"] = {"sequence": [base if base is not None else "identity", step]}
        return cfg
    node, k = _resolve(cfg, path)
    old = node[k] if (isinstance(node, list) or k in node) else None
    node[k] = int(round(value)) if isinstance(old, int) and not isinstance(old, bool) and float(value).is_integer() else value
    return cfg


def level_values(level: dict[str, Any]) -> list[float]:
    """Values of a level: explicit ``values`` or ``start, stop, num``."""
    if level.get("values") is not None:
        return [float(v) for v in level["values"]]
    n = max(int(level.get("num", 2)), 1)
    return [float(f"{v:.12g}") for v in np.linspace(float(level["start"]), float(level["stop"]), n)]


def expand(cfg: dict[str, Any], levels: list[dict[str, Any]]) -> list[tuple[list[float], dict[str, Any]]]:
    """All points of a cascaded sweep: ``[(values per level, input), ...]``, outer level slowest."""
    grids = [level_values(lv) for lv in levels]
    pts = []
    for combo in itertools.product(*grids):
        c = cfg
        for lv, v in zip(levels, combo):
            c = set_param(c, lv["path"], v)
        pts.append((list(combo), c))
    return pts


def write_sweep(workspace: str, cfg: dict[str, Any], levels: list[dict[str, Any]]) -> str:
    """Create the sweep directory with one input per point and ``sweep.json``; returns the directory."""
    pts = expand(cfg, levels)
    if not pts:
        raise ValueError("the sweep has no points")
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = M._SAFE.sub("_", str(cfg.get("name") or "run")).strip("_")[:32] or "run"
    d = os.path.join(os.path.abspath(workspace), "runs", f"{stamp}_{base}_sweep")
    os.makedirs(d, exist_ok=False)
    meta = {"format": "capivarax-sweep/1", "name": cfg.get("name", ""), "base_input": cfg,
            "parameters": [{"path": lv["path"], "label": param_label(lv["path"]), "values": level_values(lv)}
                           for lv in levels],
            "points": []}
    for i, (vals, c) in enumerate(pts):
        sub = f"p{i:04d}"
        os.makedirs(os.path.join(d, sub))
        M.write_run_input(os.path.join(d, sub), c)
        meta["points"].append({"index": i, "values": vals, "dir": sub})
    with open(os.path.join(d, "sweep.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return d


def run_batch(sweep_dir: str, verbose: bool = True) -> int:
    """Run every unfinished point of a sweep directory in order (used by ``capivarax batch``)."""
    import time
    import traceback

    from ..runner import run

    with open(os.path.join(sweep_dir, "sweep.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    labels = [p["label"] for p in meta["parameters"]]
    n, failed = len(meta["points"]), 0
    for pt in meta["points"]:
        d = os.path.join(sweep_dir, pt["dir"])
        tag = ", ".join(f"{lab} = {v:g}" for lab, v in zip(labels, pt["values"]))
        if os.path.exists(os.path.join(d, "out", "results.json")):
            print(f"[{pt['index'] + 1}/{n}] {tag}: already done", flush=True)
            continue
        print(f"[{pt['index'] + 1}/{n}] {tag}", flush=True)
        t0 = time.time()
        try:
            run(os.path.join(d, "input.yaml"), write=True, verbose=verbose)
            print(f"    done in {time.time() - t0:.1f} s", flush=True)
        except Exception as e:  # noqa: BLE001 - keep going; the point is reported and can be re-run
            failed += 1
            with open(os.path.join(d, "error.txt"), "w", encoding="utf-8") as fh:
                fh.write(traceback.format_exc())
            print(f"    FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"sweep finished: {n - failed} of {n} points ok", flush=True)
    return 1 if failed == n else 0


class SweepResults:
    """A sweep directory: parameters and the results of every finished point."""

    def __init__(self, path: str):
        if os.path.isfile(path):
            path = os.path.dirname(path)
        self.dir = os.path.abspath(path)
        with open(os.path.join(self.dir, "sweep.json"), encoding="utf-8") as fh:
            self.meta: dict[str, Any] = json.load(fh)
        self.parameters: list[dict[str, Any]] = self.meta["parameters"]
        self.labels = [p["label"] for p in self.parameters]

    @property
    def name(self) -> str:
        return self.meta.get("name") or os.path.basename(self.dir)

    def point_results(self, index: int) -> str:
        return os.path.join(self.dir, self.meta["points"][index]["dir"], "out", "results.json")

    def status(self) -> dict[str, int]:
        done = failed = 0
        for pt in self.meta["points"]:
            d = os.path.join(self.dir, pt["dir"])
            done += os.path.exists(os.path.join(d, "out", "results.json"))
            failed += os.path.exists(os.path.join(d, "error.txt")) and not os.path.exists(os.path.join(d, "out", "results.json"))
        return {"points": len(self.meta["points"]), "done": int(done), "failed": int(failed)}

    def rows(self) -> list[dict[str, Any]]:
        """Long table: one row per (point, wavelength, mode) with the parameter values as columns."""
        out = []
        for pt in self.meta["points"]:
            p = self.point_results(pt["index"])
            if not os.path.exists(p):
                continue
            try:
                r = M.Results(p)
            except (OSError, ValueError):
                continue
            head = {"point": pt["index"], **dict(zip(self.labels, pt["values"]))}
            for row in r.mode_rows():
                row = {k: v for k, v in row.items() if k != "solve"}
                if "wavelength_um" in row and row["wavelength_um"]:
                    row.setdefault("frequency_THz", M.C_UM_THZ / row["wavelength_um"])
                out.append({**head, **row})
        return out

    def summary(self) -> str:
        s = self.status()
        par = "; ".join(f"{p['label']}: {len(p['values'])} values from {min(p['values']):g} to {max(p['values']):g}"
                        for p in self.parameters)
        txt = f"**{self.name}** · {s['done']} of {s['points']} points finished"
        if s["failed"]:
            txt += f", {s['failed']} failed"
        return txt + f" · {par}"


def find_sweeps(workspace: str) -> list[str]:
    root = os.path.join(os.path.abspath(workspace), "runs")
    if not os.path.isdir(root):
        return []
    found = [os.path.join(root, d) for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "sweep.json"))]
    return sorted(found, key=os.path.getmtime, reverse=True)
