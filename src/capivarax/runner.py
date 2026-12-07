"""Declarative driver: YAML/JSON input -> mesh -> modes -> structured results.

A complete input (lengths and wavelengths in um)::

    name: x-cut TFLN ridge
    materials:
      library: [builtin, my_materials.yaml]      # optional, default [builtin]
      define:                                    # optional inline materials
        MyGlass: {optical: {type: isotropic, n: 1.47}}
    geometry:
      domain: {shape: rectangle, width: 8, height: 6, material: SiO2}
      regions:
        - {name: core, shape: rectangle, center: [0, 0], width: 1.2, height: 0.6,
           material: LiNbO3, orientation: x-cut-y-prop, mesh_size: 0.05}
      mesh: {size: 0.3, order: 1}
    wavelength: 1.55                 # or a list for a sweep
    solver:
      driver: fixed_wavelength       # or fixed_beta (then give beta: [..] or neff: [..])
      num_modes: 4
      n_target: null                 # default: highest index in the model
      element: {family: N1curl, degree: 2}
      boundary: pec                  # or {default: pec, top: pmc, bottom: pmc}
    output:
      directory: out
      group_index: true
      fields: {grid: [161, 121]}     # sampled E and Z0*H on a regular grid (npz)

The returned (and written) ``results.json`` contains the resolved input, the
lab-frame permittivity tensor of every region, and per-mode scalars.
"""

from __future__ import annotations

import copy
import json
import os
import time
from typing import Any

import numpy as np
import yaml

from . import __version__
from .dispersion import dispersion_table, resonator_dispersion, wavelength_grid
from .geometry import Geometry, build_mesh
from .materials import Material, MaterialLibrary, load_library
from .solver import Mode, OpticalModeSolver, SolverSettings
from .transforms import make_transform

__all__ = ["load_input", "run", "build_problem", "sample_fields"]


def load_input(path_or_dict: str | dict[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(path_or_dict, dict):
        return copy.deepcopy(path_or_dict), os.getcwd()
    with open(path_or_dict, encoding="utf-8") as fh:
        txt = fh.read()
    doc = json.loads(txt) if path_or_dict.endswith(".json") else yaml.safe_load(txt)
    return doc, os.path.dirname(os.path.abspath(path_or_dict))


def _library(cfg: dict[str, Any], base_dir: str) -> MaterialLibrary:
    mcfg = cfg.get("materials", {}) or {}
    lib = load_library(mcfg.get("library", ["builtin"]), base_dir=base_dir)
    for name, d in (mcfg.get("define", {}) or {}).items():
        lib.add(Material.from_dict(name, d, base_dir=base_dir, source="input"))
    return lib


def build_problem(cfg: dict[str, Any], base_dir: str = ".", comm=None) -> OpticalModeSolver:
    lib = _library(cfg, base_dir)
    geom = Geometry.from_dict(cfg["geometry"])
    bundle = build_mesh(geom, comm=comm)
    scfg = cfg.get("solver", {}) or {}
    settings = SolverSettings.from_dict(scfg)
    transform = make_transform(scfg.get("transform"))
    return OpticalModeSolver(bundle, lib, settings, transform)


def _wavelengths(cfg: dict[str, Any]) -> list[float]:
    wl = cfg.get("wavelength", cfg.get("wavelengths"))
    if wl is None:
        raise ValueError("input needs 'wavelength' (um)")
    return wavelength_grid(wl)


def sample_fields(solver: OpticalModeSolver, md: Mode, nx: int, ny: int) -> dict[str, np.ndarray]:
    """Sample E and Z0*H of a mode on a regular grid over the domain bounding box (serial)."""
    from dolfinx import fem, geometry

    msh = solver.mesh
    x0, y0, x1, y1 = solver.bundle.geometry.bounding_box()
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    pts = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    tree = geometry.bb_tree(msh, msh.topology.dim)
    cand = geometry.compute_collisions_points(tree, pts)
    coll = geometry.compute_colliding_cells(msh, cand, pts)
    cells = np.full(len(pts), -1, dtype=np.int32)
    for i in range(len(pts)):
        c = coll.links(i)
        if len(c):
            cells[i] = c[0]
    ok = cells >= 0
    E_ufl, H_ufl = solver.fields(md.u, md.beta, md.k0)
    deg = solver.settings.degree
    W = fem.functionspace(msh, ("DG", deg, (3,)))
    out: dict[str, np.ndarray] = {"x": xs, "y": ys}
    for label, expr in (("E", E_ufl), ("H", H_ufl)):
        f = fem.Function(W)
        f.interpolate(fem.Expression(expr, W.element.interpolation_points))
        vals = np.full((len(pts), 3), np.nan + 0j)
        vals[ok] = f.eval(pts[ok], cells[ok])
        for j, c in enumerate("xyz"):
            out[f"{label}{c}"] = vals[:, j].reshape(ny, nx)
    # Region map (cell tag) for plotting
    tags = np.zeros(len(pts), dtype=np.int32)
    ct = solver.bundle.cell_tags
    lookup = np.zeros(msh.topology.index_map(msh.topology.dim).size_local + msh.topology.index_map(msh.topology.dim).num_ghosts, np.int32)
    lookup[ct.indices] = ct.values
    tags[ok] = lookup[cells[ok]]
    out["region_tag"] = tags.reshape(ny, nx)
    return out


def run(path_or_dict: str | dict[str, Any], write: bool = True, verbose: bool = False) -> dict[str, Any]:
    cfg, base_dir = load_input(path_or_dict)
    t0 = time.time()
    solver = build_problem(cfg, base_dir)
    scfg = cfg.get("solver", {}) or {}
    ocfg = cfg.get("output", {}) or {}
    driver = scfg.get("driver", "fixed_wavelength")
    num_modes = int(scfg.get("num_modes", 4))
    n_target = scfg.get("n_target")
    want_ng = bool(ocfg.get("group_index", True))
    outdir = os.path.join(base_dir, ocfg.get("directory", "out")) if write else None
    grid = (ocfg.get("fields") or {}).get("grid") if ocfg.get("fields") else None
    if outdir and solver.mesh.comm.rank == 0:
        os.makedirs(outdir, exist_ok=True)

    msh = solver.mesh
    results: dict[str, Any] = {
        "format": "capivarax-results/1",
        "code_version": __version__,
        "name": cfg.get("name", ""),
        "input": cfg,
        "mesh": {
            "num_cells": int(msh.topology.index_map(2).size_global),
            "num_dofs": int(solver.V.dofmap.index_map.size_global * solver.V.dofmap.index_map_bs),
            "element": {"family": solver.settings.element_family, "degree": solver.settings.degree},
        },
        "conventions": {
            "frame": "x, y transverse (mesh); z propagation; fields ~ exp(i(beta z - omega t))",
            "orientation": "eps_lab = R eps_crystal R^T; columns of R are crystal axes in lab coordinates",
            "units": "lengths um, beta 1/um, fields normalised to 0.5 Re int (E x Z0 H*)_z dA = 1",
        },
        "solves": [],
    }

    def region_table(wl: float) -> list[dict[str, Any]]:
        tab = []
        for r in solver.regions:
            e = solver.region_eps(r, wl)
            tab.append({
                "name": r.name, "tag": r.tag, "material": r.material,
                "orientation": r.orientation,
                "rotation_matrix": solver.region_rotation(r).tolist(),
                "eps_lab_real": e.real.tolist(), "eps_lab_imag": e.imag.tolist(),
            })
        return tab

    dcfg = cfg.get("dispersion")
    if dcfg is not None and driver == "fixed_wavelength":
        results["dispersion"] = _run_dispersion(solver, cfg, dcfg, num_modes, n_target, outdir, verbose)
    elif driver == "fixed_wavelength":
        for wl in _wavelengths(cfg):
            modes = solver.solve_wavelength(wl, num_modes, n_target)
            entry = {"driver": driver, "wavelength_um": wl, "regions": region_table(wl), "modes": []}
            for md in modes:
                entry["modes"].append(solver.mode_properties(md, group_index=want_ng))
                if outdir and grid:
                    fd = sample_fields(solver, md, int(grid[0]), int(grid[1]))
                    fn = f"fields_wl{wl:.6g}_m{md.index}.npz"
                    np.savez_compressed(os.path.join(outdir, fn), **fd)
                    entry["modes"][-1]["field_file"] = fn
            results["solves"].append(entry)
            if verbose:
                print(f"wl={wl}: neff=" + ", ".join(f"{m['neff'][0]:.6f}" for m in entry["modes"]))
    elif driver == "fixed_beta":
        mat_wl = float(scfg.get("material_wavelength", _wavelengths(cfg)[0]))
        betas = scfg.get("beta")
        if betas is None:
            k0 = 2 * np.pi / mat_wl
            betas = [k0 * float(n) for n in np.atleast_1d(scfg["neff"])]
        for beta in np.atleast_1d(betas):
            modes = solver.solve_beta(float(beta), mat_wl, num_modes, n_target)
            entry = {"driver": driver, "beta_per_um": float(beta), "material_wavelength_um": mat_wl,
                     "regions": region_table(mat_wl), "modes": []}
            for md in modes:
                props = solver.mode_properties(md, group_index=False)
                entry["modes"].append(props)
            results["solves"].append(entry)
    else:
        raise ValueError(f"unknown driver {driver!r}")

    results["elapsed_s"] = time.time() - t0
    if outdir and msh.comm.rank == 0:
        with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(_jsonable(results), fh, indent=1)
    return _jsonable(results)


def _run_dispersion(solver, cfg, dcfg, num_modes, n_target, outdir, verbose) -> dict[str, Any]:
    wls = _wavelengths(cfg)
    if len(wls) < 3:
        raise ValueError("dispersion needs a wavelength sweep: wavelength: {start, stop, step}")
    track = solver.track(wls, start_mode=int(dcfg.get("track_mode", 0)),
                         num_modes=int(dcfg.get("num_candidates", max(num_modes, 4))),
                         n_target=n_target, verbose=verbose)
    tab = dispersion_table([m.wavelength for m in track], [m.beta for m in track],
                           [m.data["group_index"] for m in track])
    order = np.argsort([2 * np.pi / m.wavelength for m in track])
    extra = {
        "gamma_per_W_per_m": np.array([track[i].data.get("gamma_per_W_per_m", np.nan) for i in order]),
        "te_fraction": np.array([track[i].data["te_fraction"] for i in order]),
        "effective_area_um2": np.array([track[i].data["effective_area_um2"] for i in order]),
        "loss_dB_per_cm": np.array([track[i].data["loss_dB_per_cm"] for i in order]),
        "overlap_with_previous": np.array([track[i].data["overlap"] for i in order]),
    }
    tab.update(extra)
    out: dict[str, Any] = {"track_mode": int(dcfg.get("track_mode", 0)),
                           "table": {k: np.asarray(v).tolist() for k, v in tab.items()}}
    low = [m.wavelength for m in track if m.data["overlap"] < float(dcfg.get("overlap_warning", 0.9))]
    if low:
        out["warning"] = f"field overlap below threshold at {low} um: possible mode crossing; check the track"
    rcfg = dcfg.get("resonator")
    if rcfg:
        out["resonator"] = resonator_dispersion(
            tab, float(rcfg.get("pump_wavelength_um", wls[len(wls) // 2])),
            radius_um=rcfg.get("radius_um"), fsr_GHz=rcfg.get("fsr_GHz"),
            length_um=rcfg.get("length_um"), mu_max=int(rcfg.get("mu_max", 100)))
    if outdir and solver.mesh.comm.rank == 0:
        keys = list(tab)
        arr = np.column_stack([np.asarray(tab[k], float) for k in keys])
        np.savetxt(os.path.join(outdir, "dispersion.csv"), arr, delimiter=",", header=",".join(keys), comments="")
        if rcfg:
            r = out["resonator"]
            np.savetxt(os.path.join(outdir, "dint.csv"),
                       np.column_stack([r["mu"], r["Dint_over_2pi_GHz_exact"], r["Dint_over_2pi_GHz_taylor"]]),
                       delimiter=",", header="mu,Dint_over_2pi_GHz_exact,Dint_over_2pi_GHz_taylor", comments="")
    return out


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o
