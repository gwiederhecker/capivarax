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
      fields: {grid: [161, 121]}     # sampled E and Z0*H on a regular grid and on the mesh (npz);
                                     # mesh: false skips the triangulation copy; fem: false skips
                                     # the native FEM file (fem_*.npz, see capivarax.femfield);
                                     # grid: null writes only the native FEM file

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
from .components import CARTESIAN, CYLINDRICAL, component_map, tensor_components, voigt_components
from .symmetry import apply_symmetry, check_tensors
from .solver import Mode, OpticalModeSolver, SolverSettings
from .transforms import Composite, Cylindrical, make_transform, make_twist, twist_rate

__all__ = ["load_input", "run", "run_acoustic", "build_problem", "build_elastic_problem", "sample_fields",
           "sample_displacement", "fem_fields", "fem_displacement"]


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
    cfg, _ = apply_symmetry(cfg)
    lib = _library(cfg, base_dir)
    geom = Geometry.from_dict(cfg["geometry"])
    bundle = build_mesh(geom, comm=comm)
    scfg = cfg.get("solver", {}) or {}
    settings = SolverSettings.from_dict(scfg)
    transform = geom.pml_transform()
    if transform is not None and scfg.get("transform"):
        raise ValueError("geometry.pml and solver.transform cannot be combined yet")
    transform = transform or make_transform(scfg.get("transform"))
    twist = make_twist((cfg.get("geometry") or {}).get("twist"))
    if geom.cylindrical:
        if not twist.is_identity():
            raise ValueError("geometry.coordinates: cylindrical cannot be combined with geometry.twist")
        if scfg.get("transform"):
            raise ValueError("geometry.coordinates: cylindrical cannot be combined with solver.transform")
        cyl = Cylindrical.from_spec(geom.coordinates)
        # PML inner: the hoop factor r/R is evaluated at the complex-stretched radius
        transform = cyl if transform.is_identity() else Composite(cyl, transform)
    if not twist.is_identity():
        # PML (or solver.transform) is the inner map: the absorber is defined in the twisted frame
        transform = twist if transform.is_identity() else Composite(twist, transform)
    return OpticalModeSolver(bundle, lib, settings, transform)


def _orders(spec: Any) -> list[float]:
    """Azimuthal orders from a number, a list or ``{start, stop, step}`` (inclusive)."""
    if isinstance(spec, dict):
        a, b, st = float(spec["start"]), float(spec["stop"]), float(spec.get("step", 1))
        n = int(np.floor((b - a) / st + 1e-9)) + 1
        return [a + i * st for i in range(n)]
    return [float(v) for v in np.atleast_1d(spec)]


def _sub_dofs(V, i: int) -> int:
    Vi, _ = V.sub(i).collapse()
    return int(Vi.dofmap.index_map.size_global * Vi.dofmap.index_map_bs)


def _wavelengths(cfg: dict[str, Any]) -> list[float]:
    wl = cfg.get("wavelength", cfg.get("wavelengths"))
    if wl is None:
        raise ValueError("input needs 'wavelength' (um)")
    return wavelength_grid(wl)


def sample_fields(solver: OpticalModeSolver, md: Mode, nx: int, ny: int, mesh: bool = True) -> dict[str, np.ndarray]:
    """Sample E and Z0*H of a mode on a regular grid over the domain bounding box (serial); with
    ``mesh``, also on the triangulation itself (``mesh_*`` arrays, :mod:`capivarax.meshfields`)."""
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
    E_ufl, H_ufl = solver.fields(md.u, md.beta, md.k0, physical=True)
    frame = CYLINDRICAL if solver.cyl is not None else CARTESIAN
    deg = solver.settings.degree
    W = fem.functionspace(msh, ("DG", deg, (3,)))
    out: dict[str, np.ndarray] = {"x": xs, "y": ys, "frame": np.str_(frame)}
    if solver.cyl is not None:
        out["cyl_axis"] = np.float64(solver.cyl.axis)
    for label, expr in (("E", E_ufl), ("H", H_ufl)):
        f = fem.Function(W)
        f.interpolate(fem.Expression(expr, W.element.interpolation_points))
        vals = np.full((len(pts), 3), np.nan + 0j)
        vals[ok] = f.eval(pts[ok], cells[ok])
        for c, j, sgn in component_map(label, frame):
            out[f"{label}{c}"] = sgn * vals[:, j].reshape(ny, nx)
    # Region map (cell tag) for plotting
    tags = np.zeros(len(pts), dtype=np.int32)
    ct = solver.bundle.cell_tags
    lookup = np.zeros(msh.topology.index_map(msh.topology.dim).size_local + msh.topology.index_map(msh.topology.dim).num_ghosts, np.int32)
    lookup[ct.indices] = ct.values
    tags[ok] = lookup[cells[ok]]
    out["region_tag"] = tags.reshape(ny, nx)
    if mesh:
        out.update(_mesh_fields(msh, solver.bundle.cell_tags, {"E": E_ufl, "H": H_ufl}, deg, solver.bundle, frame=frame))
    return out


def _mesh_fields(msh, cell_tags, exprs, degree, bundle, void_tags=(), frame: str = CARTESIAN) -> dict[str, np.ndarray]:
    """Fields on the triangulation (see :mod:`capivarax.meshfields`), outlines from the full mesh."""
    from .meshfields import cell_corners, region_edges, sample_on_mesh

    out = sample_on_mesh(msh, cell_tags, exprs, min(max(int(degree), 1), 4), frame=frame)
    pts, tri, tags = cell_corners(bundle.mesh, bundle.cell_tags)
    out["mesh_edges"] = region_edges(pts, tri, tags)
    if void_tags:
        out["mesh_void"] = pts[tri[np.isin(tags, list(void_tags))]]
    return out


def _field_output(ocfg: dict[str, Any]) -> tuple[Any, bool, bool]:
    """(grid or None, mesh copy in the grid file, native FEM file) from ``output.fields``."""
    f = ocfg.get("fields")
    if not f:
        return None, False, False
    return f.get("grid"), bool(f.get("mesh", True)), bool(f.get("fem", True))


def fem_fields(solver: OpticalModeSolver, md: Mode, symmetry: dict | None = None) -> dict[str, np.ndarray]:
    """E and Z0*H of a mode in native FEM form (:mod:`capivarax.femfield`, format ``capivarax-fem/1``)."""
    from .femfield import export_fem

    s = solver.settings
    deg = s.degree if s.element_family == "N1curl" else s.degree + 1
    E, H = solver.fields(md.u, md.beta, md.k0, physical=True)
    meta = {"mode": md.index, "wavelength_um": md.wavelength, "k0_per_um": md.k0,
            "beta_per_um": [md.beta.real, md.beta.imag], "neff": [(md.beta / md.k0).real, (md.beta / md.k0).imag],
            "element": {"family": s.element_family, "degree": s.degree},
            "units": "lengths um; E and Z0*H normalised to 0.5 Re int (E x Z0 H*)_z dA = 1 over the computed domain",
            "frame": "lab-frame Cartesian components at z = 0; fields ~ exp(i(beta z - omega t))"}
    frame = CARTESIAN
    if solver.cyl is not None:
        frame = CYLINDRICAL
        meta["frame"] = ("cylindrical components (r, phi, z) at phi = 0, z = rotation axis (mesh y), mesh x = r + "
                         "axis; fields ~ exp(i(m phi - omega t)), see capivarax.components")
        meta["azimuthal_order"] = [(md.beta * solver.cyl.R).real, (md.beta * solver.cyl.R).imag]
        meta["axis"] = solver.cyl.axis
    if symmetry:
        meta["symmetry"] = symmetry
    return export_fem(solver.mesh, solver.bundle.cell_tags, {"E": E, "H": H}, deg, continuous=False,
                      kind="optical", regions=solver.regions, meta=meta, frame=frame)


def _save_mode(outdir, stem, grid_fn, fem_fn, grid, on_mesh, fem_out, record: dict) -> None:
    """Write ``fields_<stem>.npz`` (grid samples) and/or ``fem_<stem>.npz`` (native FEM) and note them."""
    if grid:
        fn = f"fields_{stem}.npz"
        np.savez_compressed(os.path.join(outdir, fn), **grid_fn(int(grid[0]), int(grid[1]), on_mesh))
        record["field_file"] = fn
    if fem_out:
        fn = f"fem_{stem}.npz"
        np.savez_compressed(os.path.join(outdir, fn), **fem_fn())
        record["fem_file"] = fn


def run(path_or_dict: str | dict[str, Any], write: bool = True, verbose: bool = False) -> dict[str, Any]:
    cfg, base_dir = load_input(path_or_dict)
    t0 = time.time()
    physics = str(cfg.get("physics", "optical")).lower()
    if physics == "acoustic":
        return run_acoustic(cfg, base_dir, write=write, verbose=verbose)
    if physics != "optical":
        raise ValueError(f"physics must be 'optical' or 'acoustic', not {physics!r}")
    cfg_full = cfg                      # as given (kept in the results)
    cfg, sym = apply_symmetry(cfg)      # reduced domain + wall conditions, if geometry.symmetry is set
    solver = build_problem(cfg, base_dir)
    if sym:
        wl0 = _wavelengths(cfg)[0] if cfg.get("wavelength", cfg.get("wavelengths")) is not None else float(
            (cfg.get("solver") or {}).get("material_wavelength", 1.55))
        check_tensors(sym["planes"], {r.name: solver.region_eps(r, wl0) for r in solver.regions})
        check_tensors(sym["planes"], {r.name: solver.region_mu(r) for r in solver.regions})
    scfg = cfg.get("solver", {}) or {}
    ocfg = cfg.get("output", {}) or {}
    driver = scfg.get("driver", "fixed_wavelength")
    num_modes = int(scfg.get("num_modes", 4))
    n_target = scfg.get("n_target")
    want_ng = bool(ocfg.get("group_index", True))
    outdir = os.path.join(base_dir, ocfg.get("directory", "out")) if write else None
    grid, on_mesh, fem_out = _field_output(ocfg)
    if outdir and solver.mesh.comm.rank == 0:
        os.makedirs(outdir, exist_ok=True)

    msh = solver.mesh
    results: dict[str, Any] = {
        "format": "capivarax-results/1",
        "code_version": __version__,
        "name": cfg.get("name", ""),
        "input": cfg_full,
        "mesh": {
            "num_cells": int(msh.topology.index_map(2).size_global),
            "num_vertices": int(msh.topology.index_map(0).size_global),
            "geometric_order": int(msh.geometry.cmap.degree),
            "num_dofs": int(solver.V.dofmap.index_map.size_global * solver.V.dofmap.index_map_bs),
            "num_dofs_transverse": _sub_dofs(solver.V, 0),      # Nedelec space for e_t
            "num_dofs_longitudinal": _sub_dofs(solver.V, 1),    # Lagrange space for e_z
            "num_constrained_dofs": int(sum(len(bc.dof_indices()[0]) for bc in solver.bcs)),
            "element": {"family": solver.settings.element_family, "degree": solver.settings.degree},
        },
        "solver": {
            "driver": driver,
            "eigenproblem": ("quadratic in beta (SLEPc PEP), shift-and-invert" if driver == "fixed_wavelength"
                             else "generalised Hermitian in k0^2 (SLEPc EPS), shift-and-invert"),
            "boundary": dict(solver.settings.boundary),
            "tolerance": solver.settings.tol,
            "num_modes_requested": num_modes,
            "n_target": n_target,
            "mpi_processes": int(msh.comm.size),
        },
        "conventions": {
            "frame": "x, y transverse (mesh); z propagation; fields ~ exp(i(beta z - omega t))",
            "orientation": "eps_lab = R eps_crystal R^T; columns of R are crystal axes in lab coordinates",
            "units": "lengths um, beta 1/um, fields normalised to 0.5 Re int (E x Z0 H*)_z dA = 1",
        },
        "transform": solver.transform.describe(),
        "solves": [],
    }
    if solver.cyl is not None:
        R = solver.cyl.R
        results["coordinates"] = dict(solver.bundle.geometry.coordinates)
        results["conventions"]["frame"] = (
            "cylindrical (axisymmetric resonator): mesh x = r + axis (radial), mesh y = z (rotation axis); "
            "fields ~ exp(i(m phi - omega t)) with cylindrical components (E_r, E_phi, E_z), (H_r, H_phi, H_z) "
            "in the right-handed frame (r, phi, z); tensors reported as eps_cyl in (r, phi, z) order. Crystal "
            "orientation is given in the lab frame (x, y, z) = (r, z, phi) at phi = 0 (y = wafer normal = axis)")
        results["conventions"]["eigenvalue"] = (
            f"beta = m / R_ref (1/um), n_eff = m / (k0 R_ref), R_ref = {R:g} um; azimuthal_order = m "
            "(complex with a PML: Im m > 0 is radiation loss per radian); solver.n_target is an effective index "
            "at R_ref (m_target = n_target k0 R_ref)")
        results["conventions"]["units"] = (
            "lengths um, beta 1/um; fields normalised to 0.5 Re int (E x Z0 H*)_phi dr dy = 1 (power through "
            "a half-plane phi = const)")
        if solver.cyl.tensor_frame == "local":
            results["conventions"]["orientation"] = (
                "tensor_frame local: eps_local = R eps_crystal R^T with lab (x, y, z) read as (r, z, phi) at every "
                "phi, crystal axes co-rotating with phi")
    pml = solver.transform.pml_part()
    if pml is not None:
        wl_ref = _wavelengths(cfg)[0] if cfg.get("wavelength", cfg.get("wavelengths")) is not None else None
        if wl_ref is not None:
            pml.set_wavelength(wl_ref)
        results["solver"]["pml"] = pml.describe()
        results["solver"]["pml"]["note"] = (
            "Complex eigenvalues: Im(n_eff) and loss_dB_per_cm include leakage. Power, effective area, "
            "fractions and gamma are integrated over the physical region (inner box) only; sigma0 is "
            "recomputed at each wavelength from the target reflection.")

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
            if solver.cyl is not None:
                ec = tensor_components(e, CYLINDRICAL)
                tab[-1].update({"eps_cyl_real": ec.real.tolist(), "eps_cyl_imag": ec.imag.tolist()})
        return tab

    dcfg = cfg.get("dispersion")
    if dcfg is not None and driver == "fixed_wavelength":
        results["dispersion"] = _run_dispersion(solver, cfg, dcfg, num_modes, n_target, outdir, verbose, grid, on_mesh, fem_out, sym)
    elif driver == "fixed_wavelength":
        for wl in _wavelengths(cfg):
            t_solve = time.time()
            modes = solver.solve_wavelength(wl, num_modes, n_target)
            entry = {"driver": driver, "wavelength_um": wl, "regions": region_table(wl), "modes": [],
                     "solve_time_s": time.time() - t_solve}
            for md in modes:
                entry["modes"].append(solver.mode_properties(md, group_index=want_ng))
                if outdir and (grid or fem_out):
                    _save_mode(outdir, f"wl{wl:.6g}_m{md.index}",
                               lambda nx, ny, mesh, md=md: sample_fields(solver, md, nx, ny, mesh=mesh),
                               lambda md=md: fem_fields(solver, md, sym), grid, on_mesh, fem_out, entry["modes"][-1])
            results["solves"].append(entry)
            if verbose:
                print(f"wl={wl}: neff=" + ", ".join(f"{m['neff'][0]:.6f}" for m in entry["modes"]))
    elif driver == "fixed_beta":
        mat_wl = float(scfg.get("material_wavelength", _wavelengths(cfg)[0]))
        betas = scfg.get("beta")
        if scfg.get("azimuthal_order") is not None:
            if solver.cyl is None:
                raise ValueError("solver.azimuthal_order needs geometry.coordinates: cylindrical")
            betas = [float(mm) / solver.cyl.R for mm in _orders(scfg["azimuthal_order"])]
        if betas is None:
            k0 = 2 * np.pi / mat_wl
            betas = [k0 * float(n) for n in np.atleast_1d(scfg["neff"])]
        for beta in np.atleast_1d(betas):
            modes = solver.solve_beta(float(beta), mat_wl, num_modes, n_target)
            entry = {"driver": driver, "beta_per_um": float(beta), "material_wavelength_um": mat_wl,
                     "regions": region_table(mat_wl), "modes": []}
            if solver.cyl is not None:
                entry["azimuthal_order"] = float(beta) * solver.cyl.R
            for md in modes:
                props = solver.mode_properties(md, group_index=False)
                entry["modes"].append(props)
            results["solves"].append(entry)
    else:
        raise ValueError(f"unknown driver {driver!r}")

    if sym:
        _rescale_to_full(results, sym["factor"])
        results["symmetry"] = {**sym, "note": (
            f"1/{sym['factor']} of the cross-section was solved. Fields are normalised to unit power on the "
            "computed part; effective_area_um2 and gamma_per_W_per_m are rescaled to the full guide.")}
    results["elapsed_s"] = time.time() - t0
    if outdir and msh.comm.rank == 0:
        with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(_jsonable(results), fh, indent=1)
    return _jsonable(results)


# ------------------------------------------------------------------ acoustic (elastic) modes
def build_elastic_problem(cfg: dict[str, Any], base_dir: str = ".", comm=None):
    from .elastic import ElasticModeSolver, ElasticSettings

    geo = cfg.get("geometry") or {}
    for key in ("twist", "symmetry"):
        if geo.get(key):
            raise ValueError(f"physics: acoustic does not support geometry.{key} yet")
    if (cfg.get("solver") or {}).get("transform"):
        raise ValueError("physics: acoustic does not support solver.transform")
    lib = _library(cfg, base_dir)
    bundle = build_mesh(Geometry.from_dict(geo), comm=comm)
    return ElasticModeSolver(bundle, lib, ElasticSettings.from_dict(cfg.get("solver")))


def _wavenumbers(cfg: dict[str, Any]) -> list[float]:
    q = cfg.get("wavenumber", cfg.get("wavenumbers"))
    if q is None:
        raise ValueError("physics: acoustic needs 'wavenumber' (axial q, 1/um): a number, a list or {start, stop, step}")
    return wavelength_grid(q)


def sample_displacement(solver, md, nx: int, ny: int, mesh: bool = True) -> dict[str, np.ndarray]:
    """Sample u = (u_x, u_y, u_z) of an elastic mode on a regular grid over the whole domain
    (NaN outside the solid); ``region_tag`` from the full mesh for plotting."""
    from dolfinx import geometry

    x0, y0, x1, y1 = solver.bundle.geometry.bounding_box()
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    pts = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]

    def locate(msh):
        tree = geometry.bb_tree(msh, msh.topology.dim)
        cand = geometry.compute_collisions_points(tree, pts)
        coll = geometry.compute_colliding_cells(msh, cand, pts)
        cells = np.full(len(pts), -1, dtype=np.int32)
        for i in range(len(pts)):
            c = coll.links(i)
            if len(c):
                cells[i] = c[0]
        return cells

    cells = locate(solver.mesh)
    ok = cells >= 0
    vals = np.full((len(pts), 3), np.nan + 0j)
    vals[ok] = md.u.eval(pts[ok], cells[ok])
    frame = CYLINDRICAL if solver.cyl is not None else CARTESIAN
    out: dict[str, np.ndarray] = {"x": xs, "y": ys, "frame": np.str_(frame)}
    if solver.cyl is not None:
        out["cyl_axis"] = np.float64(solver.cyl.axis)
    for c, j, sgn in component_map("u", frame):
        out[f"u{c}"] = sgn * vals[:, j].reshape(ny, nx)
    fm = solver.full_mesh
    fc = locate(fm)
    fok = fc >= 0
    tdim = fm.topology.dim
    lookup = np.zeros(fm.topology.index_map(tdim).size_local + fm.topology.index_map(tdim).num_ghosts, np.int32)
    ct = solver.bundle.cell_tags
    lookup[ct.indices] = ct.values
    tags = np.zeros(len(pts), dtype=np.int32)
    tags[fok] = lookup[fc[fok]]
    out["region_tag"] = tags.reshape(ny, nx)
    if mesh:
        out.update(_mesh_fields(solver.mesh, solver.cell_tags, {"u": md.u}, solver.settings.degree, solver.bundle,
                                [r.tag for r in solver.void_regions], frame=frame))
    return out


def fem_displacement(solver, md, props: dict | None = None) -> dict[str, np.ndarray]:
    """Displacement u of an elastic mode in native FEM form (the solver's own Lagrange space;
    :mod:`capivarax.femfield`, format ``capivarax-fem/1``); void regions are not meshed."""
    from .femfield import export_fem

    p = props or {}
    meta = {"mode": md.index, "units": "lengths um; u in arbitrary units (mode normalisation of the solver)",
            "frame": "lab-frame Cartesian components at z = 0; u ~ exp(i(q z - omega t))",
            "element": {"family": "Lagrange", "degree": solver.settings.degree}}
    for k in ("wavenumber_per_um", "frequency_GHz", "frequency_imag_GHz", "family", "azimuthal_order"):
        if k in p:
            meta[k] = p[k]
    for k in ("q", "wavenumber"):
        if hasattr(md, k):
            meta.setdefault("wavenumber_per_um", float(getattr(md, k)))
    frame = CARTESIAN
    if solver.cyl is not None:
        frame = CYLINDRICAL
        meta["frame"] = ("cylindrical components (u_r, u_phi, u_z) at phi = 0, z = rotation axis (mesh y), mesh x = "
                         "r + axis; u ~ exp(i(m phi - omega t))")
        meta["axis"] = solver.cyl.axis
    return export_fem(solver.mesh, solver.cell_tags, {"u": md.u}, solver.settings.degree, continuous=True,
                      kind="acoustic", regions=solver.solid_regions, meta=meta, frame=frame)


def run_acoustic(cfg: dict[str, Any], base_dir: str = ".", write: bool = True, verbose: bool = False) -> dict[str, Any]:
    """``physics: acoustic``: elastic modes at each axial wavenumber ``q`` (1/um).

    Input keys: ``geometry`` (as for optics; regions whose material lacks density/stiffness are
    void), ``wavenumber`` (number, list or ``{start, stop, step}``), ``solver`` (``num_modes``,
    ``element.degree``, ``boundary: free | fixed | {default, left, ...}``,
    ``frequency_target_GHz``, ``center``), ``output`` (``directory``, ``fields.grid``).
    ``geometry.pml`` (rectangular or circular, as for optics) makes the problem non-Hermitian: leaky
    modes get a complex frequency at real ``q``; ``solver.frequency_target_GHz`` is then required
    (it sets the PML strength through the transverse wavenumber of the radiated bulk waves).
    """
    t0 = time.time()
    solver = build_elastic_problem(cfg, base_dir)
    scfg = cfg.get("solver", {}) or {}
    ocfg = cfg.get("output", {}) or {}
    num_modes = int(scfg.get("num_modes", 8))
    outdir = os.path.join(base_dir, ocfg.get("directory", "out")) if write else None
    grid, on_mesh, fem_out = _field_output(ocfg)
    msh = solver.mesh
    if outdir and msh.comm.rank == 0:
        os.makedirs(outdir, exist_ok=True)
    fm = solver.full_mesh
    results: dict[str, Any] = {
        "format": "capivarax-results/1",
        "code_version": __version__,
        "physics": "acoustic",
        "name": cfg.get("name", ""),
        "input": cfg,
        "mesh": {
            "num_cells": int(fm.topology.index_map(2).size_global),
            "num_cells_solid": int(msh.topology.index_map(2).size_global),
            "num_vertices": int(fm.topology.index_map(0).size_global),
            "geometric_order": int(msh.geometry.cmap.degree),
            "num_dofs": solver.num_dofs(),
            "num_clamped_facets": int(len(solver.clamped_facets)),
            "num_constrained_dofs": solver.num_constrained_dofs(),
            "element": {"family": "Lagrange (vector, 3 components)", "degree": solver.settings.degree},
        },
        "solver": {
            "driver": "fixed_wavenumber",
            "eigenproblem": ("generalised Hermitian in Omega^2 (SLEPc EPS), shift-and-invert" if solver.pml is None
                             else "generalised non-Hermitian in Omega^2 (SLEPc EPS, PML), shift-and-invert; "
                                  "complex Omega at real q"),
            "boundary": dict(solver.settings.boundary),
            "tolerance": solver.settings.tol,
            "num_modes_requested": num_modes,
            "frequency_target_GHz": solver.settings.frequency_target_GHz,
            "solid_regions": [r.name for r in solver.solid_regions],
            "void_regions": [r.name for r in solver.void_regions],
            "mpi_processes": int(msh.comm.size),
        },
        "conventions": {
            "frame": "x, y transverse (mesh); z propagation; displacement ~ exp(i(q z - Omega t))",
            "orientation": "C_lab = M C_crystal M^T (Bond matrix of R); columns of R are crystal axes in lab coordinates",
            "units": "lengths um, q 1/um, frequency GHz (Omega/2pi), velocities m/s; "
                     "u normalised to int (rho/rho_max) |u|^2 dA = 1 um^2 over the solid",
            "mode_labels": "azimuthal_order and family (L, T, F, n2, ...) refer to the axis solver.center",
        },
        "regions": [{
            "name": r.name, "tag": r.tag, "material": r.material, "orientation": r.orientation,
            "density_kg_per_m3": solver.region_density(r),
            "stiffness_lab_voigt_Pa": solver.region_stiffness(r).tolist(),
            **({"stiffness_cyl_voigt_Pa": voigt_components(solver.region_stiffness(r), CYLINDRICAL).tolist()}
               if solver.cyl is not None else {}),
        } for r in solver.solid_regions],
        "solves": [],
    }
    cyl = solver.cyl is not None
    if cyl:
        results["coordinates"] = dict(solver.bundle.geometry.coordinates)
        results["solver"]["driver"] = "fixed_azimuthal_order"
        results["conventions"]["frame"] = (
            "cylindrical (axisymmetric resonator): mesh x = r + axis (radial), mesh y = z (rotation axis); "
            "u ~ exp(i(m phi - Omega t)) with cylindrical components (u_r, u_phi, u_z) in the right-handed frame "
            "(r, phi, z); stiffness reported as stiffness_cyl_voigt_Pa in Voigt order (rr, phiphi, zz, phiz, rz, "
            "rphi). Crystal orientation is given in the lab frame (x, y, z) = (r, z, phi) at phi = 0")
        results["conventions"]["mode_labels"] = (
            f"azimuthal_order m is the input; wavenumber_per_um = m / R_ref, phase/group velocities at R_ref = "
            f"{solver.cyl.R:g} um (Omega R / m, R dOmega/dm)")
        results["conventions"]["units"] += "; normalisation and fractions integrate rho |u|^2 r dr dy"
    if solver.pml is not None:
        results["conventions"]["leaky_modes"] = (
            "PML: real q, complex Omega = 2 pi (f - i f_imag'), frequency_imag_GHz = Im(Omega)/2pi < 0 for a "
            "decaying mode; quality_factor = Re/(-2 Im); attenuation_per_m = -Im(Omega)/v_g (amplitude), "
            "loss_dB_per_cm = 8.686 x attenuation/100. Integrals (normalisation, fractions) cover the "
            "physical region only.")
    rows = []
    if cyl:
        if cfg.get("azimuthal_order") is None:
            raise ValueError("physics: acoustic in cylindrical coordinates needs 'azimuthal_order' (m): a number, "
                             "a list or {start, stop, step}")
        params = _orders(cfg["azimuthal_order"])
    else:
        params = _wavenumbers(cfg)
    for q in params:
        ts = time.time()
        modes = solver.solve_wavenumber(q, num_modes)
        entry = {"driver": "fixed_wavenumber", "wavenumber_per_um": q * solver.q_scale, "modes": [],
                 "solve_time_s": 0.0}
        if cyl:
            entry["driver"] = "fixed_azimuthal_order"
            entry["azimuthal_order"] = q
        for md in modes:
            p = solver.mode_properties(md)
            if outdir and (grid or fem_out):
                _save_mode(outdir, (f"order{q:g}_m{md.index}" if cyl else f"q{q:.6g}_m{md.index}"),
                           lambda nx, ny, mesh, md=md: sample_displacement(solver, md, nx, ny, mesh=mesh),
                           lambda md=md, p=p: fem_displacement(solver, md, p), grid, on_mesh, fem_out, p)
            entry["modes"].append(p)
            rows.append([q * solver.q_scale, md.index, p["frequency_GHz"], p["phase_velocity_m_per_s"], p["group_velocity_m_per_s"],
                         p["azimuthal_order"], p["torsional_fraction"], p["axial_fraction"]]
                        + ([p["frequency_imag_GHz"], p["quality_factor"], p["loss_dB_per_cm"], p["pml_energy_fraction"]]
                           if solver.pml is not None else []))
        entry["solve_time_s"] = time.time() - ts
        if solver.pml is not None:
            entry["pml"] = solver.pml_describe()
            results["solver"]["pml"] = entry["pml"]
        results["solves"].append(entry)
        if verbose:
            lab = f"m={q:g}" if cyl else f"q={q:.6g}/um"
            print(f"{lab}: f[GHz]=" + ", ".join(f"{m['frequency_GHz']:.5f}{m['family']}" for m in entry["modes"]))
    keys = ["wavenumber_per_um", "mode", "frequency_GHz", "phase_velocity_m_per_s", "group_velocity_m_per_s",
            "azimuthal_order", "torsional_fraction", "axial_fraction"]
    if solver.pml is not None:
        keys += ["frequency_imag_GHz", "quality_factor", "loss_dB_per_cm", "pml_energy_fraction"]
    arr = np.asarray(rows, float).reshape(-1, len(keys))
    results["acoustic_dispersion"] = {k: arr[:, i].tolist() for i, k in enumerate(keys)}
    results["elapsed_s"] = time.time() - t0
    if outdir and msh.comm.rank == 0:
        np.savetxt(os.path.join(outdir, "acoustic_dispersion.csv"), arr, delimiter=",", header=",".join(keys), comments="")
        with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(_jsonable(results), fh, indent=1)
    return _jsonable(results)


def _rescale_to_full(results: dict[str, Any], factor: int) -> None:
    """Refer the power-normalised scalars of a symmetry-reduced solve to the full cross-section.

    With unit power on 1/f of the guide, A_eff = (int |E|^2)^2 / int |E|^4 is f times smaller and
    gamma (~ int |E|^4 / P^2) f times larger than for the full mode.
    """
    def fix(d: dict[str, Any]) -> None:
        for key, mul in (("effective_area_um2", float(factor)), ("gamma_per_W_per_m", 1.0 / factor)):
            if d.get(key) is not None:
                d[key] = (np.asarray(d[key], float) * mul).tolist() if isinstance(d[key], (list, np.ndarray)) else d[key] * mul

    for s in results.get("solves", []):
        for md in s.get("modes", []):
            fix(md)
    if isinstance(results.get("dispersion"), dict):
        fix(results["dispersion"].get("table", {}))


def _run_dispersion(solver, cfg, dcfg, num_modes, n_target, outdir, verbose, grid=None, on_mesh=True,
                    fem_out=False, sym=None) -> dict[str, Any]:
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
    if outdir and (grid or fem_out):
        # Fields of the tracked mode at every wavelength, listed in table order.
        files, fem_files = [], []
        for i in order:
            md = track[i]
            rec: dict[str, Any] = {}
            _save_mode(outdir, f"wl{md.wavelength:.6g}_tracked",
                       lambda nx, ny, mesh, md=md: sample_fields(solver, md, nx, ny, mesh=mesh),
                       lambda md=md: fem_fields(solver, md, sym), grid, on_mesh, fem_out, rec)
            files.append(rec.get("field_file"))
            fem_files.append(rec.get("fem_file"))
        if grid:
            out["field_files"] = files
        if fem_out:
            out["fem_files"] = fem_files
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
