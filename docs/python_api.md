# Python API: geometry (`capivarax.builder`) and simulations (`capivarax.api`)

A script builds the cross-section from shapes and writes the same input YAML that
`capivarax run` and the browser UI read. Loops, parameters and arithmetic stay in Python, the
YAML stays the reproducible record, and the API is small enough for an assistant (Claude in
VS Code, say) to write against reliably: `CLAUDE.md` at the repository root is the short guide
for that.

```python
from capivarax.builder import Model, rect, ridge

m = Model("x-cut TFLN ridge")
m.domain(rect(8.0, 5.0, center=(0, 0.5)), "Air")
m.layer("box", -2.0, 0.0, "SiO2")
m.layer("slab", 0.0, 0.3, "LiNbO3", orientation="x-cut-y-prop", mesh_size=0.04)
m.add("ridge", ridge(1.2, 0.3, 60, base_y=0.3), "LiNbO3", orientation="x-cut-y-prop", mesh_size=0.04)
m.mesh(size=0.25)
m.set(wavelength=1.55, solver={"num_modes": 4, "element": {"family": "N1curl", "degree": 2}})
m.check(); m.plot("tfln.png"); m.save("tfln.yaml")       # capivarax run tfln.yaml, or m.run()
```

Units and frame as everywhere in capivarax (`docs/conventions.md`): um, degrees, `y` = wafer
normal, `z` = propagation.

With the browser UI open on the same folder (`capivarax ui --folder DIR`), `m.save(...)` and
`m.run(...)` show up there as they happen: see "folder watching" in `docs/ui.md`.

## Shapes

| constructor | YAML shape | notes |
|---|---|---|
| `rect(width, height, center=(0, 0))` | `rectangle` | |
| `box(x0, y0, x1, y1)` | `rectangle` | from two corners |
| `circle(radius, center)` | `circle` | |
| `ellipse(rx, ry, center)` | `ellipse` | axis-aligned |
| `polygon(points)` | `polygon` | closed automatically, stored counter-clockwise |
| `trapezoid(bottom_width, top_width, height, center)` | `trapezoid` | `center` at mid-height |
| `ridge(width, height, sidewall_deg=90, base_y=0, x=0, width_at="top")` | `trapezoid` | etched ridge standing on `y = base_y`; wall-to-substrate angle |
| `hole_lattice(pitch, radius= or diameter=, rings, lattice="hexagonal", missing=1, center)` | `hole_lattice` | many holes, one region (PCF cladding) |

Shapes are immutable values with `translate(dx, dy)`, `moved_to(x, y)`, `rotate(deg, about=None)`,
`mirror("x"|"y", at=0)`, and queries `bbox()`, `area()`, `contains(x, y)`, `outlines()`.
A rectangle or trapezoid rotated by a non-multiple of 90 deg becomes a polygon; ellipses only
rotate by multiples of 90 deg and hole lattices by their symmetry angle.

## Model

| method | effect |
|---|---|
| `Model(name, physics=None, **blocks)` | new input; `blocks` as in `set` |
| `domain(shape, material, name="domain", ...)` | background rectangle or circle |
| `add(name, shape, material, orientation=, mesh_size=, edge_mesh_size=, edge_distance=)` | region; later wins |
| `layer(name, y0, y1, material, ...)` | full-width horizontal layer (rectangular domain) |
| `layers([(name, thickness, material), ...], start=y)` | stack going up from `y` |
| `ring(name, r_in, r_out, material, center=, fill=None, fill_name=None, ...)` | annulus: disk `name` plus inner disk of `fill` (default: what was at the centre) |
| `remove(name)`, `region(name)`, `regions` | edit and inspect |
| `mesh(size=, order=, algorithm=)` | global mesh controls |
| `symmetry(x=, y=)` | `"pec"`/`"pmc"` wall on the domain's mid-planes |
| `pml(thickness, **options)` | `shape`, `order`, `reflection`, `sides`, ... as in the YAML |
| `twist(period_mm= or rate= ...)` | helicoidal guide |
| `cylindrical(axis=0, reference_radius=None, tensor_frame=None)` | axisymmetric resonator |
| `define_material(name, spec)` | inline material under `materials.define` |
| `set(**blocks)` | top-level blocks verbatim (`wavelength`, `solver`, `output`, `physics`, ...); `None` removes |
| `material_at(x, y)`, `region_at(x, y)`, `materials_used()` | point queries |
| `to_dict()`, `to_yaml(header=)`, `save(path)` | output; `save` runs `check()` first |
| `Model.from_yaml(path)`, `Model.from_dict(cfg)` | load an existing input to modify it in Python |
| `check(materials=True, raise_on_warning=False)` | raises `GeometryError` on errors, returns warnings |
| `plot(path=None, ax=None)` | matplotlib drawing of the regions, PML edge and symmetry cut |
| `build_mesh()`, `mesh_arrays()`, `mesh_summary()` | gmsh mesh exactly as `capivarax run` builds it (needs DOLFINx) |
| `refine(name, mesh_size=, edge_mesh_size=, edge_distance=, clear=False)` | change the mesh controls of an existing region |
| `mesh_zone(shape, size, transition=0, name=None)` | mesh-only refinement zone (rectangle or circle), whatever the materials there (`geometry.mesh.refine`) |
| `scale_mesh(factor)` | multiply every element size (global, per region, zones) by `factor` |
| `mesh_controls()` | global and per-region mesh settings |
| `plot_mesh(path=None, ax=None, color_by="region")` | build and draw the mesh (`"region"`, `"material"`, `"size"`, `"quality"`) |
| `optical()`, `acoustic()`, `brillouin()`, `chi2()`, `simulation()` | live simulation (see below), no files written |
| `run(path=None)` | save and solve; returns the results dict |

`check()` reports as **errors**: schema violations, unknown materials, a region entirely outside
the domain, a rectangular PML on a circular domain, symmetry with twist. As **warnings**: no
wavelength/wavenumber yet, a region cut off by the domain edge, a region completely covered by
later regions (it would get no cells), a PML over half the domain, a region that is not mirror
symmetric about a requested symmetry plane.

From the shell, `capivarax check input.yaml [--plot geom.png] [--mesh]` runs the same checks on
any YAML input.

## Mesh density

Element sizes are set at three levels, and the smallest one wins at every point:

* global: `m.mesh(size=0.3)` (and `order=2` for curved cells);
* per region: `mesh_size` (inside), `edge_mesh_size` + `edge_distance` (along its boundary, graded
  to the global size) given to `add`/`layer`/`ring`, or changed later with `m.refine("core", ...)`;
* per zone, independent of the materials: `m.mesh_zone(rect(0.2, 0.35), size=0.015, transition=0.1)`
  (YAML `geometry.mesh.refine: [{shape: rectangle, center, width, height, size, transition}]`,
  circles with `radius`). A zone does not create a region, so it can cover a slot, a coupler gap or
  the evanescent tail of a mode across several materials.

`m.plot()` draws the zones dotted; `m.plot_mesh(color_by="size")` shows the mesh `capivarax run` will
build; `m.copy().scale_mesh(0.5)` halves every size for a convergence check.

## Simulations from Python (`capivarax.api`)

`capivarax.api` keeps a problem *live*: mesh, function spaces, materials and solver stay in memory,
so a script, notebook or VS Code session can solve, inspect the FEM data and post-process without
writing files. The numbers are the ones `capivarax run` writes to `results.json` (same
normalisation, same symmetry rescaling; the tests check this).

```python
from capivarax import api
sim = m.optical()                    # or api.optical(m), api.optical("x.yaml"), api.load(...)
modes = sim.solve(1.55, num_modes=4)            # fixed wavelength; sim.solve_beta(neff=1.8) fixed beta
md = modes[0]
md.neff, md.beta, md.properties["effective_area_um2"], md.properties["group_index"]
f = md.field()                       # FEMField on the FEM triangles: f.eval, f.integrate, f.refine
md.plot("|E|"); md.plot("Ex", part="real"); md.plot("Sz")
sim.mesh.summary(); sim.mesh.plot(color_by="size")
sim.dofs.counts(); sim.dofs.plot(mesh=sim.mesh)
A = sim.matrices(1.55)               # scipy.sparse CSR: A.K0, A.K1, A.K2, A.M
A.residual(md)                       # ||T(beta) u|| / ||K(beta) u||
```

### Objects

| object | what it holds |
|---|---|
| `OpticalSimulation` | `solve(wl, num_modes, n_target, backward)`, `solve_beta(beta= or neff=, material_wavelength=)`, `track(wls)`, `dispersion(wls)` (beta_1..4, D, ...), `kerr_overlaps(modes, quartets, radius_um=)` (per-mode Kerr couplings g_{mu nu eta rho} of a comb, rank-1 check), `overlap(a, b)`, `matrices(wl, raw=False)`, `mesh`, `dofs`, `info()`, `tensors(wl)`, `permittivity(region)`, `set_material(region, name)`, `set_orientation(region, spec)`, `define_material(name, spec)`, `acoustic()`; `solver`, `bundle`, `V` are the dolfinx-level objects |
| `AcousticSimulation` | `solve(q, num_modes, frequency_target_GHz)`, `matrices(q, raw=False)`, `mesh` (solid sub-mesh), `full_mesh`, `dofs`, `scales()`, `stiffness(region)`, `set_material`, `set_orientation`; `solver` is the `ElasticModeSolver` |
| `BrillouinSimulation` | `run(pump=, stokes=, scattering=, num_acoustic=, mechanical_q=, viscosity=, frequency_target_GHz=)` returns optical modes, pump, Stokes, q, acoustic modes, their couplings and the left/right `analysis`; `spectrum(f, couplings)` (Lorentzians, energy norm), `modal_spectrum(f, res)` (left/right, complex norm), `driven(f, res, fields_at=)` (driven acoustic problem: gain and displacement), `driven_grid(res, f0, f1, points)`; `gain(res, method='auto', start_GHz=, stop_GHz=, compare=True)` -> `GainSpectrum` (the method used and why, per-line Q / linewidth / `G^`, warnings, `plot()`; `brillouin.method` in `docs/brillouin.md`); `coupling(p, s, a)`, `maps(p, s, a)` (integrand FEMField), `stokes_mode(mode)`, `wavenumber(p, s)`. `geometry.pml` acts on the acoustic problem only (`docs/brillouin.md`) |
| `Chi2Simulation` | `run(process, wavelength, signal=, num_modes=, qpm=, length_mm=)` returns the modes of every wave and all `couplings`, strongest first (`kappa_per_sqrtW_cm`, `crystal_components`, `lab_components`, `qpm_period_um`, ...); `coupling(m1, m2, m3, process)`, `maps(m1, m2, m3, process)` (integrand FEMField), `dispersion(start_um, stop_um, points=)` (branches), `tuning(result, coupling, branches, length_mm=, period_um=)` (`docs/chi2.md`) |
| `OpticalMode` / `AcousticMode` | `beta`, `neff`, `k0`, `wavelength` / `q`, `frequency_GHz`, `omega`, `family`; `properties` (the `results.json` record), `vector` (eigenvector in the dof numbering), `parts()` (split by subspace), `field()` (FEMField), `eval(x, y)`, `plot(component)`, `save(path)` (`fem_*.npz`), `function` (dolfinx), `expressions()` (UFL E and Z0 H, optics), `raw` (solver object) |
| `MeshData` | `points`, `triangles`, `cell_tags`, `regions`, `nodes`/`cells` (curved geometry), `cell_sizes()`, `areas()`, `quality()`, `region_cells(name)`, `summary()`, `plot()` |
| `DofInfo` | per dof: `space` (`e_t`/`e_z`, `u_x`/`u_y`/`u_z`), `entity_dim`, `entity`, `coords`, `constrained`; `free`, `cell_dofs[label]` (C, k), `of(label)`, `counts()`, `plot()` |
| `Matrices` | `K0`, `K1`, `K2`, `M` (scipy CSR, complex), `stiffness(p)`, `T(p, lam)`, `reduced()`, `restrict(x)`/`expand(x)`, `residual(mode)`, `quadratic_form(key, x, y)`, `spy(key)`, `constrained`, `scales` |

### FEM matrices

Optics, unknowns `u = (e_t, e_z)` (Nedelec x Lagrange, `docs/formulation.md`):
`T(beta, k0) = K0 + beta K1 + beta^2 K2 - k0^2 M`; at fixed wavelength the solver finds `beta`
(quadratic), at fixed `beta` it finds `k0^2` (generalised). Materials and the PML are evaluated at
the wavelength given to `matrices(wl)`. Acoustics, `u = (u_x, u_y, u_z)`:
`(K0 + q K1 + q^2 K2) u = lambda M u` with stiffness and density divided by `c_ref` and `rho_ref` and
`Omega^2 = lambda omega_scale^2` (`Matrices.scales`).

By default the matrices are exactly those the eigensolver uses: Dirichlet (PEC, clamped, mirror,
axis) rows and columns zeroed, 1 on the `K0` diagonal and 0 on the other blocks, so constrained dofs
decouple. `A.reduced()` keeps the free dofs only (what to hand to `scipy.sparse.linalg.eigs`);
`matrices(raw=True)` assembles with no boundary conditions. Matrix and dof access is serial.

```python
import scipy.sparse.linalg as sla
R = sim.matrices(1.55).reduced()
lam, v = sla.eigs(R.stiffness(md.beta.real), k=3, M=R.M, sigma=(2 * np.pi / 1.55) ** 2)  # -> k0^2
u = R.expand(v[:, 0], sim.dofs.n)    # back to the full dof vector
```

### Changing things without remeshing

`sim.set_material`, `sim.set_orientation` and the wavelength act on the live problem; a new
geometry or mesh needs a new simulation (`m.optical()` again). Material changes in an acoustic
problem must keep the region solid.

### Sweeps

`api.sweep(fn, **grid)` evaluates `fn(**point)` over the nested grid (first keyword outermost).
`fn` returns a dict of numbers (nested dicts become `a.b` columns); failures are recorded in
`res.errors` and the sweep goes on; `save=` writes `.csv`/`.json` after every point.

```python
import functools

@functools.lru_cache(maxsize=1)                # one mesh per width; wavelengths reuse it
def sim_for(width):
    return build(width).optical()

def point(width, wl):
    md = sim_for(width).solve(wl, num_modes=1)[0]
    return {"neff": md.neff.real, "aeff": md.properties["effective_area_um2"]}

res = api.sweep(point, width=[1.0, 1.2, 1.4], wl=np.linspace(1.5, 1.6, 5), save="out/sweep.csv")
res["neff"]; res.grid("neff"); res.plot("wl", "neff", by="width"); res.to_pandas()
```

`api.mesh_convergence(m, factors, measure)` re-solves `m.copy().scale_mesh(f)` for each factor and
adds `num_dofs`, `triangles`, `h_min` to what `measure(sim)` returns.

File-based sweeps for the browser UI (`capivarax batch`, one input directory per point) remain in
`capivarax.ui.sweeps`; `api.sweep` is the in-process counterpart.

### Plots

`capivarax.plotting`: `plot_mesh`, `plot_dofs`, `plot_spy`, `plot_field` (any FEMField, including
saved `fem_*.npz` files and Brillouin integrand maps), `plot_sweep`. They take `ax=` and `path=`
and return the matplotlib axes; the backend is left alone, so plots show inline in Jupyter and the
VS Code interactive window.

## Examples

`examples/python/`: `si3n4_ring_air_top.py`, `capillary_arf.py` (ring + PML + quarter symmetry),
`twisted_pcf.py` (hole lattice + twist) and `tfln_ridge_xcut.py` reproduce the YAML examples of the
same name (the tests check this); `coupler_gap_scan.py` writes one input per coupler gap and, with
`--run`, prints the supermode splitting and coupling length.

API examples: `fem_data_tour.py` (mesh, dofs, scipy matrices cross-checked with `scipy.sparse.linalg.eigs`,
mode plots), `width_wavelength_sweep.py` (cached simulations, two-parameter sweep),
`mesh_convergence.py` (slot waveguide with a refinement zone, convergence of n_eff and A_eff),
`brillouin_api.py` (silica rod SBS: couplings, spectrum, integrand map) and `chi2_shg_spdc.py` (SHG and
SPDC in a TFLN ridge).
