# capivarax: notes for Claude

capivarax is a FEniCSx vector FEM solver for optical and acoustic (elastic) modes of waveguide
cross-sections, with anisotropic crystals, twisted guides, PMLs and Brillouin gain. Every run is
driven by one declarative input (YAML/JSON, schema in `src/capivarax/schema/input.schema.json`).
The user is an FEM and photonics specialist: write at that level.

## Writing a geometry: use the Python API

When asked for a structure ("a Si3N4 ring 1.6 x 0.8 with 100 nm oxide on top", "a PCF with 4
rings"), write a short Python script against `capivarax.builder` that builds a `Model` and saves
the input YAML. Don't hand-edit YAML unless asked. Full reference: `docs/python_api.md`. Worked
scripts: `examples/python/` (each reproduces a shipped `examples/*.yaml`).

```python
from capivarax.builder import Model, rect, circle, ridge

m = Model("Si3N4 ring waveguide, 100 nm top cladding")
m.domain(rect(6.0, 5.0), "Air")                          # background: rectangle or circle
m.layer("clad", -2.5, 0.5, "SiO2")                       # full-width layer y0..y1
m.add("core", rect(1.6, 0.8), "Si3N4", mesh_size=0.06)   # later regions win where they overlap
m.mesh(size=0.3)
m.set(wavelength=1.55, solver={"num_modes": 4, "element": {"family": "N1curl", "degree": 2}})
for w in m.check():                                      # raises GeometryError on errors
    print("warning:", w)
m.plot("si3n4.png")                                      # quick look, no gmsh needed
m.save("si3n4.yaml")                                     # then: capivarax run si3n4.yaml
```

### Conventions (they are the solver's; do not change them)
* Lengths in **um**, wavelengths in um, angles in **degrees** counter-clockwise.
* `x` horizontal, `y` = wafer normal (up), `z` = propagation. A substrate is at negative `y`.
* Shapes are centred: `rect(width, height, center)`, `circle(radius, center)`,
  `trapezoid(bottom_width, top_width, height, center)` with `center` at mid-height.
  `ridge(width, height, sidewall_deg, base_y=...)` stands a trapezoid on `y = base_y`; `width` is the
  top width, `sidewall_deg` the wall-to-substrate angle (90 = vertical).
* **Order matters**: the domain is the background, then regions in the order added; a later
  region overrides earlier ones where they overlap. Build from the outside in: substrate and
  claddings first, the core last. A region added for mesh refinement only can repeat the
  surrounding material.
* Region names are unique identifiers (letters, digits, `_ . -`); the solver uses them for power
  fractions (`solver.select.region`), sweeps (`@rotate/<region>/...`) and plots.
* Materials are names from the library (`capivarax materials` lists them: Air, Al2O3, KTP,
  LiNbO3, Si, Si3N4, SiO2, Vacuum; `materials: {library: [builtin, numbat]}` adds NumBAT's) or
  inline ones: `m.define_material("glass", {"optical": {"type": "isotropic", "n": 1.45}})`.
* Crystal orientation per region: `orientation="x-cut-y-prop"` or a dict spec
  (`docs/conventions.md`).
* Mirror symmetry halves/quarters the problem: `m.symmetry(x="pec")` keeps `x >= x_c`; quasi-TE
  fundamental needs `x="pec"`, quasi-TM `x="pmc"`. Everything must be mirror symmetric
  (`check()` warns otherwise); not with `twist`.
* Leaky modes: `m.pml(thickness, ...)` (rectangular frame, or `shape="circular"`).
  Twisted guides: `m.twist(period_mm=...)` (isotropic only). Ring/disk resonators: `m.cylindrical(...)`
  (`x` becomes the radius; see `docs/cylindrical.md`).
* Physics blocks (`wavelength`, `solver`, `output`, `physics`, `wavenumber`, `acoustic_solver`,
  `brillouin`, `dispersion`) go through `m.set(...)` verbatim; their keys are in the schema and in
  `examples/*.yaml`. The builder holds no physics.
* `output.directory` is relative to the YAML file's folder.
* If the user has the UI open (`capivarax ui --folder DIR`), save into that folder: the UI picks the
  input and its results up by itself (folder watching, `docs/ui.md`).

### Checking before running
1. `m.check()`: schema, unknown materials, regions outside the domain (error), cut off by the
   domain edge, completely hidden by later regions, or breaking a requested symmetry (warnings).
2. `m.plot("x.png")`: look at it; regions are drawn in painter's order like the mesher.
3. `m.mesh_summary()` (needs gmsh + DOLFINx): triangles per region and element sizes, the same
   mesh `capivarax run` will build. Every region should own cells; a thin layer needs
   `mesh_size` below its thickness.
4. `m.run()` or `capivarax run file.yaml`. From the shell, `capivarax check file.yaml --plot x.png --mesh`
   does 1-3 for any YAML.

Mesh guidance: global `mesh(size=...)` about lambda/(4 n_clad) for optics; `mesh_size` in high-index
cores about lambda/(10 n_core); `edge_mesh_size` + `edge_distance` for thin walls and sharp corners;
`mesh(order=2)` for curved boundaries (circles, rings, PCF holes) with degree-2 elements.
`m.refine("core", mesh_size=..., edge_mesh_size=...)` changes an existing region's sizes;
`m.mesh_zone(rect(...) or circle(...), size=, transition=)` refines an area across materials without
adding a region (slots, coupler gaps); `m.copy().scale_mesh(f)` scales every size; `m.plot_mesh(color_by="size")`
draws the real mesh.

## Running and inspecting simulations: `capivarax.api`

For anything beyond "write the YAML and run it" (loops, sweeps, custom post-processing, FEM data),
keep the problem live in Python instead of writing files. Full reference: `docs/python_api.md`
("Simulations from Python"); examples `examples/python/fem_data_tour.py`,
`width_wavelength_sweep.py`, `mesh_convergence.py`, `brillouin_api.py`.

```python
from capivarax import api
sim = m.optical()                         # mesh + solver in memory (also api.optical("x.yaml"))
modes = sim.solve(1.55, num_modes=4)       # OpticalMode: neff, beta, properties (= results.json record)
modes[0].properties["effective_area_um2"]; modes[0].plot("|E|")      # also "Ex", "Sz", part="real"
f = modes[0].field()                       # FEMField: f.eval("Ex", x, y), f.integrate(...)
sim.mesh.summary(); sim.dofs.counts()      # MeshData / DofInfo (subspace, entity, coords, constrained)
A = sim.matrices(1.55)                     # scipy CSR K0, K1, K2, M; T = K0 + b K1 + b^2 K2 - k0^2 M
A.reduced(); A.residual(modes[0])          # free dofs only; check against the solver
ac = sim.acoustic(); ac.solve(q)           # elastic modes on the same mesh (AcousticMode)
b = m.brillouin(); r = b.run(num_acoustic=40)   # couplings, b.spectrum(f, r["couplings"]), b.maps(...)
b.modal_spectrum(f, r); b.driven(f, r)          # lossy/leaky acoustics: left/right modal sum, driven problem
g = b.gain(r, method="auto", compare=True)      # brillouin.method: energy|modal|driven|auto; g.lines, g.warnings
k = sim.kerr_overlaps(sim.track(wls), [(0, 5, 5, 10)], radius_um=100)  # LLE Kerr couplings per mode quartet
res = api.sweep(fn, width=[...], wl=[...])      # fn(**point) -> dict of numbers; res.grid/plot/save
api.mesh_convergence(m, [2, 1, 0.5], lambda s: {"neff": s.solve(1.55, 1)[0].neff.real})
```
* Brillouin loss: `brillouin.mechanical_q` (uniform), `viscosity: true` (material eta), `m.pml(...)` (acoustic
  problem only: leaky elastic modes). `brillouin.method` (default auto: energy if Hermitian, driven for
  low-Q bands, else modal) picks the reported `gain_spectrum`; compare `b.spectrum` / `b.modal_spectrum` /
  `b.driven` (`docs/brillouin.md`, `validation/brillouin_left_right/`).
* Second-order processes: `physics: chi2` or `api.chi2(m)` (SHG, SFG, DFG, SPDC; `docs/chi2.md`). Needs a region with a
  `d` tensor (LiNbO3, KTP). In x-cut LiNbO3 the quasi-TE second harmonic is not mode 0: solve 4-6 modes.
* Sweeps: put geometry parameters first and cache the simulation per geometry with
  `functools.lru_cache(maxsize=1)`, so wavelength/material points reuse the mesh. `sim.set_material`
  and `sim.set_orientation` change a live problem without remeshing; geometry needs a new `m.optical()`.
* `sim.solver` / `mode.function` / `mode.expressions()` give the dolfinx-level objects for anything
  not wrapped. Matrix and dof access is serial.
* Plots: every object has `.plot(..., ax=, path=)`; functions in `capivarax.plotting`. In a script
  save with `path=`; in a notebook or the VS Code interactive window they show inline.

## Repository
* `src/capivarax/builder.py`: the geometry API (no FEM imports at module level);
  `src/capivarax/api.py`: live simulations, FEM data, matrices, sweeps; `plotting.py`: plots.
* `src/capivarax/geometry.py`: YAML geometry -> gmsh mesh; `runner.py`: `capivarax run`.
* `src/capivarax/crystal.py`: bulk plane waves (slowness, index surfaces), rotated tensor components, material
  dispersion; shown by the UI's Material library tab (`ui/library_tab.py`, `ui/library_view.py`).
* Solvers: `solver.py` (optics), `elastic.py` (acoustics), `brillouin.py`; UI in `src/capivarax/ui`
  (holds no physics: it edits the YAML and runs the CLI).
* Tests: `pytest -m "not slow"` (needs the conda env from `environment.yml`, Linux/macOS or WSL).
* Keep the builder's output identical to hand-written YAML: any new geometry key goes in the
  schema, `geometry.py` and the builder together, with a test.
