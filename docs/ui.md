# Browser interface

`capivarax ui` serves a Panel application (Bokeh server) with Plotly figures. It runs on the same
conda environment as the solver (`panel`, `plotly` and `pandas` are in `environment.yml`; with pip,
`pip install -e .[ui]`).

## Design
* **One code path.** The UI edits the declarative input (the YAML the CLI reads) and calls
  `capivarax mesh input.yaml`, `capivarax run input.yaml` and `capivarax batch <sweep dir>` in a subprocess. Results come back
  through `results.json` and the sampled-field `.npz` files. Material and orientation previews call
  `capivarax.materials`, `capivarax.rotations` and `capivarax.crystal` directly. No physics lives in `capivarax.ui`;
  dispersion quantities (beta2, D, gamma, D_int) are displayed exactly as the solver wrote them. The one
  exception is D_int at another pump or ring radius, which the Dispersion tab recomputes from the saved
  sweep with the solver's own `capivarax.dispersion.resonator_dispersion`.
* **Subprocess per job.** The server never imports DOLFINx/PETSc, stays responsive during a solve,
  can cancel a run, and isolates gmsh/MPI state between users.
* **Reproducible runs.** Each run gets `runs/<timestamp>_<name>/` in the workspace with its
  `input.yaml` and `out/`. Repeat it from a shell with `capivarax run input.yaml`.
* `ui/model.py` (inputs, jobs, results parsing), `ui/sweeps.py` (parameter sweeps), `ui/expr.py`
  (field expressions) and `ui/plots.py` (Plotly figures) do not import Panel, so they can be reused from Jupyter or another front end.

## Optical and mechanical solver
The sidebar switch chooses the solver, and both solvers use the same tabs in the same order:

| | Optical | Mechanical |
|---|---|---|
| Structure, Materials & orientation, Mesh | shared (twist card optical only) | shared; void regions hatched |
| Boundaries | outer wall (PEC/PMC), symmetry planes, PML | domain edges (free/clamped), solid and void, picked surface segments |
| Boundaries | outer boundary (PEC/PMC), **domain symmetry** (PEC/PMC wall on the vertical and/or horizontal mirror plane; the discarded part is shaded), **PML** (rectangular or circular); mechanical: domain edges, solid/void list and picked clamped segments |
| Run & sweeps | wavelength(s), tracked-mode dispersion, cascaded parameter sweeps, solver, output, run | axial wavenumber(s) q, q = 2β helper, solver, output, run |
| Modes | results list, mode table, field viewer | acoustic results list, mode table, displacement maps |
| Dispersion | n_eff, n_g, β₂, D, γ, D_int vs λ or f | frequency, phase and group velocity vs q |
| Sweeps | parameter-sweep explorer | (not yet) |

**Switching converts the input.** The YAML is always for the solver shown. Moving the switch keeps
`name`, `materials` and `geometry`, puts the other solver's settings aside (wavelengths, dispersion,
PML, symmetry and twist for optics; `physics: acoustic`, `wavenumber`, elastic solver settings for
mechanics) and restores them on switching back; when there are none, defaults are used
(`wavelength: 1.55`, N1curl degree 2; or q = 0.5 to 12 /um, 12 modes, free surfaces). So an
acoustic example such as `silica_rod_acoustic.yaml` can be solved optically right away. Loading an
input file or example moves the switch to its `physics`; loading results by path or upload moves it
to the solver that wrote them. The forms of the hidden solver never write into the input, and the
optical Run refuses an acoustic input. In mechanical mode regions without elastic data have no
material: they are drawn grey and hatched in the structure, mesh, boundary and field views.

**Boundary conditions (mechanical).** *Find boundary segments* meshes the cross-section and shows
the surface of the solid, one line per geometric segment (blue free, red clamped). Click a segment,
or drag a box or lasso over several, to apply the chosen condition; the result is written as
`solver.boundary.segments` (see `docs/acoustic.md`).

![picking](screenshots/mesh-plots/4b_bc_picked.png)

## Tabs
| Tab | What it does |
|---|---|
| Structure | YAML editor (schema-validated as you type), geometry preview in input order, **twist** (period or rate, handedness, axis; greyed out when any material is anisotropic, and it switches symmetry off), **coordinate system** (Cartesian or cylindrical: rotation axis, reference radius, tensor frame; see `docs/cylindrical.md`), region table with editable material and mesh sizes; open/save input files and examples |
| Materials & orientation | per region: material and orientation as *cut + rotation* (a named cut, then a rotation about a lab axis with a typed or dragged angle), *Euler angles* (sequence and three typed angles) or any orientation spec; shows R, eps_crystal, eps_lab at a chosen wavelength, the crystal axes in the lab frame and principal indices versus wavelength. *Sweep this angle* sends the rotation to the sweep form |
| Material library | browse every material of the shipped libraries (`builtin`, `numbat`), of the files in `materials.library` and of `materials.define`: bulk dispersion and Sellmeier coefficients, index and slowness surfaces, tensor components against direction, tensors in crystal and lab axes; **Use in this region** writes the choice to the input (see below) |
| Mesh | global size and geometric order; runs `capivarax mesh` (the reduced domain when symmetry is on); triangle, vertex and edge counts, edge lengths and shape quality; **finite-element unknowns** of the mixed space for the chosen element (transverse, longitudinal, total) and for the other element choices on the same mesh |
| Run & sweeps | wavelength: single or sweep (uniform in wavelength or frequency), tracked-mode dispersion with optional ring resonator; **parameter sweeps**: up to three nested levels over any numeric input; solver and output settings; progress, log and cancel |
| Modes | any `results.json` in the workspace, including every point of a sweep; discretisation and solver table (DOFs split by field, constrained DOFs, eigenproblem, boundary and symmetry walls, tolerance, shift, solve time, largest residual); mode table and per-mode tiles; field viewer (below); *Save field (FEM triangles, .npz)* downloads the selected mode in native FEM form (`docs/fem_fields.md`), and the acoustic Modes tab has the same for u |
| Dispersion | any per-mode quantity versus wavelength or frequency for every mode (or the tracked branch); D_int(mu) for resonators, with the pump wavelength, ring radius and µ max adjustable after the run (recomputed from the saved sweep, no new solve); CSV export |
| Sweeps | results of a parameter sweep: any quantity against any swept parameter, wavelength or frequency, one curve per value of another dimension, remaining dimensions fixed or shown as separate curves; point table, CSV, and *Open selected point in Modes* for its fields |
| Chi2 (SHG, SPDC) | SHG, SFG, DFG and SPDC (`docs/chi2.md`): dispersion over the band of the process, a mode picked per wave from a gallery, every mode combination, contributions by `d_iJ` in crystal or lab axes, integrand maps, phase matching with live length and poling. *2. Compute overlaps* repeats only the overlaps after changing the process or a wavelength |

## Material library
Search by name, class, author or description, or keep only materials that have given data (dispersive
index, birefringence, stiffness, photoelastic, viscosity, n₂, d). The orientation (a cut plus a rotation
about a lab axis, or any orientation spec) and the wavelength on the left apply to every page; choosing
another material of the same crystal class keeps the orientation. The physics is in
`capivarax/crystal.py` and can be used from scripts (`docs/materials.md`).

| Page | Content |
|---|---|
| Dispersion | n, group index, β₂, D, birefringence and k of each principal axis; the dispersion formula with its coefficients, resonance wavelengths and range; zero-dispersion wavelengths; n₂(λ). For a tabulated index the derivatives are estimates from a smooth fit, whose residual is shown |
| Index surface (optics) | the two sheets of n(k̂), phase velocity or ray velocity, in 3D (cut open) and in the three lab planes, with the optic axes; coloured by wave or by walk-off angle. The anisotropy is drawn ×5 by default because it is small; hover and tick labels give true values |
| Slowness surface (acoustics) | the three sheets of 1/v, phase velocity or group velocity (wave surface) from the Christoffel equation. No piezoelectric stiffening: the library has no piezoelectric constants |
| Components vs direction | polar and unrolled plots of any component of ε, c, p, η or d in axes that turn with the guide in a lab plane (z–x is the wafer plane), or in `r, φ, z` around a ring in a fixed crystal. Dotted: negative values |
| Tensors | all tensors in crystal axes and in the lab frame |
| Data sheet | the entry as a material file, to download and edit |

**Use in this region** sets the material and orientation of a region. If the material is in a library
the input does not list, that library is added in front of the others, so the materials of the other
regions do not change (later libraries win); a name that would resolve to another material (`Air`,
`Vacuum`) is refused with a message.

![slowness surface of x-cut LiNbO3](screenshots/material-library/3_slowness_linbo3.png)
![photoelastic components against the guide direction](screenshots/material-library/4_photoelastic_vs_direction.png)

## Domain symmetry
`geometry.symmetry: {x: pec|pmc, y: pec|pmc}` meshes only the half `x >= x_c` and/or `y >= y_c` of
a rectangular domain and puts a PEC or PMC wall on the mirror plane (see `capivarax/symmetry.py`
for the parity table). For a guide symmetric in x, `x: pec` gives the modes with even E_x (quasi-TE0)
and `x: pmc` those with even E_y (quasi-TM0). The runner refuses tensors that the mirror does not
preserve (eps_xy or eps_xz for an x plane), reports the effective area and gamma for the full guide,
and the UI mirrors the sampled fields back onto the full cross-section with the right parity. The
UI warns when a region does not look mirror-symmetric, but the geometry is the user's responsibility.

## Parameter sweeps
A sweep is a list of nested levels, each varying one number of the input: a crystal rotation about
a lab axis (`@rotate/<region>/<axis>`, applied after the region's orientation), any geometric
dimension or position, a mesh size, the wavelength (`@wavelength`), `n_target`, user-defined
material constants. Values are `from, to, points` or an explicit list. Every point is an ordinary
input in its own directory and runs with the wavelength settings of the form, so each point can be a
wavelength sweep or a tracked dispersion run:

```
runs/<stamp>_<name>_sweep/sweep.json          parameters, values, directory of each point
runs/<stamp>_<name>_sweep/p0000/input.yaml    complete input of the point
runs/<stamp>_<name>_sweep/p0000/out/          results.json and fields
```

The UI starts `capivarax batch <sweep dir>`, which runs the points in order, skips finished ones
(so a stopped sweep resumes) and keeps going when a point fails (`error.txt` in its directory).
With *Save sampled fields* on, fields are written for every point and wavelength, and for the
tracked mode at every wavelength of a dispersion run.

## Field viewer
Maps are drawn directly on the finite-element triangulation (Plotly `Mesh3d` seen from above), not
resampled onto a grid: the runner stores every field also at the lattice points of each cell
(`mesh_*` arrays in the field `.npz`, `capivarax/meshfields.py`), each cell split into `k^2`
sub-triangles for elements of degree `k`, with points not shared between cells so jumps across
interfaces stay sharp. *Flat triangles* gives one colour per sub-triangle. Region outlines are the
mesh edges between regions; void cells (no material) are hatched. The sampled grid is still written
and used for line cuts and arrows, and can be shown with *sampled grid*; results written before this
change only have the grid. `output.fields.mesh: false` skips the triangulation copy.

![Ey on the mesh](screenshots/mesh-plots/2_optical_Ey_flat.png)

The plotted quantity is an expression of the sampled fields: `Ex Ey Ez Hx Hy Hz` (complex, H stored
as Z0 H), `E2`, `H2`, `Sz`, the coordinates `x`, `y`, and the same names with the suffix `_b` for a
second mode chosen in the viewer, combined with `+ - * / **` and `abs real imag conj angle sqrt exp
log log10 sin cos tan arctan2 maximum minimum sign`. Presets cover the usual quantities; examples of
combinations are `abs(Ex)**2 - abs(Ey)**2`, `abs(Ez)**2 / E2`, `real(Ex*conj(Hy_b) - Ey*conj(Hx_b))/2`
(overlap density of two modes) and `abs(Ex + Ex_b)**2` (beat pattern). Expressions are parsed and
checked node by node (`ui/expr.py`); nothing else can be evaluated. For a complex result choose the
part: phase-aligned real part, abs, real, imaginary, phase.

Scale controls: colour map, linear or dB (relative to the peak, with a floor), explicit minimum and
maximum, symmetric about zero, normalised to the peak, interpolation. View controls: window in x and
y, region outlines, transverse-field arrows, mirrored or reduced domain, line cuts along x and y
through the peak or at typed positions (material interfaces marked), and the six components side by
side. Below the map: minimum, maximum, peak position and the integral over the sampled window.

The "phase-aligned" part rotates the quantity by the phase at its peak before taking the real part.
The solver fixes one phase per mode, so E_t and E_z are 90 degrees apart and the plain real part of
one of them is numerically zero.

## Working from scripts and the UI together (folder watching)
The workspace is a **watched folder**. Anything that writes an input or a run there shows up in an
open UI session within a couple of seconds, so a script in VS Code (or Claude Code) and the browser can
be used interchangeably on the same files:

```python
# in a script or notebook, with the UI open on ~/sims
m = Model("Si3N4 strip"); ...
m.save("~/sims/strip.yaml")      # the UI opens it in the editor and draws it
m.run("~/sims/strip.yaml")       # same as `capivarax run`: the results load in Modes / Dispersion
```

* **Folder card** (Structure tab): type a folder or browse to it and press **Use folder**. Runs from the
  UI then go to its `runs/`, and its inputs and results are listed. **Watch for new and changed files**
  turns polling on or off; **Check now** looks once. With **Open new inputs and results automatically**
  a new or re-saved input opens in the editor and a new `results.json` is loaded; otherwise they are
  only listed (inputs in the folder's list, results in Modes).
* **Inputs** are YAML/JSON mappings with a `geometry` block, in the folder and one level of
  subfolders (not under `runs/` or in output folders). **Results** are `results.json` files up to four
  levels deep; points of a parameter sweep refresh the **Sweeps** tab instead of loading one by one.
* **Unsaved edits are never replaced silently.** The editor is tied to the file it was opened from
  (shown above the editor as *saved* or *unsaved edits*). If that file changes on disk while you have
  edits, or a script writes a new input, the UI asks: **Discard my edits** loads the file, **Keep my
  edits** leaves them (**Save** then overwrites the file). With no edits, a changed file just reloads.
* **Save** writes the open file; **Save as** writes a new file in the folder (it never overwrites
  another file). The UI writes plain YAML, so comments in a hand-written file are not kept: keep the
  script as the source and let it re-save. Two inputs in the same folder that both use the default
  `output.directory: out` overwrite each other's results; give each its own directory or subfolder.
* The watcher polls (`os.scandir`, modification time and size, `capivarax/ui/watch.py`): no extra
  dependency, and it works on WSL, network drives and synced folders. A file is read once it has
  stopped changing for one poll, so half-written files are not loaded.

```bash
capivarax ui --folder ~/sims             # same as --workspace
capivarax ui --folder ~/sims --poll 3    # check every 3 s (default 1.5)
capivarax ui --no-watch                  # start with watching off (Check now still works)
capivarax ui --lock-folder ...           # the browser cannot change the folder (served UI)
```
With `panel serve`, the same settings come from `CAPIVARAX_WORKSPACE`, `CAPIVARAX_WATCH=0`,
`CAPIVARAX_POLL` and `CAPIVARAX_LOCK_FOLDER=1`.

![a script re-saved the open file while it had edits](screenshots/folder-watch/watch_conflict.png)

## Local use
On Windows, use WSL (Ubuntu): conda-forge has no Windows builds of SLEPc or complex PETSc, so the
environment cannot be created natively. Start the UI with `capivarax ui --no-browser` inside WSL and
open http://localhost:5006 in the Windows browser (WSL2 forwards localhost).
```bash
conda activate capivarax
capivarax ui                         # browser opens at http://localhost:5006
capivarax ui --workspace ~/sims --port 5010
python -m capivarax.ui               # same thing
```

## Docker
`docker run --rm -p 5006:5006 -v "$PWD/runs:/work" ghcr.io/gwiederhecker/capivarax` serves the UI with
`/work` as the workspace (see `Dockerfile`; Windows: `docs/windows.md`).

## Server
```bash
capivarax ui --address 0.0.0.0 --port 5006 --allow-websocket-origin myhost.example.org:5006 \
             --workspace /srv/capivarax --no-browser
# or with Panel's own server (several processes, auth, prefix, TLS ...):
CAPIVARAX_WORKSPACE=/srv/capivarax panel serve "$(python -c 'import capivarax.ui.app as a; print(a.__file__)')" \
    --address 0.0.0.0 --allow-websocket-origin myhost.example.org:5006
```
Everyone connected shares the workspace. Use `--lock-folder` (or `CAPIVARAX_LOCK_FOLDER=1`) so the
browser cannot point the UI at other server folders. Panel's `--basic-auth` or `--oauth-provider` options add
authentication, and a reverse proxy can add TLS. Long runs are separate processes, so
they can also be handed to a batch system later by replacing `model.Job`.

![mechanical boundaries](screenshots/physics-switch/m2_boundaries.png)
![optical boundaries](screenshots/physics-switch/o4_boundaries.png)
![acoustic example solved optically](screenshots/physics-switch/o3_modes.png)
