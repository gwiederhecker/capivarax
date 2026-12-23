# capivarax

Vector finite-element mode solver for optical waveguides with fully anisotropic, rotated crystals,
built on FEniCSx (DOLFINx 0.11, complex PETSc/SLEPc) and gmsh. It is the first piece of a Brillouin
package for straight and, later, helically twisted waveguides; the elastic (SAFE) and gain modules
will share the same material library and declarative input.

**C**oupled **A**coustic–**P**hotonic **I**nteractions in **V**ectorial, **A**nisotropic and
**R**otating **A**rchitectures, with the FEniCSx `x`; named after the capivaras of Campinas.
GPL-3.0-or-later.

## What it does
* Mixed Nedelec (`N1curl`/`N2curl`) x Lagrange formulation, `E = (e_t, e_z) exp(i beta z)` with no
  `e_z` rescaling, so any 3x3 complex `eps` and `mu` (including `eps_xz`, `eps_yz`) is exact.
* Two drivers on the same assembled blocks: fixed wavelength -> quadratic eigenproblem in `beta`
  (SLEPc PEP, dispersive and lossy materials exact); fixed `beta` -> Hermitian problem in `k0^2`.
* Material library in YAML: dispersive isotropic, uniaxial, biaxial or full-tensor permittivity,
  named crystal orientations, and slots for density, stiffness, photoelastic and viscosity tensors.
  Every built-in value cites its primary source. NumBAT's material library (46 files) is bundled
  with attribution (`library: [builtin, numbat]`), and materials can be exported to NumBAT's format
  for upstream contributions; refractiveindex.info (CC0) files can be read directly.
* Explicit crystal orientation per region: named cuts, lab/crystal axis maps, axis-angle, Euler
  angles (scipy convention), matrices, NumBAT axis-angle codes, and lab-frame sequences of these.
* Declarative YAML/JSON input with a JSON Schema (`src/capivarax/schema/input.schema.json`),
  structured `results.json` and sampled fields (`.npz`), so a browser UI can drive it.
* Wavelength sweeps with mode tracking: n_g, beta_2..beta_4, D, microresonator D1-D3 and exact
  D_int(mu), and the full-vectorial Kerr coefficient gamma from per-material n2 (`docs/dispersion.md`).
* Helically twisted guides in helicoidal coordinates (isotropic media): twisted-frame beta, total
  angular momentum, circular polarisation, lab-frame n_eff; hole-lattice geometry for PCFs (`docs/twist.md`).
* PEC/PMC boundaries per side, curved (P2) geometry, per-region and interface mesh refinement.
* Rectangular or circular PML (`geometry.pml`) for leaky modes: complex `n_eff` and leakage loss, validated against the exact
  anti-resonant capillary (`validation/capillary_pml.py`).
* Acoustic (elastic) modes, `physics: acoustic`: given the axial wavenumber, eigenfrequencies,
  phase and group velocities and displacement fields of the solid regions (traction-free surfaces),
  full anisotropic stiffness; validated against the exact Pochhammer-Chree modes of a silica rod
  (`docs/acoustic.md`, `validation/silica_rod_acoustic.py`), an exact hexagonal CdS rod and silicon
  rods along [100]/[110]/[111]; acoustic PML for leaky modes (complex frequency at real q), validated
  against the exact anti-resonant silica capillary in Si3N4 (`validation/capillary_acoustic_pml.py`).
* Brillouin gain, `physics: brillouin`: pump and Stokes optical modes (forward or backward), acoustic modes
  at the phase-matched q on the same mesh, anisotropic photoelastic + roto-optic + moving-boundary overlaps
  with every tensor component reported, gain per mode and gain spectrum; silica rod vs APL Photonics 4,
  071101 (2019) Fig. 9 (`docs/brillouin.md`, `validation/silica_rod_brillouin.py`).
* Second-order processes, `physics: chi2`: SHG, SFG, DFG and SPDC overlap integrals between modes, split by
  `d_iJ` component (crystal or lab axes) with integrand maps, broadband dispersion linked into branches and
  phase-matching curves (`docs/chi2.md`, `validation/chi2_shg_tfln.py`).
* Python geometry API (`capivarax.builder`): build cross-sections from shapes in a script and emit the
  input YAML, with checks, a quick plot and the exact mesh (`docs/python_api.md`, `examples/python/`);
  `CLAUDE.md` is the guide for writing geometry scripts with Claude.
* Live simulations from Python (`capivarax.api`): solve, sweep and post-process in a script or notebook,
  with the mesh, dof maps, FEM matrices (scipy.sparse), eigenpairs, fields and Brillouin overlaps
  in memory, plot helpers for each, and per-region / zone mesh control (`docs/python_api.md`).
* Coordinate-transformation hook (`J = dx/dxi`) through which the helicoidal metric will enter.

## Install
Linux or macOS. On Windows, use Docker Desktop or WSL (see `docs/windows.md`); conda-forge has no Windows
build of SLEPc or complex PETSc.
```bash
conda env create -f environment.yml      # or mamba / micromamba
conda activate capivarax
pip install -e . --no-deps
pytest                                   # ~30 s
```

Docker (any OS, includes the browser UI):
```bash
docker run --rm -p 5006:5006 -v "$PWD/runs:/work" ghcr.io/gwiederhecker/capivarax   # then open http://localhost:5006
```

## Use
```bash
capivarax run examples/tfln_ridge_xcut.yaml
capivarax check examples/si_wire.yaml --plot geom.png   # validate + draw, no solve
capivarax materials                       # list
capivarax materials LiNbO3 --wavelength 1.55 --orientation x-cut-y-prop
capivarax orient '{"euler": {"seq": "ZXZ", "angles_deg": [0, 30, 0]}}'
```

```yaml
name: x-cut TFLN ridge, 30 deg off Y
geometry:
  domain: {shape: rectangle, center: [0, 0.5], width: 8, height: 5, material: Air}
  regions:
    - {name: box, shape: rectangle, center: [0, -1], width: 8, height: 2, material: SiO2}
    - name: ridge
      shape: trapezoid
      center: [0, 0.45]
      bottom_width: 1.546
      top_width: 1.2
      height: 0.3
      material: LiNbO3
      mesh_size: 0.04
      orientation:                 # applied in order about fixed lab axes
        sequence:
          - x-cut-y-prop           # named: crystal X along y (wafer normal), Y along z
          - {axis_angle: {axis: y, angle_deg: -30}}
wavelength: 1.55                   # um; a list gives a sweep
solver: {num_modes: 4, element: {family: N1curl, degree: 2}}
output: {directory: out, fields: {grid: [201, 126]}}
```

### Browser interface
```bash
capivarax ui                              # opens http://localhost:5006, runs stored under ./runs
capivarax ui --folder ~/sims              # another folder (also selectable in the UI)
```
The folder is watched: inputs a script saves there (`capivarax.builder`) open in the UI, and runs
started from a script load their results, so scripts and the browser work on the same files
(`docs/ui.md`, "folder watching"). Eight tabs follow the usual workflow: **Structure** (YAML editor with live geometry preview, region
table, twist), **Materials &
orientation** (per-region crystal cut, typed rotation or Euler angles, with R, eps_crystal, eps_lab
and a 3D view of the crystal axes), **Mesh** (gmsh mesh, quality statistics, finite-element unknown
counts), **Boundaries** (outer wall, PEC/PMC symmetry planes to solve half or a quarter of the
domain, PML), **Run & sweeps** (wavelength sweeps, tracked-mode dispersion, and nested sweeps of any
numeric input such as a crystal angle or a width), **Modes** (solver and DOF information, mode
table, field viewer for any expression of the field components of one or two modes with full
control of colour scale, window and line cuts), **Dispersion** (n_eff, n_g, beta2, D, gamma ...
versus wavelength or frequency; D_int for resonators; CSV) and **Sweeps** (any quantity against any
swept parameter). The UI only edits the input file and calls `capivarax mesh`, `run` or `batch` in
a subprocess, so a run started from the browser is the same as one from the shell; its `input.yaml`
is kept next to its results.
See `docs/ui.md` for symmetry, sweeps, the field viewer and server deployment.

Python:
```python
from capivarax.runner import run
res = run("examples/si_wire.yaml")
res["solves"][0]["modes"][0]["neff"], res["solves"][0]["modes"][0]["group_index"]

from capivarax import api                 # or keep everything live in memory
sim = api.optical("examples/si_wire.yaml")
md = sim.solve()[0]; md.neff, md.properties["group_index"]; md.plot("|E|")
A = sim.matrices()                        # K0, K1, K2, M as scipy.sparse
```

## Documentation
* `docs/conventions.md`: solver frame, orientation matrix, every rotation form, composition rule.
* `docs/materials.md`: material file format, dispersion models, NumBAT data and export, provenance.
* `docs/formulation.md`: weak form, drivers, boundary handling, group index, extension to twist/PML.
* `docs/dispersion.md`: GVD, D_int and gamma: method, input, output, validation.
* `docs/fem_fields.md`: saved mode fields in native FEM form (`fem_*.npz`: nodes, triangles, nodal values) and how to read, evaluate and integrate them.
* `docs/brillouin.md`: Brillouin gain: pump/Stokes choice, phase matching, coupling formulas (anisotropic), normalisation, outputs, validation.
* `docs/chi2.md`: SHG, SFG, DFG and SPDC: formulas, d tensors, input, contributions by component, phase matching, limits.
* `docs/cylindrical.md`: axisymmetric resonators (rings, disks, rods) in cylindrical coordinates: azimuthal order m (optics), eigenfrequency at given m (acoustics), tensors, PML, infinite-cylinder benchmarks.
* `docs/twist.md`: helically twisted guides (helicoidal coordinates), angular momentum, PCF example.
* `docs/validation.md`: what is validated, to what accuracy, and what is not.

## Layout
```
src/capivarax/
  rotations.py        orientation specs -> R; rank-2 and Voigt (Bond) rotations
  materials/          dispersion models, Material, library loader, importers, data/builtin.yaml
  geometry.py         declarative shapes -> gmsh -> DOLFINx mesh with region tags
  forms.py            UFL blocks K0, K1, K2, M
  analytic.py         exact multilayer cylinder modes (capillary / fibre benchmarks)
  transforms.py       coordinate transforms (identity, stretch, Cartesian and cylindrical PML; helicoidal next)
  solver.py           OpticalModeSolver: PEP and EPS drivers, normalisation, mode properties
  runner.py, cli.py   YAML/JSON driver, results.json, field sampling
  ui/                 browser UI (Panel + Plotly): model.py and plots.py have no GUI dependency
  schema/             JSON Schema of the input
tests/                pytest: rotations, materials, analytic FEM checks, invariances, runner
validation/           convergence study; silica nanowire vs exact HE11 dispersion
examples/             Si wire, x-cut TFLN ridge (plain and rotated), step-index fibre, Si3N4 ring dispersion
```

## Licence
GPL-3.0-or-later (see `LICENSE`). `src/capivarax/materials/data/numbat/` holds NumBAT's material
files, copied unmodified with their attribution and NumBAT's licence (GPL-3.0-or-later per its source
headers); see the `NOTICE.md` there. Built-in optical data come from the public-domain (CC0)
refractiveindex.info database and cite their primary sources. Dependencies (DOLFINx LGPL-3,
PETSc/SLEPc BSD-2, gmsh GPL-2-or-later, NumPy/SciPy BSD) are all compatible with GPL-3.
