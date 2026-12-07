# Browser interface

`capivarax ui` serves a Panel application (Bokeh server) with Plotly figures. It runs on the same
conda environment as the solver (`panel`, `plotly` and `pandas` are in `environment.yml`; with pip,
`pip install -e .[ui]`).

## Design
* **One code path.** The UI edits the declarative input (the YAML the CLI reads) and calls
  `capivarax mesh input.yaml` and `capivarax run input.yaml` in a subprocess. Results come back
  through `results.json` and the sampled-field `.npz` files. Material and orientation previews call
  `capivarax.materials` and `capivarax.rotations` directly. No physics lives in `capivarax.ui`;
  dispersion quantities (beta2, D, gamma, D_int) are displayed exactly as the solver wrote them.
* **Subprocess per job.** The server never imports DOLFINx/PETSc, stays responsive during a solve,
  can cancel a run, and isolates gmsh/MPI state between users.
* **Reproducible runs.** Each run gets `runs/<timestamp>_<name>/` in the workspace with its
  `input.yaml` and `out/`. Repeat it from a shell with `capivarax run input.yaml`.
* `ui/model.py` (inputs, sweeps, jobs, results parsing) and `ui/plots.py` (Plotly figures) do not
  import Panel, so they can be reused from Jupyter or another front end.

## Tabs
| Tab | What it does |
|---|---|
| Structure | YAML editor (schema-validated as you type), geometry preview in input order, region table with editable material and mesh sizes; open/save input files and examples |
| Materials & orientation | per region: material, base orientation (the material's named cuts), an extra rotation about a lab axis, or any orientation spec; shows R, eps_crystal, eps_lab at a chosen wavelength, the crystal axes in the lab frame (y = wafer normal up, z = propagation) and principal indices versus wavelength |
| Mesh | global size and geometric order; runs `capivarax mesh`; triangles by region; per-region cell count, area, edge lengths and shape quality |
| Run & sweep | single wavelength or sweep (uniform in wavelength or frequency); tracked-mode dispersion run with optional ring resonator for D_int; modes, element family/degree, shift, boundary, field sampling; log and cancel |
| Modes | load any `results.json` in the workspace (or a path/upload); mode table; field maps of abs, phase-aligned real part, real, imaginary part or phase of each E and Z0 H component, \|E\|, \|E\|^2, \|E_t\|, S_z, with region outlines and transverse-field arrows; lab-frame eps per region |
| Dispersion | any per-mode quantity versus wavelength or frequency for every mode (or the tracked branch); D_int(mu) for resonators; CSV export |

The "phase-aligned" part rotates each component by the phase at its own peak before taking the real
part. The solver fixes one phase per mode, so E_t and E_z are 90 degrees apart and the plain real
part of one of them is numerically zero.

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
Everyone connected shares the workspace. Panel's `--basic-auth` or `--oauth-provider` options add
authentication, and a reverse proxy can add TLS. Long runs are separate processes, so
they can also be handed to a batch system later by replacing `model.Job`.
