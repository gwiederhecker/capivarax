# Material library

Materials are YAML (or JSON) files with `format: capivarax-materials/1`; see
`src/capivarax/materials/data/builtin.yaml` for complete examples.

```yaml
format: capivarax-materials/1
materials:
  MyCrystal:
    description: free text
    crystal_class: trigonal_3m          # isotropic | cubic | hexagonal | trigonal_3m | anything
    references: ["Author, Journal (year), doi"]
    optical:
      type: uniaxial                    # isotropic (n) | uniaxial (ordinary, extraordinary)
      ordinary:      {model: formula, formula: 2, coefficients: [...], wavelength_range: [0.4, 5]}
      extraordinary: {model: sellmeier, A: 1, B: [2.98, 0.60], C: [0.0205, 0.0666]}   # C in um^2
      # biaxial: X, Y, Z ;  tensor: eps_real / eps_imag 3x3 (constant; gyrotropic, lossy, measured)
    magnetic: {mu_r: 1.0}               # scalar or 3x3
    acoustic:                           # carried for the elastic/Brillouin solvers (SI, crystal frame)
      density: 4650
      stiffness_voigt: {c11: 2.0e11, c12: 5.5e10, c13: 7.0e10, c14: 8.0e9, c33: 2.4e11, c44: 6.0e10}
      photoelastic_voigt: {p11: -0.02, p12: 0.06, p13: 0.17, p14: -0.05, p31: 0.14, p33: 0.12, p41: -0.11, p44: 0.12}
      viscosity_voigt: {eta11: 1.0e-3}
    nonlinear:                          # Kerr coefficient for gamma (m^2/W); number or [[wl_um, n2], ...]
      n2: 2.4e-19
      reference: "Author, Journal (year)"
      d_pm_per_V: {d22: 2.2, d31: -4.6, d33: -25.0}   # chi2/2, crystal axes; or a 3x6 matrix (docs/chi2.md)
      point_group: 3m                   # completes named d components: 3m, mm2, 4mm, 6mm, 43m, 32
      d_reference: "Author, Journal (year)"
    orientations:                       # named orientations usable in inputs
      x-cut-y-prop: {lab_axes: {y: X, z: Y}}
```

## Dispersion models (`lambda` in um)
* `constant`: `{n, k}` (a bare number also works);
* `formula`: refractiveindex.info formulas 1-6, coefficients in that database's order, so they can
  be pasted from it; `k` adds constant absorption;
* `sellmeier`: `n^2 = A + sum B_i lambda^2/(lambda^2 - C_i)` with any number (up to 8) of terms, `C_i`
  in um^2 (optional `power_terms: [[p, q]]` adding `p lambda^q`, then at most two poles);
* `tabulated`: rows `[lambda, n]` or `[lambda, n, k]`, linear interpolation;
* `refractiveindex.info`: `{file: path/to/rii.yml}` reads one file of that CC0 database (formulas
  1-6, tabulated n, k, nk).

A warning is raised outside a model's `wavelength_range`.

## Symmetry completion of Voigt tensors
Named components are mirrored for stiffness and viscosity. From the independent constants,
`isotropic` and `cubic` fill all three tensors; `hexagonal`/`trigonal_3m` fill stiffness-like tensors
(`c22=c11, c23=c13, c55=c44, c66=(c11-c12)/2`, and for 3m `c24=-c14, c56=c14`); `trigonal_3m`
photoelastic tensors use the (non-symmetric) Nye form. Anything else: give the full 6x6 list.

## Looking at a material
The **Material library** tab of `capivarax ui` (`docs/ui.md`) shows everything below. From Python:

```python
import numpy as np
from capivarax import crystal
from capivarax.materials import load_library, describe_model

ln = load_library(["numbat"])["LiNbO3_1973_Auld"]
n = crystal.plane_directions(np.arange(0, 360), normal="y")      # wafer plane, from z to x
w = crystal.acoustic_waves(ln.stiffness_lab({"lab_axes": {"y": "X", "z": "Y"}}), ln.density, n)
w["v"], w["group"], w["power_angle_deg"]                         # 3 waves, fastest first; slowness = 1/v
o = crystal.optical_waves(ln.eps_lab(1.55), n)                   # o["index"], o["ray"], o["walkoff_deg"]
p = crystal.in_plane_components(ln, "photoelastic", np.arange(0, 360))  # (360, 6, 6), axes turn with the guide

si3n4 = load_library(["builtin"])["Si3N4"].optical.models["n"]
crystal.material_dispersion(si3n4, [1.31, 1.55])                 # n, group_index, beta2, D
describe_model(si3n4)["rows"]                                    # Sellmeier coefficients with their meaning
```

## Built-in materials
`Vacuum, Air (Ciddor), SiO2 (Malitson), Si (Li 1980, tabulated 1.2-14 um), Si3N4 (Luke 2015),
LiNbO3 (congruent, Zelmon 1997), Al2O3 (sapphire, Malitson), KTP (Kato 2002)`.
Optical coefficients were taken from the refractiveindex.info database (CC0), which transcribes the
primary sources cited in the file; the values were checked against published indices in
`tests/test_materials.py`. Acoustic data (Si stiffness, Si and SiO2 photoelastic constants) are cited per entry; density and stiffness are used by the elastic solver (`docs/acoustic.md`), photoelastic constants not yet.

## NumBAT material library
NumBAT's `backend/material_data/*.json` (46 files, commit `c8c9871`, 1 Dec 2026) is bundled
unmodified in `src/capivarax/materials/data/numbat/` with NumBAT's licence and a `NOTICE.md`
giving copyright and provenance. Use it with

```yaml
materials:
  library: [builtin, numbat]      # or a path to your own NumBAT checkout's material_data
```

NumBAT files store a single, non-dispersive optical index (`Re_n`, `Im_n`; one file has an
`eps_ij` tensor), valid near the wavelength the file was written for. Density, `c_IJ`, `p_IJ`,
`eta_IJ`, the crystal class and NumBAT's named orientations (`orientation_x-cut: "0,0,1,90"`) are
imported; NumBAT's cuts assume its own frame, so check them against `docs/conventions.md`.

To contribute a material upstream:
`capivarax materials LiNbO3 --wavelength 1.55 --export-numbat LiNbO3_2026_X.json`, fill in
author/date/doi, and open a pull request against NumBAT. The export writes the index (and full
`eps_ij` tensor for anisotropic media) at that wavelength, all non-zero Voigt components, and named
orientations as axis-angle codes. `tests/test_materials.py` checks that the export reloads to the
same tensors.

## Provenance policy
Each built-in entry carries `references` (primary publication) and `data_source` (where the numbers
were transcribed from); the tests check both are present. Values not checked against a primary
source are left out rather than guessed (for example, the SiO2 stiffness; NumBAT's files carry it).
