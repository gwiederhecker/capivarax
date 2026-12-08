# Validation status

Run everything: `pytest` (about 30 s on 4 cores). `pytest -m "not slow"` runs only the non-FEM tests.

| check | test | result |
|---|---|---|
| PEC box, biaxial filling, `E_y(x)` modes and their group index | `test_fem_analytic::test_pec_box_diagonal_anisotropy` | n_eff to 1e-5, n_g to 1e-5 |
| c-axis tilted in x-z (`eps_xz != 0`), PEC/PMC parallel plate, closed form for `beta` | `test_tilted_uniaxial_parallel_plate` (0, 25, 60 deg) | 2e-6 |
| LiNbO3 slab in SiO2, three named cuts, TE and anisotropic TM transcendental equations | `test_linbo3_slab_te_tm` | 2e-6 |
| step-index fibre (V = 2.79), HE11 / TE01 / TM01 from the exact vector equations, PEC jacket included for TE/TM, curved P2 cells | `test_step_index_fibre_vector_modes` | 1e-5 |
| mesh + crystal rotated together by 37 deg (biaxial, ZXZ-tilted, full tensor) | `test_fem_consistency` | 1e-10 relative |
| fixed-beta driver recovers k0 of the fixed-wavelength driver | idem | 1e-9 relative |
| coordinate-transform hook (stretch) reproduces the untransformed guide | idem | 1e-10 relative |
| absorbing filling: complex `beta` and dB/cm | idem | 1e-6 |
| Si wire: Hellmann-Feynman `n_g` vs finite differences with dispersive Si/SiO2 | idem | 2e-4 |
| material indices vs published values (SiO2, Si, Si3N4, LiNbO3, KTP) | `test_materials` | 1e-4 to 2e-3 |
| end-to-end YAML -> results.json + fields, both drivers | `test_runner` | runs |
| twisted step-index fibre: `beta = beta_0 + j alpha` (HE11, TE01, TM01; axis on and off the origin), tiny twist = straight guide, isotropy and symmetry guards | `test_twist` | 1e-3 alpha (coarse mesh); 1e-5 alpha in `validation/twisted_fibre.py` |
| examples validate against `schema/input.schema.json` | `test_schema` | valid |

## Dispersion and nonlinearity
See `docs/dispersion.md`: silica nanowire vs exact HE11 (n_eff 1e-7, n_g 4e-6, beta_2/beta_3 0.04 %),
analytic Sellmeier-filled box, exact gamma for TE10, D_k/D_int closed forms.

## Rectangular guides (convergence, `validation/convergence.py`)
`validation/convergence_results.md` has the tables.

* **Si wire 500 x 220 nm in SiO2, 1550 nm, TE0**: n_eff -> 2.4451 (N1curl k=3: 2.44510, 2.44513 at
  6.5k and 22k dofs). The 90-degree high-contrast corners give the expected slow convergence at low
  order (observed order about 1 to 1.5 for k=2); use k=3 or `edge_mesh_size` refinement. n_g = 4.19.
  This matches the values usually quoted for this guide (n_eff about 2.44-2.45, n_g about 4.2), but
  **it has not been compared with NumBAT or another code yet**.
* **x-cut TFLN ridge** (600 nm film, 300 nm etch, 1.2 um top, 60-degree walls, SiO2/air), TE0:
  n_eff -> 1.90757, observed order 2.1 (k=2). Not yet compared with an external solver.

## Twisted guides
See `docs/twist.md` and `validation/twisted_fibre_results.md`: exact angular-momentum shift of a
centred fibre, off-axis helical core vs the helix-path + Berry-phase asymptotics, twisted PCF showcase.

## Not validated yet
* Against NumBAT mode solutions on the same geometry and materials (needs NumBAT's Fortran build;
  not attempted yet). The bundled NumBAT material files make identical material inputs easy.
* Rotated LiNbO3 guide against an external reference. The rotation path is covered by the exact
  congruence test, the tilted parallel plate and the slab cuts; an independent solver on a rotated
  ridge is still the missing piece.
* Lossy fixed-beta driver (GNHEP path) beyond running; MPI-parallel runs (field sampling is serial).
