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
| exact multilayer cylinder solver (`capivarax.analytic`) vs step-index fibre equations | `test_pml::test_multilayer_reproduces_step_index_fibre` | 1e-12 |
| guided fibre with a rectangular PML: n_eff unchanged, Im n_eff ~ 0 | `test_pml::test_pml_leaves_guided_mode_real` | 2e-5, < 1e-9 |
| anti-resonant capillary HE11 (leaky) through YAML/runner, coarse mesh, rectangular and circular PML | `test_pml::test_capillary_leakage_vs_exact`, `test_circular_pml_capillary_vs_exact` | Re 1e-6, loss 1 % |
| PML Jacobian = gradient of its complex map (both shapes) | `test_pml::test_pml_jacobian_is_gradient_of_map` | 1e-20 |

| acoustic: free silica rod vs exact Pochhammer-Chree (L, T, F, n = 2, 3), group velocity vs d Omega/dq of the exact root, rotated isotropic / cubic-about-z invariance, clamped side, runner + UI helpers | `test_elastic` | 1e-4 (coarse mesh), v_g 1e-5 |
| acoustic anisotropy: hexagonal CdS rod vs exact layered solution; Si rods along [111]/[110] vs Young's modulus (long-wave limit) | `test_elastic_aniso_pml` | 3e-6, 1e-6 |
| Brillouin: static deformation (q = 0) finite difference of beta vs the overlap formula (isotropic ellipse; rotated biaxial crystal with roto-optic term); silica rod backward SBS (q, AR03 gain, AR01 near-cancellation); maps integrate to the reported components; mirrored vs solved backward Stokes | `test_brillouin` | 0.6 %, 3 %, 1e-6 |
| chi2: overlap in a PEC box vs closed form, plane-wave limit, crystal vs lab components, maps vs quadrature, one coupling for SHG/SFG/DFG/SPDC, tuning curve and pair rate vs closed form | `test_chi2` | see test |
| acoustic PML: leaky anti-resonant capillary (silica ring in Si3N4) vs exact, left-vector group velocity (mirror and non-mirror crystal) vs finite difference, runner + UI round trip | `test_elastic_aniso_pml` | Re 1e-5, Im 2 %, v_g 1e-4 |

## Acoustic modes (`validation/silica_rod_acoustic.py`)
1 um silica rod in vacuum, q = 0.25-12 /um, every mode below 10 GHz (2139 FEM eigenpairs, azimuthal
orders 0-7): all matched to an exact Pochhammer-Chree root of the order the solver assigns, none
missing. P2, h = 0.05 um: max relative frequency error 1.5e-4 (n <= 4), median 5e-6 to 4e-5; P3 reaches
1e-7 at h = 0.05 um and 4e-9 at h = 0.025 um. See `validation/silica_rod_acoustic_results.md`.

## Anisotropic elastic modes and acoustic PML (`validation/anisotropic_rod_acoustic.py`, `validation/capillary_acoustic_pml.py`)
CdS rod (hexagonal, c-axis on the axis) vs exact transversely isotropic cylinder: 144 modes, q = 1-12
/um, P3 max error 3.6e-7. Si rods along [100], [110], [111]: long-wave extensional velocity vs
sqrt(E/rho) to 1.4e-7. Leaky anti-resonant capillary (silica ring t = 0.3 um around a 5 um Si3N4 core,
in Si3N4) with a circular PML: P2 Re f 4e-7, Im f 2e-4; P3 1e-9 / 4e-6; quality factor vs wall
thickness (anti-resonance) matched at 6 thicknesses. See `validation/acoustic_anisotropy_pml_results.md`.

## Dispersion and nonlinearity
See `docs/dispersion.md`: silica nanowire vs exact HE11 (n_eff 1e-7, n_g 4e-6, beta_2/beta_3 0.04 %),
analytic Sellmeier-filled box, exact gamma for TE10, D_k/D_int closed forms.

## Leaky modes with a rectangular PML (`validation/capillary_pml.py`)
Single silica ring (n = 1.45, air core radius 10 um, wall 0.5 um) in air at 1.55 um, i.e. the
simplest anti-resonant fibre, against the exact vector multilayer solution (`capivarax.analytic`).
Tables in `validation/capillary_pml_results.md`, plot `validation/capillary_pml.png`.

* HE11, TE01, TM01, HE21 (full domain, 3 um PML, N1curl k=2, ~160k dofs): Re n_eff within 3e-8,
  leakage loss within 0.012 % (exact HE11 loss 548 dB/m).
* PML thickness: with the default grazing-incidence strength the loss error drops from 2 % (0.5 um)
  to 0.014 % (3 um) and 0.002 % (5 um). The textbook normal-incidence strength (`n_transverse: 1`)
  gives 4-63 % errors at every thickness: the radiation leaves at grazing angle.
* Circular PML (`shape: circular`, disk of the same outer radius, quarter disk): same picture,
  0.15 % at 2 um, 0.025 % at 3 um, 0.001 % at 5 um, with about 12 % fewer dofs than the square at the
  same outer radius. Full domain: HE11, TE01, TM01, HE21 within 7e-8 in Re n_eff and 0.02 % in loss.
  On this guide it is not more accurate than the rectangular frame (slightly worse below 2 um): the
  error is set by the grazing radiation, which both handle once `n_transverse: auto` sets sigma0.
* Profile order 1-3 and target reflection 1e-4 to 1e-12 change the loss by < 0.05 %.
* Mesh: k=2 converges from 0.04 % (10k dofs) to 0.003 %; k=3 reaches Re 4e-10 and loss 1e-5 relative
  at 45k dofs; k=1 is several % off at practical sizes.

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

## Cylindrical coordinates (`validation/cylindrical_resonators.py`)
Infinite cylinders against exact Bessel/Hankel solutions (`capivarax.axisym_analytic`), details in
`docs/cylindrical.md` and `validation/cylindrical_resonators_results.md`. P3: optical azimuthal
order m to ≤ 4e-9 (closed, TM/TE, axis included, z-cut and azimuthal-axis LiNbO₃), complex m with a
radial PML to 2e-9 (Re) / 1.4e-7 (Im); elastic plane-strain / anti-plane rod frequencies 1.9e-8 /
7.5e-7, hexagonal CdS 7.4e-8, leaky anti-plane modes with PML 3e-8.

## Not validated yet
* Against NumBAT mode solutions on the same geometry and materials (needs NumBAT's Fortran build;
  not attempted yet). The bundled NumBAT material files make identical material inputs easy.
* Rotated LiNbO3 guide against an external reference. The rotation path is covered by the exact
  congruence test, the tilted parallel plate and the slab cuts; an independent solver on a rotated
  ridge is still the missing piece.
* Lossy fixed-beta driver (GNHEP path) beyond running; MPI-parallel runs (field sampling is serial).

## Second-harmonic generation (`validation/chi2_shg_tfln.py`)
Three published x-cut thin-film LiNbO3 waveguides (Optica 7, 40 (2020); Optica 5, 1438 (2018); Opt. Express 28,
19669 (2020)): efficiency, poling period and group-velocity mismatch. The papers leave sidewall angle or etch depth open, so
those are scanned. See `validation/chi2_shg_tfln_results.md`.

## Brillouin gain (`validation/silica_rod_brillouin.py`)
Silica rod in air, backward HE11 -> HE11 at 1.55 um, d = 0.4-1.5 um, vs APL Photonics 4, 071101 (2019) Fig. 9:
AR01 self-cancellation at d = 1.084 um (paper 1.1), AR01 photoelastic zero at 0.528 um (paper 0.51), moving-boundary
maximum 1.27 mN/(W m) at 0.70 um (paper about 1.2 at 0.7), same gain map. See `validation/silica_rod_brillouin_results.md`.
