# Acoustic (elastic) modes

`physics: acoustic` solves the elastic modes of a straight guide: given the axial wavenumber `q`,
it returns the eigenfrequencies `Omega/2pi` and the displacement fields of the cross-section.
Geometry, materials, crystal orientations and the mesh are the same as for the optical solver.

## Formulation
Displacement `U = u(x, y) exp(i(q z - Omega t))`, `u = (u_x, u_y, u_z)` in vector Lagrange elements
(degree `k`, default 2) on the solid part of the mesh. With `d_z -> i q` the engineering (Voigt)
strain is `S = S_t(u) + i q S_z(u)`,

```
S_t = (d_x u_x, d_y u_y, 0, d_y u_z, d_x u_z, d_y u_x + d_x u_y),   S_z = (0, 0, u_z, u_y, u_x, 0)
[K0 + q K1 + q^2 K2] u = Omega^2 M u
K0 = (C S_t u, S_t v),  K1 = i (C S_z u, S_t v) - i (C S_t u, S_z v),  K2 = (C S_z u, S_z v),  M = (rho u, v)
```

with `(a, b) = int a . conj(b)` and `C` the full 6x6 lab-frame stiffness `M_R C_crystal M_R^T`
(Bond matrix of the region's orientation). Nothing in the formulation assumes isotropy, so
anisotropic and rotated crystals are handled; validated against an exact hexagonal (CdS) rod and the
Young's moduli of silicon rods along [100], [110], [111] (`validation/anisotropic_rod_acoustic.py`). All blocks are Hermitian for real symmetric `C`: at fixed `q` this is
a generalised Hermitian eigenproblem in `Omega^2` (SLEPc EPS, Krylov-Schur, shift-and-invert, MUMPS).
The same blocks are quadratic in `q` at fixed `Omega`, ready for a fixed-frequency driver like the optical PEP.

* **Solid and void.** A region is solid when its material has `acoustic: {density, stiffness_voigt}`.
  The other regions (vacuum, air) are removed (DOLFINx sub-mesh of the solid cells), so the solid
  surface is traction-free. The built-in library has no elastic constants yet; NumBAT's files do
  (`materials: {library: [builtin, numbat]}`), or define them inline.
* **Boundaries.** `solver.boundary: free` (default) or `fixed`/`clamped`, per side of a rectangular
  domain where the solid touches it (`{default: free, bottom: fixed}`), and on any *segment* of the
  solid surface (a geometric curve: a domain edge, an interface with a void region), picked by a point
  on it: `{default: free, segments: [{at: [0, -0.8], condition: clamped}]}`. Later entries win; the
  point must lie within 2 % of the domain diagonal of the surface, so the input survives remeshing.
  In the UI (Mechanical > *Boundaries*) segments are clicked or box/lasso-selected.
  Code: `capivarax/boundary.py`; example `examples/silica_rib_acoustic.yaml`.
* **No material.** NumBAT's `Air` carries elastic data, so it is meshed as a (shear-free) solid; use
  `Vacuum` (or any material without `acoustic:` data) for regions that should be void.
* **Shift.** Default: just below zero, so the lowest modes are returned (at `q = 0` the four
  rigid-body modes have `Omega = 0`). `solver.frequency_target_GHz` targets a window instead.
* **Units.** Lengths and `q` in um and 1/um, `C` in Pa, `rho` in kg/m^3. Internally `C` and `rho`
  are scaled by their largest values.
* **PML / leaky modes.** `geometry.pml` (rectangular or circular, as for optics) stretches the
  transverse coordinates of the elastic equations: `grad -> grad J^-1`, `dA -> det J dA` in all
  blocks (the test function's derivatives carry `conj(J^-1)`, so the sesquilinear forms discretise
  the stretched operator). The stretch does not depend on the frequency, so at fixed real `q` the
  problem stays linear in `Omega^2`, now non-Hermitian (SLEPc GNHEP): leaky modes get a **complex
  frequency at real q** (`Im Omega < 0`). Reported per mode: `frequency_imag_GHz`, `quality_factor
  = Re/(-2 Im)`, `attenuation_per_m = -Im Omega / v_g` (amplitude), `loss_dB_per_cm`,
  `pml_energy_fraction`; integrals (normalisation, fractions, azimuthal order) cover the physical
  region only. `v_g` is Hellmann-Feynman with the left eigenvector (`K(q)^T = K(-q)`: the mirrored
  mode `(u_x, u_y, -u_z)` when every stiffness is z-mirror symmetric, otherwise one extra solve at
  `-q`). Why complex `Omega` rather than complex `q`: it keeps the fixed-wavenumber driver and a
  linear eigenproblem; complex `q` at real `Omega` needs the fixed-frequency (quadratic in `q`)
  driver, and the two agree through `Im q = -Im Omega / v_g` for `Q >> 1`.
  The layer must lie in a solid (the cladding the modes leak into). Its strength `sigma0 = (m+1)
  ln(1/R) / (2 k_t d)` uses the transverse wavenumber `k_t = sqrt((Omega_t/v)^2 - q^2)` of the
  slowest bulk wave of the layer's solids that radiates at `solver.frequency_target_GHz` (required
  with a PML), along x and y (Christoffel velocities): leaky modes radiate at grazing incidence, and
  tuning for normal incidence (`k_t = Omega/v`) gives a 17 % loss error on the capillary benchmark.
  Override with `geometry.pml.k_transverse` (1/um) or `strength`.
  Benchmark: anti-resonant silica capillary in Si3N4 (`validation/capillary_acoustic_pml.py`,
  `examples/capillary_acoustic_pml.yaml`), exact reference `capivarax.elastic_layers`.
* **Exact layered reference** (`capivarax.elastic_layers`): concentric layers of transversely
  isotropic solids (isotropic, or hexagonal with the c-axis on the axis), free or radiating outer
  boundary, any azimuthal order; complex secant root polishing (`find_mode`).
* **Pitfall:** some NumBAT files labelled isotropic are not (`Si3N4_2021_Steel`: `c44 = 108`,
  `(c11 - c12)/2 = 119` GPa; `SiO2_2016_Smith` slightly; `Si_2016_Smith` is the cubic silicon tensor). The solver uses the full
  tensor, so results differ from isotropic analytic formulas; the UI's Materials tab flags them.
* Not yet: twist (helicoidal elastic metric), symmetry planes, viscous loss (`viscosity_voigt` is
  read but unused), photoelastic overlaps / Brillouin gain, fixed-frequency (complex q) driver.

## Output
Per `q` and mode (`results.json`, `acoustic_dispersion.csv`, `fields_q*_m*.npz` with `ux, uy, uz`):
`frequency_GHz`, `phase_velocity_m_per_s`, `group_velocity_m_per_s` (Hellmann-Feynman,
`dOmega/dq = u^H (K1 + 2 q K2) u / (2 Omega u^H M u)`), displacement fractions,
`azimuthal_order` and `torsional_fraction` about `solver.center` (default origin), and a family label
for circularly symmetric guides: `L` (n = 0, longitudinal/radial), `T` (n = 0, torsional), `F`
(n = 1, flexural), `n2`, `n3`, ... The azimuthal order is
`sqrt(int rho |d_theta u_cyl|^2 / int rho |u|^2)`, exactly `n` for a mode of order `n`, either
polarisation of a degenerate pair.

```yaml
physics: acoustic
materials: {library: [builtin, numbat]}
geometry:
  domain: {shape: rectangle, width: 1.2, height: 1.2, material: Vacuum}
  regions: [{name: rod, shape: circle, center: [0, 0], radius: 0.5, material: SiO2_2013_Laude}]
  mesh: {size: 0.05, order: 2}
wavenumber: {start: 1, stop: 12, step: 1}     # 1/um; backward SBS: q = 2 beta = 4 pi n_eff / lambda
solver: {num_modes: 12, element: {degree: 2}, boundary: free}
output: {fields: {grid: [81, 81]}}
```

In the browser UI, the **Acoustic modes** tab runs the current structure with these settings
(including a `q = 2 beta` helper from an optical `n_eff`), plots `f(q)` coloured by family, and
shows the displacement of the selected mode.

## Validation
`validation/silica_rod_acoustic.py`: free silica rod (d = 1 um) against the exact Pochhammer-Chree
dispersion of every azimuthal order (`capivarax.elastic_analytic`). Results in
`validation/silica_rod_acoustic_results.md`. Unit tests: `tests/test_elastic.py`.
