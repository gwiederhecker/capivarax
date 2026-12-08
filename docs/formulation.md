# Formulation

## Unknowns and spaces
`u = (e_t, e_z)`, `e_t` in a Nedelec space (`N1curl` degree k, or `N2curl` degree k) and `e_z` in
Lagrange degree k (`N1curl`) or k+1 (`N2curl`), so that `grad_t` of the Lagrange space lies in the
Nedelec space (discrete de Rham compatibility). `E = (e_t, e_z) exp(i beta z)` with **no**
rescaling of `e_z` by `beta`.

## Weak form
With `curl E = P(u) + i beta Q(u)`,

```
P(u) = (d_y e_z, -d_x e_z, d_x e_y - d_y e_x),   Q(u) = (-e_y, e_x, 0),
T(beta, k0) = K0 + beta K1 + beta^2 K2 - k0^2 M,
K0 = (nu P u, P v),  K1 = i (nu Q u, P v) - i (nu P u, Q v),  K2 = (nu Q u, Q v),  M = (eps E u, E v),
```

`nu = mu^-1`, `(a, b) = int a . conj(b)`. The full 3x3 `eps` (and `mu`) enter unchanged, including
the transverse-longitudinal blocks that rotated crystals produce. Because `e_z` is not rescaled,
these blocks appear only in `M`, and the problem is exactly quadratic in `beta` for any tensor. The
Lee-Cendes rescaling `e_z -> e_z/(i beta)` linearises the isotropic case in `beta^2` but generates
`1/beta` terms once `eps_tz != 0`, so it is not used.

For real `beta` and Hermitian `eps, mu` all four blocks are Hermitian.

## Drivers
* **fixed wavelength** (default): SLEPc `PEP` (TOAR) on `[K0 - k0^2 M, K1, K2]`, shift-and-invert
  (MUMPS) about `beta_t = k0 n_target`, `n_target = 1.001 max(n)` by default. Materials evaluated at
  that wavelength, so material dispersion and absorption are exact. Returns complex `beta`.
  `K2` is singular (no `e_z` block), giving infinite eigenvalues that shift-and-invert maps to 0.
* **fixed beta**: SLEPc `EPS` on `(K0 + beta K1 + beta^2 K2) u = k0^2 M u`, GHEP when Hermitian
  (checked numerically), GNHEP otherwise, shift-and-invert about `(beta/n_target)^2`. Gradient
  fields `(grad phi, i beta phi)` are in the kernel (`k0^2 = 0`) and are far from the shift.
  Materials frozen at `material_wavelength`.

## Boundary conditions
PEC (`n x E = 0`, `e_z = 0`) strongly; PMC naturally. On a rectangular domain each side can be set
separately. Constrained rows carry `1` in `K0` and `0` in `K1, K2, M` (PEP: no spurious finite
eigenvalue); for the fixed-beta EPS they carry `1e6 k0_t^2` and `1` (eigenvalue far from the shift).

## Post-processing
* `Z0 H = nu (P + i beta Q) u / (i k0)`; unit power `0.5 Re int (E x Z0 H*)_z = 1`.
* Group index by Hellmann-Feynman on `T`, including material dispersion:
  `n_g = u^H (2 k0 M + k0^2 dM/dk0) u / u^H (K1 + 2 beta K2) u`, `dM/dk0` by central difference of
  the material models. Exact for lossless media (checked against finite differences of `n_eff(lambda)`).
* TE fraction, longitudinal fraction, per-region power fraction, effective area
  `(int |E|^2)^2 / int |E|^4`, loss in dB/cm from `Im beta`.

## Perfectly matched layers (`geometry.pml`)

### Rectangular PML (default `shape: rectangular`)
A Cartesian perfectly matched layer occupies the outer frame (thickness `d`) of a rectangular
domain, and the mesh is cut along its inner edges. It is the transform `CartesianPML`:
`J = diag(s_x, s_y, 1)`, `s_x = 1 + i sigma0 ((xi - x_1)/d)^m` beyond the inner edge `x_1`
(likewise on the other sides; corners stretch both ways). With fields `~ exp(i(beta z - omega t))`
this damps outgoing waves. The strength follows from the target round-trip reflection `R`
(PEC wall behind the layer): `sigma0 = (m + 1) ln(1/R) / (2 k0 n_t d)`, recomputed at every
wavelength.

`n_t` is the transverse index of the wave the layer must absorb. Leaky modes radiate at grazing
incidence, with `k_t = k0 sqrt(n_b^2 - n_eff^2)`; for an anti-resonant fibre `k_t / k0 ~ 0.06`, so
the usual choice `n_t = n_b` makes the layer ~17 times too weak and the leakage loss came out 60 %
too high. Default `n_transverse: auto` uses `sqrt(n_b^2 - n_target^2)` (floor `0.05 n_b`) when the
shift `n_target` is below the domain index `n_b`, and `n_b` otherwise (guided modes, evanescent in
the layer). So for leaky modes set `solver.n_target` just below the cladding index.

```yaml
geometry:
  pml: {thickness: 3.0, order: 2, reflection: 1.0e-8}   # optional: sides, n_transverse, n_background,
                                                        #           strength (fixes sigma0), quadrature_degree
```

* The eigenproblem is complex symmetric, not Hermitian; PEP returns complex `beta`, and
  `Im n_eff`, `loss_dB_per_cm` include leakage.
* Forms with a PML use a fixed quadrature degree (`2k + 2`, +2 on curved meshes): UFL's estimate for
  the rational `J^-1` coefficients is otherwise huge (173 s instead of 0.5 s to assemble 40k dofs).
* Post-processing integrals (power normalisation, power fractions, `A_eff`, `gamma`, TE fraction)
  run over the physical (inner) box only. `pml_energy_fraction` (share of `int |E|^2` inside the layer)
  flags layer modes: physical modes have a small value.
* Group index with a PML uses the left eigenvector `conj(S u)` (`S` flips `e_z`), valid because
  `T(beta)^T = T(-beta) = S T(beta) S` without transverse-longitudinal tensor coupling; with such
  coupling it falls back to `u` (approximate for leaky modes).
* Modes are chosen as the `num_modes` nearest the shift, then ordered by `Re n_eff` (SLEPc can
  converge more than requested, and with a PML the extra ones are layer modes).
* Symmetry planes never carry a PML; `geometry.symmetry` drops those sides.
* Rectangular PML around circular structures is fine: see `validation/capillary_pml.py`.
* Not done: combination with a twist (both PMLs provide `map()`, the complex-stretched transverse
  coordinates, for a composite with the helicoidal map), PML under `solver.transform`.

### Circular PML (`shape: circular`)
`CylindricalPML`: radial stretch `r~ = r + i sigma0 int_{r0}^{r} ((r' - r0)/d)^m dr'` about `center`,
`x~ = c + (x - c) r~/r`, so `J = s_r r^ r^T + (r~/r) phi^ phi^T + z^ z^T` with
`s_r = 1 + i sigma0 ((r - r0)/d)^m`. Same `sigma0` rule (target reflection, `n_transverse: auto`).
Radiation from a round structure reaches the layer at normal (transverse) incidence everywhere, and
a circular domain has no corners to mesh.

```yaml
geometry:
  domain: {shape: circle, center: [0, 0], radius: 16, material: air}
  pml: {shape: circular, thickness: 3.0}        # annulus 13 < r < 16; optional center, inner_radius
  symmetry: {x: pec, y: pmc}                     # circular domains are clipped to a half/quarter disk
```

In a rectangular domain the default inner radius is `min(w, h)/2 - d`; beyond `r0 + d` (the corners)
the profile keeps growing. `geometry.symmetry` on a circular domain keeps the disk and intersects it
with the half plane or quadrant (internal `geometry.clip`).

## Extension points (twist, PML)
`OpticalModeSolver` takes a `CoordinateTransform` whose `jacobian(x)` returns the UFL 3x3 matrix
`J = dx/dxi`; the solver uses `eps~ = det(J) J^-1 eps J^-T`, `mu~ = det(J) J^-1 mu J^-T` in the same
blocks. A helicoidal map (constant `J` columns plus `(alpha xi2, -alpha xi1, 1)` in the third
column) adds `xi`-dependent transverse-longitudinal coupling that the forms already handle; a PML is a
complex diagonal stretch. Only `Identity` and `DiagonalStretch` exist now; the stretch is validated
by solving a physical guide on a mesh compressed by `s` with `J = diag(s, 1, 1)` (agreement 1e-10).

What changes for twist and is not done yet: the power-flux expression (use the transformed metric),
mode normalisation for non-Hermitian (PML) problems (use the bilinear, unconjugated product), and the
helical Bloch bookkeeping for phase matching.
