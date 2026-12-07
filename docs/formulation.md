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
