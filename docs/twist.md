# Twisted (helically twisted) guides

## Input
```yaml
geometry:
  twist: {period_mm: 1.0}        # or rate (rad/um), rate_per_mm (rad/mm), period (um)
  # twist: {rate: -0.002, center: [0, 0]}   # sign = handedness; center = twist axis (default origin)
```
`alpha > 0` turns the cross-section counter-clockwise (+phi) as z grows, i.e. the structure is
`P(phi - alpha z)` as in Russell et al. (2017). Restrictions, enforced by the solver and the UI:
isotropic materials only (any anisotropic permittivity or permeability is refused; the UI greys out
the twist control), and no `geometry.symmetry` (a twisted guide is chiral, so it has no mirror plane).

## Formulation
Helicoidal coordinates (Nicolet, Zolla and Guenneau, EPJ AP 28, 153 (2004)):

```
x - x_c = xi1 cos(alpha xi3) - xi2 sin(alpha xi3)
y - y_c = xi1 sin(alpha xi3) + xi2 cos(alpha xi3),     z = xi3
```

For an isotropic medium the rotation cancels in `J^-1 eps J^-T`, so the transformed tensors are
independent of `xi3` and equal to their value at `xi3 = 0`, where

```
J = [[1, 0, -alpha xi2], [0, 1, alpha xi1], [0, 0, 1]],   det J = 1,
eps~ = eps J^-1 J^-T,   mu~ = mu J^-1 J^-T.
```

These full 3x3 tensors (with `xi`-dependent transverse-longitudinal blocks and `eps~_zz = eps (1 +
alpha^2 r^2)`) go into the unchanged forms of `docs/formulation.md` (`transforms.Helicoidal`), so
both drivers, group index (Hellmann-Feynman) and tracking work as before. The unknowns are the
covariant components `E~ = J^T E`; the power through the cross-section is
`0.5 Re int (E~ x H~*)_z dA` (`det J = 1` and the third row of `J^-1` is `(0, 0, 1)`), so the
normalisation is unchanged. Intensities, effective area, the Kerr coefficient and the sampled fields
use the lab-frame components at z = 0, `E = J^-T E~` (transverse parts equal, `E_z = E~_z +
alpha (y E_x - x E_y)`).

## What is reported
* `beta`, `neff`: twisted frame (helical Bloch wavenumber).
* `angular_momentum_jz`: `<E| -i d_phi + S_z |E> / <E|E>` about the twist axis, lab-frame fields.
* `circular_polarisation` (S3): `int 2 Im(E_x* E_y) / int (|E_x|^2 + |E_y|^2)`, +1 for `E ~ x + i y`.
* `beta_lab_estimate_per_um`, `neff_lab_estimate`: `beta - j alpha` with `j = round(<J_z>)`; exact for
  a rotationally symmetric guide, the dominant helical-Bloch harmonic otherwise; NaN when `<J_z>` is
  more than 0.25 from an integer.
* `results["transform"]`: twist rate, period and axis.

`solver.select: {region, min_power_fraction, candidates}` keeps only modes with enough power in a
region; useful for PCFs, whose cladding and jacket modes crowd the spectrum (and, with twist, are
shifted by `j alpha` across the core modes).

## With a PML
`geometry.twist` and `geometry.pml` (rectangular or circular) combine as
`Composite(Helicoidal, PML)`: the stretch is the inner map, i.e. the absorber is defined in the
twisted frame (Fujisawa et al., JLT 35, 2894 (2017)), and the twist Jacobian is evaluated at the
complex-stretched coordinates (`PML.map`). Check (`test_twist_with_circular_pml_leaky_mode`): a
leaky fibre (core in a low-index gap inside a higher-index jacket, circular PML) keeps its exact
`Re beta = beta_0 + j alpha` shift under twist, and `Im beta` changes by < 1e-5 relative.

## Validation (`validation/twisted_fibre.py`, results in `validation/twisted_fibre_results.md`)
1. **Centred step-index fibre, exact**: `beta(alpha) = beta_0 + j alpha` for HE11, TE01, TM01, HE21
   (also with the axis off the origin) to 4e-5 alpha for HE11 and 1e-4 alpha for HE21, the floor set by
   the mesh splitting of the untwisted degenerate pairs (tests: `tests/test_twist.py`).
2. **Off-axis core on a helix** (ray/Berry-phase asymptotics): mean of the circular pair =
   `sec(psi) beta_ell` with `beta_ell` for the elliptical section normal to the helix, splitting =
   `2 alpha cos(psi)` (parallel transport, Tomita and Chiao 1986). Mean beta agrees to 3e-6, 3e-5,
   1e-4 and the splitting to 4e-4, 1e-3, 3e-3 at `alpha rho = 0.1, 0.2, 0.3`; the residuals grow as
   the neglected helix curvature does.
3. **Twisted solid-core PCF** (showcase): circularly polarised core states split by ~2 alpha in the
   twisted frame and degenerate to ~1e-5 in the lab frame; at that level the lab splitting is set by
   weak coupling to (PEC-bound) cladding/jacket modes swept past by the twist, so the intrinsic
   circular birefringence needs the PML.

## Not done yet
* Anisotropic media. A crystal whose axes co-rotate with the twist is also helically invariant
  (the rotation still cancels), so it would need only a frame option; a crystal fixed in the lab is
  not, and needs a different (Floquet) treatment.
* OAM-resonance loss of the twisted PCF with a PML (now possible, see below; not yet run).
* Group index of lossy twisted modes uses the right eigenvector only (the left-eigenvector shortcut of
  the PML solver assumes no transverse-longitudinal coupling, which the twist metric introduces), so
  `n_g` of strongly leaky twisted modes is approximate.
* Lab-frame Bloch harmonic decomposition of a helical mode beyond its dominant `j`.
