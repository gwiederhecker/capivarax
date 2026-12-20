# Brillouin gain with acoustic loss: energy norm, left/right modal expansion, driven problem

Three ways of computing the gain spectrum from the same optical force and the same elastic operator
(`docs/brillouin.md`, "Acoustic loss, leaky modes and the driven problem"):

| name | formula | cost |
|---|---|---|
| Lorentzian, energy norm | `sum_m |a_m|^2 / int rho |u_m|^2` times a Lorentzian of the mode's total Q (what capivarax did before, with one given Q) | modes |
| modal, left/right | `Im sum_m conj(a_m) a~_m / [N_m (Omega_m^2 - Omega^2)]`, `N_m = y_m^T M u_m`, `y_m` = mode at `-q` | modes (+ one solve at `-q` without z-mirror symmetry) |
| driven | `[K(q) - Omega^2 M] u = f_opt` at every frequency, `G = 2 omega Im<f_opt, u> / (P_p P_s)` | one sparse LU per frequency |

The driven problem needs no modes and no normalisation and is the reference. Scripts (Python API):
`case1_silica_rod.py`, `case2_ln_zcut_leaky.py`, `case3_ln_xcut_rotated.py` (shared: `common.py`,
`ln_ridge.py`); numbers in the `case*.json` files, the LiNbO3 inputs also as `case2_zcut.yaml`,
`case3_xcut30.yaml`. Backward intramode SBS at 1.55 um in all cases. P2 elastic elements.

## Case 1: silica rod in air, d = 1 um (no radiation)

| run | left vectors | strongest line | Q | peak G, energy norm | peak G, left/right | peak G, driven | max abs(G - G_driven) / peak: modal, Lorentzian |
|---|---|---|---|---|---|---|---|
| uniform `Q_m` = 1000 | `conj(u)` (Hermitian) | 9.2160 GHz | 1000 | 29.306 | 29.306 | 29.306 | 6e-8, 1.6e-4 |
| viscosity (`eta11` = 1.6, `eta12` = 1.29 mPa s) | `(u_x, u_y, -u_z)` | 9.2160 GHz | 866 | 25.389 | 25.389 | 25.389 | 1.1e-4, 1.4e-3 |

Gains in 1/(W m), 150 modes, spectra compared over 5 to 15 GHz. With a Hermitian problem the three agree,
the Lorentzian only to O(1/Q) in the line shape. With viscosity every mode gets its own linewidth:
Q = 866 (9.22 GHz, longitudinal-like), 1322 (10.96 GHz), 3292 (8.51 GHz), 3408 (5.47 GHz, shear-like), against
1000 for all of them before. The peak gain of each line scales with its Q, so the relative heights
change by up to 3.4 times; the overlaps do not (residue ratio 1.000004).
Figures: `case1_silica_rod_q1000.png`, `case1_silica_rod_viscosity.png`.

## Case 2: z-cut LiNbO3 ridge, 200 nm slab, on silica, X-propagating (leaky)

600 nm film, 400 nm etch, 1 um top width, 70 degree walls; acoustic PML 1 um on the sides and below
(physical half-width 2.5 um, substrate 1.5 um); loss = radiation + viscosity of both materials.
Quasi-TE mode n_eff = 1.9451, q = 15.770 /um, 64 029 elastic dofs. The mirror plane of 3m is normal to
the propagation axis: left vectors are `(u_x, u_y, -u_z)`.

| window | modes | line | Q | radiated share (PML energy fraction) | peak G, energy norm | G^ left/right | peak G, driven | max abs(G - G_driven) / peak: modal, Lorentzian |
|---|---|---|---|---|---|---|---|---|
| 8.2 to 8.8 GHz | 40 | 8.5282 GHz | 132 | 0.15 | 0.752 | 1.498 + 0.090i | 1.507 | 4.7e-4, 0.55 |
| | | 8.3319 GHz | 347 | 0.08 | 0.431 | 0.573 - 0.116i | | |
| 15.8 to 18.2 GHz | 150 | 16.43 GHz (band) | 26 | 0.28 | 0.017 | 0.351 - 0.289i | 0.511 at 16.60 GHz | 0.33, 0.95 |

* **Weakly leaky lines (8.5 GHz).** The left/right sum reproduces the driven spectrum to 5e-4 of the peak
  over the whole window. The energy-normalised peak of the main line is low by a factor 1.99, and the
  Lorentzian sum is off by 55 % of the peak (the neighbouring PML modes add spurious lines).
* **The energy norm depends on where the domain is cut; the complex norm does not.** With a 1.5 um PML and
  a physical domain 0.75 um larger on each side (119 487 dofs): energy-normalised peak 0.752 -> 0.574,
  left/right 1.498 -> 1.504, driven 1.507 -> 1.504 (max change 0.4 % of the peak over the window).
  For the 8.33 GHz line: 0.431 -> 0.369 against 0.573 -> 0.568.
* **Strongly leaky band (16 to 18 GHz).** Q of about 26: no isolated resonance. The residues are complex
  with a large dispersive part (`Im G^ / Re G^` = -0.82 for the strongest mode); the lines interfere.
  The Lorentzian sum is 20 times too low. The left/right sum with 150 modes is 7 % low at the peak and
  loses the upper part of the band, where the computed modes end at 17.6 GHz: the sum over PML continuum
  modes converges slowly. The driven gain changes by 6e-4 of the peak under the PML check.
  Here the driven problem is the practical method.

Figures: `case2_zcut_line_8GHz.png`, `case2_zcut_band_16GHz.png`, `case2_zcut_scan.png` (driven gain 4 to
22 GHz), `case2_zcut_geometry.png`.

## Case 3: the same ridge in x-cut LiNbO3, guide at 30 degrees from crystal Y (no mirror plane)

Orientation `[{lab_axes: {y: X, z: Y}}, {axis_angle: {axis: y, angle_deg: -30}}]`. Neither `x -> -x` nor
`z -> -z` is a symmetry: the Stokes field is the solved backward mode (n_eff = 1.8929, q = 15.346 /um), and
the left vectors are the modes solved at `-q`, paired by eigenvalue (all paired; off-diagonal Gram
element at most 2e-7).

| window | modes | line | Q | peak G, energy norm | G^ left/right | peak G, driven | max abs(G - G_driven) / peak: modal, Lorentzian |
|---|---|---|---|---|---|---|---|
| 9.4 to 10.6 GHz | 60 | 9.7825 GHz | 90 | 0.875 | 2.930 - 1.017i | 3.358 at 9.793 GHz | 0.066, 0.72 |
| | | 9.9865 GHz | 132 | 1.035 | 2.355 + 0.151i | | |
| | | 10.1761 GHz | 95 | 0.523 | 1.307 - 0.666i | | |
| 15.0 to 16.8 GHz | 150 | 15.68 GHz (band) | 27 | 0.008 | 0.173 - 0.115i | 0.279 at 15.71 GHz | 0.095, 0.95 |

* Three overlapping leaky lines near 10 GHz: the left/right sum follows the driven spectrum through the
  three peaks and the dips between them (at the driven peak 3.366 against 3.358); its largest error, 6.6 %
  of the peak, is on the upper edge of the window, beyond the last computed mode (10.19 GHz). The
  Lorentzian sum is 2.3 to 3.3 times too low on the peaks, and misses the asymmetry of the lines
  (`Im G^ / Re G^` = -0.35 and -0.51).
* PML check (1.5 um layer, larger domain): driven gain changes by 5e-4 (lines) and 3e-4 (band) of the
  peak; left/right `G^` of the three lines unchanged to 1e-3 (2.930 - 1.016i, 2.356 + 0.151i,
  1.308 - 0.667i), energy-normalised peaks 0.875 -> 0.570, 1.035 -> 0.781, 0.523 -> 0.369.
* Band near 15.7 GHz: as in case 2 (Lorentzian 20 times too low, left/right 7 to 9 % low with 150 modes).

Figures: `case3_xcut30_lines_10GHz.png`, `case3_xcut30_band_16GHz.png`, `case3_xcut30_scan.png`,
`case3_xcut30_geometry.png`.

## What to take from it

1. Without radiation the energy-normalised formula is right; the loss model sets the peak gains
   (per-mode Q from the viscosity tensor instead of one number).
2. For leaky modes the energy norm is not a property of the mode (it moves with the truncation of the
   domain); the complex norm `y^T M u` is, and with it the modal sum reproduces the driven problem
   wherever the modes of the window carry the response.
3. For a band of strongly leaky modes use the driven problem. It is also the check of everything else.

Not checked here: mesh convergence of the final meshes beyond the comparison of the two meshes of the PML
check (coarser prototype runs at h = 0.09 / 0.06 um gave the 8.53 GHz line at 1.496 against 1.498);
P3 elements; forward scattering; optical PML (the optical modes are guided and the share of the optical
force inside the acoustic PML is below the 1e-4 warning level). Material data: optics from the built-in
library (Zelmon LiNbO3, SiO2), elastic, photoelastic and viscosity tensors from the NumBAT files
`LiNbO3aniso_2021_Steel` and `SiO2_2013_Laude`; the absolute gains are only as good as those tensors.

Run times on 4 cores: case 1 about 1.5 min; case 2 about 30 min; case 3 about 40 min.
