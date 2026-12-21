# Second-order processes: SHG, SFG, DFG, SPDC (`physics: chi2`)

Overlap integrals between guided modes at the three frequencies of a chi2 process, split into the
contributions of the contracted components `d_iJ`, with the broadband dispersion that locates the modes
and the phase-matching period.  Code: `capivarax.chi2`; Python: `capivarax.api.chi2`; browser: tab
**Chi2 (SHG, SPDC)**.  Example: `examples/tfln_shg.yaml`, `examples/python/chi2_shg_spdc.py`.

## Formulas
Waves with `omega_3 = omega_1 + omega_2`, fields `~ exp(i(beta z - omega t))`, `E(t) = Re[E e^{-i omega t}]`,
`P_i = 2 eps0 d_ijk E_j E_k` with `d = chi2/2`.  With modes of unit power and amplitudes `A` in sqrt(W):

```
dA3/dz = i w3 Gamma  A1 A2  exp(-i Db z)        Db = beta3 - beta1 - beta2
dA1/dz = i w1 Gamma* A3 A2* exp(+i Db z)        (and 1 <-> 2)
Gamma  = sqrt(Z0)/(2c) * int E3_i* d_ijk E1_j E2_k dA      (0.5 Re int (E x Z0 H*)_z dA = 1)
```

One `Gamma` describes every process (Manley-Rowe holds).  The reported `kappa` in 1/(sqrt(W) cm) is

| process | `kappa` | phase-matched, undepleted, lossless |
|---|---|---|
| SHG, one mode | `w_SH abs(Gamma) / 2` | `P_SH = kappa^2 P^2 L^2` |
| SHG, two modes (type II, intermodal) | `w_SH abs(Gamma)` | `P_SH = kappa^2 P_a P_b L^2` |
| SFG | `w_3 abs(Gamma)` | `P_3 = kappa^2 P_1 P_2 L^2` |
| DFG | `w_idler abs(Gamma)` | `P_i = kappa^2 P_p P_s L^2` |
| SPDC | `sqrt(w_s w_i) abs(Gamma)` | gain `kappa sqrt(P_p)`; pairs/(s Hz) `= kappa^2 P_p L^2 sinc^2(Db L/2)` |

`eta_percent_per_W_cm2 = 100 kappa^2` (uniform crystal).  Poling of order `m` and duty `D` multiplies `kappa`
by `(2/(pi m)) sin(pi m D)`: `eta_qpm_percent_per_W_cm2`, at the period `2 pi m / abs(Db)`.
The effective area is `8 d_max^2 / (n1 n2 n3 abs(I)^2)`, with `I` the integral above and `d_max` the largest
element of the tensor; it reduces to the geometric area for plane waves.

### Contributions
`kappa` = sum of `crystal_components` = sum of `lab_components` (complex; the global phase makes the total real
and positive).  `d_iJ`: `i` is the axis of the highest-frequency field, `J = 1..6 = XX, YY, ZZ, YZ, XZ, XY` the
pair `E1 E2`; `J = 4..6` holds both orders of the pair.  *Crystal* axes: fields projected on X, Y, Z, one bar
per tabulated constant.  *Lab* axes: the tensor rotated to x, y, z.  `cancellation` is
`abs(sum)/sum(abs)` over the crystal contributions.  Both sets are also given per region.

## Input
```yaml
physics: chi2
wavelength: 1.55              # shg: fundamental; sfg: first input; dfg, spdc: the pump
solver: {num_modes: 6}        # modes solved at every wavelength
chi2:
  process: shg                # shg | sfg | dfg | spdc
  signal_wavelength_um: null  # sfg: second input; dfg, spdc: signal (spdc default: degenerate)
  modes: {fundamental: 0, second_harmonic: 2}   # optional
  couplings: all              # all | selected | none
  dispersion: {start_um: null, stop_um: null, points: 21}   # or false (default)
  length_mm: 10
  qpm: {order: 1, duty: 0.5, period_um: null}   # null: matched at the nominal wavelengths
```
A mode is an index in decreasing `n_eff` at its own wavelength.  A wave left out of `modes` takes the mode of the
strongest coupling: in x-cut LiNbO3 the TM modes have the higher index, so the quasi-TE second harmonic is not
mode 0.  Names per process: `fundamental, fundamental_b, second_harmonic`; `pump, signal, sum`; `signal, idler, pump`.

**d tensor** of a material (`docs/materials.md`): `nonlinear.d_pm_per_V`, a 3x6 matrix or named components completed
by `point_group` (3m, mm2, 4mm, 6mm, 43m, 32) with Kleinman symmetry.  LiNbO3 and KTP have one in the
library.  Regions without it are linear.

## Dispersion and phase matching
The band covers every wave of the process with 10 % margin, uniform in frequency, with the process wavelengths on
the grid.  All modes are solved at each wavelength and linked into branches by field overlap, so curves pass
through crossings.  At an avoided crossing they follow the mode shape as far as the sampling resolves it; use
more `points` there.  `beta(omega)` between samples is a cubic Hermite interpolation with the exact group index.  From it:
the QPM period and the response of the grating against wavelength (SPDC: spectral pair rate at fixed pump).

## Output
* `results.json`: `chi2` with `waves` (modes and their files), `couplings`, `selected_coupling`, `branches`,
  `phase_matching`.
* `chi2_couplings.csv` (one row per combination), `chi2_dispersion.csv`.
* `fem_wl*_m*.npz`: mode fields; `fem_chi2_overlap.npz`: integrands of the selected coupling on the FEM triangles
  (`total`, `f_d11`... crystal, `fl_d11`... lab).  Each map integrates to its contribution.

## In the browser
1. *Process and wavelengths*: choose the process; **1. Solve dispersion** solves the band and the overlaps.
2. *Dispersion*: dashed lines mark the waves; click a point to see that mode.
3. *Modes of every wave*: pick one mode per wave (SHG: photon a and photon b).  Every combination is already
   computed, so all plots update at once.  Rows of the *Couplings* table do the same.
4. *Contributions*: bars per `d_iJ` in crystal or lab axes, and the integrand map of the total or one component.
5. *Phase matching*: length, period, order and duty act live.

After changing process or wavelength, **2. Compute overlaps** solves only the new wavelengths and keeps the
dispersion of the same structure.

![dispersion](screenshots/chi2/1_dispersion.png)
![modes](screenshots/chi2/2_modes.png)
![contributions](screenshots/chi2/4_components_integrand.png)

## Validation
`tests/test_chi2.py`: closed-form overlap in a PEC box, plane-wave limit, rotation invariance, direct quadrature,
closed-form tuning curves.  Published LiNbO3 waveguides: `validation/chi2_shg_tfln.py` and its results file.

## Limits
* No twist, cylindrical coordinates, mirror symmetry or `solver.transform`.
* `d` is constant: no dispersion or Miller scaling.  Give the value for your wavelengths.
* Lossless modes; no pump depletion in the conversion numbers.
* Tuning curves keep the overlap of the nominal wavelengths; only the phase mismatch varies.
* Degenerate pairs may mix from one wavelength to the next, which mixes their branches.
