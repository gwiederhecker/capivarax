# Dispersion, microresonator D_int and the nonlinear coefficient

## Input
```yaml
wavelength: {start: 1.30, stop: 1.80, step: 0.02}   # um, inclusive; a list also works
dispersion:
  track_mode: 0            # mode index (by decreasing n_eff) at the first wavelength
  num_candidates: 4        # modes solved per wavelength for tracking
  overlap_warning: 0.9     # warn if the tracked overlap drops below this (crossing)
  resonator:               # optional
    radius_um: 100         # or length_um (round trip) or fsr_GHz
    pump_wavelength_um: 1.55
    mu_max: 150
```
Material dispersion comes from each material's model in the library (Sellmeier with any number of
terms: `{model: sellmeier, A: 1, B: [...], C: [...]}` with `C` in um^2, refractiveindex.info
formulas, tabulated data). Kerr data: `nonlinear: {n2: 2.4e-19, reference: ...}` in m^2/W, or a
table `n2: [[wl_um, n2], ...]` (interpolated, held constant outside its range with a warning).

## Method
1. **Tracking.** At every wavelength the fixed-wavelength PEP is solved for `num_candidates` modes;
   the tracked mode is the one with the largest `|u_prev^H M u|` (normalised) with respect to the
   previous point. The mesh is fixed through the sweep, so dof vectors compare directly.
2. **beta_1 exactly.** `n_g` at each point from the Hellmann-Feynman relation on the quadratic
   pencil, including `dM/dk0` from the material models (no finite differences in the eigenvalue).
3. **Higher orders.** `beta_2, beta_3, beta_4` are derivatives of the interpolating polynomial of
   `beta_1(omega)` through the 7 nearest samples (centred inside the band, one-sided at the ends,
   where they are less accurate). `D = -(2 pi c/lambda^2) beta_2`.
4. **Resonator.** Round-trip length `L = 2 pi R` (or given, or `L = v_g/FSR`). With the pump on
   resonance, `beta(omega_mu) L = 2 pi (m0 + mu)`:
   `D1 = 2pi/(L beta1)`, `D2 = -(2pi/L)^2 beta2/beta1^3`, `D3 = (2pi/L)^3 (3 beta2^2 - beta1 beta3)/beta1^5`,
   and `D_int(mu) = omega_mu - omega_0 - D1 mu` both as the Taylor series and *exactly*, by solving
   `beta(omega_mu) = beta(omega_0) + 2 pi mu/L` on a cubic spline of the sampled `beta(omega)`
   (NaN where `omega_mu` leaves the swept band). The ring is treated as a straight guide (no bend
   correction yet; a conformal bend map would enter through the coordinate-transform hook).
5. **Nonlinear coefficient** (full vectorial, Afshar and Monro, Opt. Express 17, 2298 (2009)):
   `gamma = k0 (eps0/mu0) int n^2 n2 (2|e|^4 + |e.e|^2)/3 dA / |int Re(e x h*).z dA|^2`, with
   `n^2 = tr(Re eps_lab)/3` per region and a scalar `n2` per material (isotropic chi(3); tensor
   chi(3) for crystals is not implemented). Reduces to `k0 n2/A_eff` in the weakly guiding limit.
   Reported in 1/(W m) for every mode whenever a material in the model has `n2`.
6. **Kerr coupling rate of the Lugiato-Lefever equation** (resonator block, when `gamma` is available).
   In photon-number units (`|A|^2` = intracavity photons, `dA/dt = ... + i g |A|^2 A`), for the ring as a
   straight guide of round trip `L`: `g = hbar omega gamma v_g^2 / L`. This is exact for the vector gamma
   (the power normalisation cancels the group velocities, so no `n_g` is left), equals
   `hbar omega0^2 c n2 / (n0^2 V_eff)` in the scalar limit, and includes material dispersion through the
   Hellmann-Feynman `n_g`. Reported: `g0_over_2pi_Hz` at the pump, `g_over_2pi_Hz(mu)` at each resonance
   `omega_mu` (exact D_int), and the rank-1 weights `kerr_weight = (g(omega_mu)/g0)^(1/4)`.
   The comb couplings `g_{mu nu eta rho}` (term `a_nu a_eta a_rho*` in the equation of `a_mu`) are
   `hbar sqrt(prod omega_i v_i) K_{mu nu eta rho} / (c L)` with `K = 1/4 int n^2 n2 F dA`; across one mode
   family they follow `g0 w_mu w_nu w_eta w_rho` closely (0.8 % at 1.2/2.2 um for the 1.6 x 0.8 um Si3N4
   ring around a 1.55 um pump, while the standard LLE's single `g0` is off by up to 40 % there). An LLE
   solver uses the weights at the cost of two multiplies per step, conserving photon number: with
   `psi = IFFT(w_mu a_mu)`, the Kerr term of mode `mu` is `i g0 w_mu FFT(|psi|^2 psi)_mu`.
   Exact quartets, to check the rank-1 rule (avoided crossings, polarisation hybridisation, cut-off):
   `sim.kerr_overlaps(modes, quartets, radius_um=...)` (docs/python_api.md,
   `examples/python/kerr_coupling.py`). chi(3) is held frequency independent there (`n^2 n2` frozen at one
   wavelength); the photon-energy factor `omega^2`, not the overlap, carries most of the variation of g.
   The resonator weights instead use `gamma` as reported at each wavelength (each material's `n2` at that
   wavelength times the local `n^2`); the two conventions differ only by the dispersion of `n^2 n2`.

## Output
`results.json["dispersion"]["table"]` (arrays sorted by increasing frequency): `wavelength_um,
omega_rad_per_s, frequency_THz, beta_per_m, neff, group_index, beta1_s_per_m, beta2_ps2_per_km,
beta3_ps3_per_km, beta4_ps4_per_km, D_ps_per_nm_km, gamma_per_W_per_m, te_fraction,
effective_area_um2, loss_dB_per_cm, overlap_with_previous`; `["resonator"]`: `FSR_GHz,
D1_over_2pi_Hz, D2_over_2pi_Hz, D3_over_2pi_Hz, mu, Dint_over_2pi_GHz_exact,
Dint_over_2pi_GHz_taylor, frequency_THz` (resonance frequencies `omega_mu/2pi`) and, with a Kerr
material, `g0_over_2pi_Hz, g_over_2pi_Hz, kerr_weight`. The same data go to `dispersion.csv` and `dint.csv`;
the UI's Dispersion tab shows g0 and puts g and the weights in its D_int download.

The pump and ring do not need to be fixed before the run: any tracked sweep stores `beta(omega)` and
`beta_1..beta_3` in its table, so the UI's Dispersion tab (or `capivarax.ui.model.Results.resonator_at`)
recomputes D1-D3 and D_int for any pump inside the swept band and any radius, in ~10 ms. A pump between
sweep samples uses cubic splines of those columns; a pump outside the band is clamped to its edge.

![D_int with the pump moved to 1.70 um and a 50 um ring](screenshots/dint-pump/dint_pump_1p70_r50.png)

## Validation (tests/test_dispersion.py, validation/silica_nanowire.py)
* **Air-clad pure-silica nanowire**, radius 0.5 um (index contrast 0.44, Malitson Sellmeier),
  1.2-1.8 um in 25 nm steps, against the exact vector HE11 eigenvalue equation: n_eff within
  1.2e-7, n_g within 3.6e-6, beta_2 and beta_3 within 0.04 % in the band interior (N1curl k=3,
  curved cells). Zero-dispersion wavelength near 1.24 um, anomalous below. Table:
  `validation/silica_nanowire_results.md`; plot `validation/silica_nanowire_a0.5.png`.
* **Sellmeier-filled PEC box**, `beta(omega)` analytic: beta_1 within 2e-5, beta_2 within 1e-4,
  beta_3 within 2e-4 (relative).
* **gamma**: TE10 mode of a Kerr-filled PEC box, `gamma = 1.5 k0^3 n2 n^2/(beta^2 a b)` exactly:
  agreement 1e-4.
* **D_k and D_int**: on a cubic `beta(omega)` the closed forms for D1, D2, D3 and the exact
  inversion for D_int are reproduced.
