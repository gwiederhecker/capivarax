# Brillouin gain (`physics: brillouin`)

Stimulated Brillouin scattering between a **pump** and a **Stokes** optical mode through every acoustic
mode phase-matched to them, for straight waveguides of anisotropic materials (`capivarax.brillouin`).

## Workflow

1. The optical modes are solved at the pump wavelength (`solver`, ordered by decreasing n_eff). The
   pump (`brillouin.pump_mode`) and the Stokes (`brillouin.stokes_mode`) are picked by index; they may
   be the same mode.
2. **Backward** scattering uses the backward-propagating Stokes field (`Re beta_s < 0`): by default
   (`stokes_field: auto`) the z-mirror image of the forward mode, `(E_t, E_z) -> (E_t, -E_z)`, when every
   medium is z-mirror symmetric (this keeps the polarisation inside a degenerate pair such as HE11), else the
   backward eigenproblem (`stokes_field: solve`).  **Forward** scattering uses the forward Stokes mode.
3. The acoustic wavenumber is `q = beta_p - beta_s` (signed): `beta_p + |beta_s|` backward,
   `beta_p - beta_s` forward. Both optical modes are taken at the pump wavelength (Omega << omega).
4. The elastic modes at that q (`acoustic_solver`, as `solver` of `physics: acoustic`) are solved on the
   solid cells of **the same mesh**. Regions without density/stiffness (air, vacuum) are void: free surface.
5. For every acoustic mode the overlaps, their components, the gain and the gain spectrum are computed.

The displacement is copied cell by cell onto the optical mesh as a discontinuous field of the same degree
(an exact copy), so all integrals are quadratures on the shared triangles; nothing is resampled.

In the browser UI (**Brillouin** tab) this is two steps. **1. Solve optical modes** runs the optical part
of the Brillouin input alone (same materials, geometry, mesh, wavelength and solver settings, so the same
mode order) and shows each mode's profile with its n_eff, TE fraction and effective area; the **Pump** and
**Stokes** buttons under a profile pick that index, and q is estimated from the two n_eff. The gallery says
when it is out of date (wavelength or optical settings changed). **2. Run Brillouin gain** then does the
whole calculation.

## Physics

Conventions as everywhere in capivarax: fields `~ exp(i(k z - omega t))`, Stokes `omega_s = omega_p - Omega`.
Coupling (Wolff et al., PRA 92, 013836 (2015), in anisotropic form):

    Q = eps0 [ int E_s* . dEps[u*] . E_p dA  +  oint (u*.n) F_s* . (tau(eps1) - tau(eps2)) . F_p dl ]

* `dEps_pe = -eps_r (p : S) eps_r`: photoelastic change of the full lab-frame permittivity (exact first order
  for `Delta(eps^-1) = p : S`); `p` is the full photoelastic tensor rotated as a 4th-rank tensor
  (`p_ijkl = p_IJ`, engineering shear strains in Voigt form).
* `dEps_ro = W eps_r - eps_r W`: roto-optic term (local rotation `W` of an anisotropic crystal, Nelson-Lax);
  zero for optically isotropic media.
* `S`, `W`: symmetric / antisymmetric parts of the gradient of `u*(x, y) e^{-iqz}` (so `d/dz -> -iq`).
* Moving boundary: Kottke, Farjadpour and Johnson, PRE 77, 036611 (2008), with the continuous components
  `F = (D_n/eps0, E_t, E_z)`; `tau_nn = -1/eps_nn`, `tau_na = eps_na/eps_nn`, `tau_an = eps_an/eps_nn`,
  `tau_ab = eps_ab - eps_an eps_nb/eps_nn`. For isotropic media: `(eps1 - eps2) E_par* E_par - (1/eps1 - 1/eps2) D_n* D_n`.
  Interfaces: every facet between cells of different permittivity with a solid on at least one side.

Gain (Wiederhecker, Dainese, Mayer Alegre, APL Photonics 4, 071101 (2019), Eq. 9 and App. A):

    G(Omega) = Q_m 2 omega / (m_eff Omega_m^2) |int f dA|^2 L(Omega) = 4 omega Q_m |Q|^2 / (P_p P_s E_m) L(Omega)
    int f dA = Q / (max|u| sqrt(P_p P_s)),   m_eff = int rho |u|^2 dA / max|u|^2,
    P = 2 Re int E x H* . z dA,   E_m = 2 Omega^2 int rho |u|^2 dA,   L = (gamma/2)^2 / ((gamma/2)^2 + (Omega - Omega_m)^2)

`gamma = Omega_m / Q_m` (`brillouin.mechanical_q`). Both forms are computed (`gain_over_Qm_per_W_per_m`,
`gain_check_wolff_over_Qm`) and agree to rounding. In the bulk plane-wave limit this gives `g_B / A` with
`g_B = omega^2 n^7 p12^2 / (c^3 rho V Gamma)`.

Notes on the paper's formulas: Eq. 14 writes the integrand as `E_p* . dEps* . E_s`, i.e. with the pump
conjugated. In the `exp(+i(kz - omega t))` convention used here that would flip the sign of the
`E_t E_z` cross terms (the `S_rz` shear contributions), which at d = 1.1 um are most of the AR01
photoelastic overlap; the conjugated-Stokes form above (Wolff) reproduces the paper's Fig. 9(c), so the
paper's numbers (COMSOL, `exp(-i beta z)`) are consistent with it. `max|u|` is taken over the displacement
nodes; it can jump from one place in the cross-section to another as the geometry changes, which puts kinks
in the normalised overlaps (not in the gain, where `m_eff` compensates).

## Acoustic loss, leaky modes and the driven problem

The gain above is the *energy-normalised* form: `|overlap|^2 / int rho |u|^2` times a Lorentzian. It is
exact when the elastic problem at fixed q is Hermitian and every mode has the same loss tangent. With
material viscosity or a PML the operator is no longer Hermitian and three things change
(Treyssede and Laguerre, J. Acoust. Soc. Am. 133, 3827 (2013), here at fixed wavenumber instead of fixed
frequency).

**Loss model** (`brillouin` keys; a PML adds the radiation loss by itself):

| key | stiffness | effect |
|---|---|---|
| `mechanical_q: Q_m` (default 1000; `null`: none) | `C -> (1 - i/Q_m) C` in every solid | modes unchanged, eigenvalues `(1 - i/Q_m) Omega_m^2`: linewidth `Omega_m/Q_m` for every mode |
| `viscosity: true` | `C -> C - i Omega eta` (`acoustic.viscosity_voigt`, rotated like `C`) | complex modes, one linewidth per mode (`Q ~ c/(Omega eta)`: longitudinal and shear differ, `Q ~ 1/Omega`) |
| `geometry.pml` | complex-stretched coordinates, **acoustic problem only** | leaky modes: complex `Omega_m` at real q |

The modal eigenproblem evaluates `Omega eta` at `viscosity_frequency_GHz` (default
`acoustic_solver.frequency_target_GHz`); the modal spectrum corrects every eigenvalue to first order in
`Omega - Omega_v`, and the driven problem uses the drive frequency itself.

**Left/right modal expansion.** The fixed-q operator `A(q) = K(q) - i Omega_v V(q)` (`V`: the stiffness blocks
with `eta`) satisfies `A(q)^T = A(-q)` for any symmetric, possibly complex stiffness. The left eigenvector
`y_m` of a mode is therefore the mode of the same eigenvalue at `-q`, not `conj(u_m)`:

* Hermitian problem: `y = conj(u)`;
* every stiffness (and viscosity) z-mirror symmetric: `y = (u_x, u_y, -u_z)`, no extra solve;
* otherwise the modes at `-q` are solved once more and paired by eigenvalue.

The displacement driven by the optical force `b` (`b_i = Q[phi_i]`: the coupling integral with a basis
function in the place of `u*`, so that `a_m = conj(u_m) . b` is the usual overlap) is

    u(Omega) = sum_m u_m (y_m . b) / [N_m (Omega_m^2 - Omega^2)],     N_m = y_m^T M u_m = int rho s y_m . u_m dA

with **no conjugate** in `N_m` and the PML included (`s` = stretch Jacobian). `N_m` is complex and
independent of where the domain is cut, unlike `int rho |u_m|^2`, which grows with the size of the domain
for a leaky mode (the radiated tail is counted). The gain is the acoustic power absorbed per unit pump and
Stokes power:

    G(Omega) = 2 omega Im<b, u> / (P_p P_s) = (2 omega / (P_p P_s)) Im sum_m R_m / (Omega_m^2 - Omega^2),
    R_m = conj(a_m) a~_m / N_m,   a~_m = y_m . b

Near a resonance `G_m(Omega) = Im[G^_m (gamma_m/2) / (Omega_m' - Omega - i gamma_m/2)]`: `Re G^_m` is the peak
gain of the mode and `Im G^_m` a dispersive (Fano) part; the lines of a lossy problem interfere. For a
Hermitian problem `R_m = |a_m|^2 / int rho |u_m|^2`, `G^` is real and equals the energy-normalised peak.
Degenerate modes are handled with the inverse of the Gram matrix `y_n^T M u_m`.

**Driven problem** (`brillouin.driven: true` or `{points: N}`): for every frequency one sparse solve of

    [(1 - i/Q_m) K(q) - i Omega V(q) - Omega^2 M] u = b,     G(Omega) = 2 omega Im<b, u> / (P_p P_s)

No modes, no normalisation, no truncated sum: the reference for the two modal forms, and the right tool
when the response is a band of strongly leaky, overlapping lines (the modal sum then converges slowly, as
PML continuum modes carry part of the response). The default grid is `points` (101) uniform samples over
the `spectrum` range plus a cluster on every significant line.

Outputs: per mode `mechanical_q_total`, `frequency_imag_GHz`, `linewidth_MHz` (from the complex resonance),
`gain_peak_per_W_per_m` (energy norm, Lorentzian with the mode's total Q), `gain_biorthogonal_per_W_per_m`
(`G^`, [re, im]), `gain_peak_biorthogonal_per_W_per_m`, `fano_asymmetry`, `residue_ratio` (`R_m` over the
energy-normalised value; 1 for a Hermitian problem). `spectrum.gain_per_W_per_m` is the sum of Lorentzians,
`spectrum.gain_modal_per_W_per_m` the left/right sum; `spectrum_driven` (and `brillouin_spectrum_driven.csv`)
has the driven gain with both modal forms on the same frequencies. `modal_analysis.force_fraction_in_pml`
is the share of the optical force inside the layer: the optical modes must have decayed before the PML
(a warning is issued above 1e-4), because the optical problem has no PML here.

### Choosing the gain method (`brillouin.method`)

One spectrum is reported as *the* gain, `brillouin.gain_spectrum` in `results.json` (and
`brillouin_gain.csv`); the other forms stay in `spectrum` / `spectrum_driven` for comparison.

| `method` | spectrum | when |
|---|---|---|
| `energy` | sum of energy-normalised Lorentzians | exact for a Hermitian problem (uniform `mechanical_q` only, no viscosity, no PML) |
| `modal` | left/right sum with complex residues | lossy or leaky lines (viscosity, PML), overlapping lines |
| `driven` | driven acoustic problem on the `driven` grid (no modes) | strongly leaky bands (low Q), reference for the others |
| `auto` (default) | `energy` if Hermitian; else `driven` if a significant line in the range has `Q < driven_below_q` (50) or a mode has no left vector; else `modal` | |

"Significant": `|G^| >= 1e-2` x the strongest line inside the spectrum range. The driven grid is
`driven: {start_GHz, stop_GHz, points: 101, per_line: 15}` (default range: `spectrum`); `method: driven`
solves it even with `driven: false`, and `driven: true` adds it to any other method as an overlay.

`results.json` also has `brillouin.method` (`requested`, `used`, `reason`, `label`), `brillouin.lines`
(per resonance: `frequency_GHz`, `frequency_imag_GHz`, `quality_factor`, `linewidth_MHz` (FWHM),
`gain_peak_per_W_per_m` = `Re G^`, `gain_dispersive_per_W_per_m` = `Im G^` (`G^` is the residue in gain
units), `gain_peak_energy_per_W_per_m`, `residue_ratio`, `fano_asymmetry`) and `brillouin.warnings`
(printed by `capivarax run -v`, shown in the UI):

* optical force inside the acoustic PML (above 1e-4 of `|b|^2`): the optical modes reach the layer;
* overlapping lines (non-Hermitian problem, separation below the mean linewidth; numerically split
  degenerate pairs below 10% of it are ignored): energy-normalised Lorentzians miss their interference;
* energy method on a non-Hermitian problem: the peak depends on where the PML starts;
* lines with `Q < driven_below_q` under the energy or modal method; modes with no left vector;
* a `spectrum.stop_GHz` above the highest acoustic mode solved (by more than the mean mode spacing):
  lines above it exist only in the driven gain;
* near-degenerate modes with an ill-conditioned Gram matrix (individual residues meaningless).

UI (**Brillouin** tab): Q_m (blank = none), material viscosity, acoustic PML (the Structure's PML, which
the Brillouin input otherwise drops), gain method, driven points and overlay, spectrum range. The results
show the method used and why, the warnings, and the energy / modal / driven curves overlaid (the one used
thick; toggles above the plot); the mode table has Q, linewidth, `Re G^` and the Fano ratio.

Python: `g = b.gain(res, method="auto", start_GHz=, stop_GHz=, compare=True)` returns a `GainSpectrum`
(`frequency_GHz`, `gain_per_W_per_m`, `method`, `reason`, `lines`, `warnings`, `curves`, `peak`,
`lines_frame()`, `plot(path=, log=)`, `to_dict()`), with the same rule and warnings as `capivarax run`.
Lower level: `res = b.run(...)` returns the records and `res["analysis"]`; `b.spectrum(f, res["couplings"])`
(Lorentzians), `b.modal_spectrum(f, res)` (left/right), `b.driven(f, res, fields_at=[f0])` (driven gain
and, on request, the driven displacement as a `FEMField`), `b.driven_grid(res, f0, f1, points)`.

Validation (`validation/brillouin_left_right/`, results in `brillouin_left_right_results.md`): silica rod
(Hermitian and viscous), z-cut LiNbO3 ridge with a 200 nm slab on silica (leaky, z-mirror left vectors) and
the same ridge in x-cut turned 30 degrees (no mirror plane, left vectors from `-q`).

## Output

* `results.json` (`physics: brillouin`): optical modes (and backward ones when solved), pump/Stokes, `q`,
  per acoustic mode: frequency, family, `effective_mass_kg_per_m`, `overlap_N_per_W_per_m` (photoelastic,
  roto_optic, moving_boundary, total; [re, im]), `photoelastic_components_N_per_W_per_m` (`xx` ... `zz`,
  `E_s,i* dEps_ij E_p,j`), `roto_optic_components_...`, `moving_boundary_components_...` (`nn` ... `zz` in the
  interface frame n, t = z x n, z), `Q_SBS_J_per_m`, `gain_over_Qm_per_W_per_m`, `gain_peak_per_W_per_m`,
  the spectra (`spectrum`: energy and modal on a uniform grid; `spectrum_driven`; `gain_spectrum`: the
  method used, with `method`, `lines` and `warnings` beside it). The free phase of each acoustic mode makes the moving-boundary overlap real positive
  (the volume one if there is no boundary term), so signs compare between modes and geometries.
* `brillouin_modes.csv` (one row per acoustic mode, every component), `brillouin_spectrum.csv`,
  `brillouin_gain.csv` (the method used), `brillouin_spectrum_driven.csv` (when solved).
* With `output.fields`: `fem_pump.npz`, `fem_stokes.npz`, `fem_acoustic_*.npz` and, for the modes with at
  least `maps_min_relative_gain` (1e-3) of the strongest gain (`maps: all` for every mode),
  `fem_overlap_*.npz` (`capivarax-fem/1`, kind `brillouin`): `deps_pe_<ij>`, `deps_ro_<ij>` (relative
  permittivity change per um of peak displacement, 1/um), `f_pe_<ij>`, `f_ro_<ij>` (N/(W m um^2):
  `capivarax.femfield.load(path).integrate("f_pe_xx")` gives the reported component), and `mb_cell`,
  `mb_cell_xy`, `mb_<ab>` (moving-boundary integral per interface facet, booked to a neighbouring cell;
  they sum to the reported components).

## Example and validation

`examples/silica_rod_brillouin.yaml`: 1 um silica rod, backward HE11 -> HE11, paper's material data.
`validation/silica_rod_brillouin.py` sweeps d = 0.4-1.5 um (Fig. 9c, 9d of the paper); results in
`validation/silica_rod_brillouin_results.md`. `tests/test_brillouin.py` also checks the overlap formula
against an independent finite difference: a static deformation `xi u` (q = 0) of an isotropic ellipse and of
a strongly birefringent, fully rotated biaxial crystal, where the mesh is moved and `eps` perturbed in the
material, and `d beta / d xi` is compared with `(k0/4) x` the overlap (photoelastic + roto-optic + moving
boundary): 0.1-0.3 % (converging with the mesh).

## Limits (for now)

Straight Cartesian guides only: no twist, symmetry reduction or cylindrical coordinates in this mode.
`geometry.pml` acts on the acoustic problem only: the optical modes must be guided and decay before the
layer. Both optical modes at the pump wavelength. Loss: uniform `Q_m`, material viscosity (Kelvin-Voigt)
and radiation; no surface or thermoelastic loss. The left/right analysis, the force vector and the driven
problem are serial. Just below a bulk-wave threshold of the layer's material (`Omega = v q`) the evanescent
field decays slowly and a PML of fixed thickness truncates it: check the driven gain against a thicker
layer / larger domain there (`validation/brillouin_left_right/ln_ridge.py` does).
