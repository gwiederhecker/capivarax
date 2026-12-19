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

## Output

* `results.json` (`physics: brillouin`): optical modes (and backward ones when solved), pump/Stokes, `q`,
  per acoustic mode: frequency, family, `effective_mass_kg_per_m`, `overlap_N_per_W_per_m` (photoelastic,
  roto_optic, moving_boundary, total; [re, im]), `photoelastic_components_N_per_W_per_m` (`xx` ... `zz`,
  `E_s,i* dEps_ij E_p,j`), `roto_optic_components_...`, `moving_boundary_components_...` (`nn` ... `zz` in the
  interface frame n, t = z x n, z), `Q_SBS_J_per_m`, `gain_over_Qm_per_W_per_m`, `gain_peak_per_W_per_m`,
  and the spectrum. The free phase of each acoustic mode makes the moving-boundary overlap real positive
  (the volume one if there is no boundary term), so signs compare between modes and geometries.
* `brillouin_modes.csv` (one row per acoustic mode, every component), `brillouin_spectrum.csv`.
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

Straight Cartesian guides only: no PML, twist, symmetry reduction or cylindrical coordinates in this mode.
Both optical modes at the pump wavelength. No acoustic loss model beyond the given `Q_m`.
