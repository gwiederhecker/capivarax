# Anisotropic elastic modes and acoustic PML: benchmarks

Two independent references, both from `capivarax.elastic_layers` (new): the exact modes of
concentric cylindrical layers of **transversely isotropic** solids (isotropic, or hexagonal with
the c-axis along the guide axis), built from Mirsky's partial waves (two coupled quasi-P/quasi-SV
waves and one SH wave per azimuthal order, Bessel `J`, `J/Y` or outgoing `H(1)` per layer). The
determinant of the interface conditions (continuity of displacement and traction, free outer
surface or radiation into an unbounded cladding) is solved by a complex secant from the FEM value.
Checks of the reference itself: it reproduces Pochhammer-Chree (the earlier
`capivarax.elastic_analytic`) to 1e-13, an independent scalar torsional solution of a 3-layer rod
to machine precision, and FEM (P3) on a *closed* 3-layer rod to 2e-9 (3e-7 for an n = 7 mode).

Scripts: `validation/anisotropic_rod_acoustic.py`, `validation/capillary_acoustic_pml.py`.

## 1. Anisotropy

The elastic solver already assembled the full lab-frame 6x6 stiffness `C_lab = M C M^T` (Bond
matrix of the region's orientation), so no change to the formulation was needed; what was missing
was an independent anisotropic reference.

### 1. Hexagonal CdS rod (c-axis = rod axis), a = 0.5 um, q = 6/um

| family | n | FEM P2 (GHz) | FEM P3 (GHz) | exact (GHz) | rel. err P2 | rel. err P3 |
|---|---|---|---|---|---|---|
| F | 1 | 1.523214549 | 1.523209689 | 1.523209704 | 3.2e-06 | 9.3e-09 |
| F | 1 | 1.523214750 | 1.523209690 | 1.523209704 | 3.3e-06 | 9.0e-09 |
| T | 0 | 1.686831805 | 1.686831805 | 1.686831805 | 0.0e+00 | 0.0e+00 |
| n2 | 2 | 1.938030999 | 1.938022077 | 1.938021999 | 4.6e-06 | 4.1e-08 |
| n2 | 2 | 1.938031632 | 1.938022078 | 1.938021999 | 5.0e-06 | 4.1e-08 |
| L | 0 | 2.294154060 | 2.294151797 | 2.294151681 | 1.0e-06 | 5.1e-08 |
| F | 1 | 2.325304154 | 2.325299430 | 2.325299315 | 2.1e-06 | 4.9e-08 |
| F | 1 | 2.325304181 | 2.325299430 | 2.325299315 | 2.1e-06 | 4.9e-08 |
| n3 | 3 | 2.481613844 | 2.481586656 | 2.481586482 | 1.1e-05 | 7.0e-08 |
| n3 | 3 | 2.481635172 | 2.481586662 | 2.481586482 | 2.0e-05 | 7.2e-08 |
| n2 | 2 | 2.888008176 | 2.887980789 | 2.887980593 | 9.6e-06 | 6.8e-08 |
| n2 | 2 | 2.888008488 | 2.887980789 | 2.887980593 | 9.7e-06 | 6.8e-08 |
| n4 | 4 | 3.051463728 | 3.051314866 | 3.051314531 | 4.9e-05 | 1.1e-07 |
| n4 | 4 | 3.051466693 | 3.051314868 | 3.051314531 | 5.0e-05 | 1.1e-07 |

Dispersion q = 1..12 /um, 12 modes each, P3: 144 modes, max relative error 3.6e-07

### 2. Silicon rods along [100], [110], [111]: long-wave extensional velocity vs Young's modulus

| axis | E (GPa), compliance formula | sqrt(E/rho) (m/s) | FEM v(q->0) (m/s) | rel. err |
|---|---|---|---|---|
| [100] | 130.016 | 7471.614 | 7471.615 | 7.7e-08 |
| [110] | 168.931 | 8516.680 | 8516.681 | 1.4e-07 |
| [111] | 187.653 | 8976.216 | 8976.217 | 4.7e-08 |


The [110] and [111] rods have a full lab-frame stiffness (extension-twist coupling in [111]);
their Young's moduli (130.0, 168.9, 187.7 GPa) are the textbook silicon values. The long-wave
check is independent of the Bond-matrix rotation (it uses the compliance formula).

![anisotropic rod](anisotropic_rod_acoustic.png)

## 2. Acoustic PML and the anti-resonant capillary

**Formulation.** Complex coordinate stretching of the transverse coordinates, `x~ = x + i int sigma`
(the same `CartesianPML` / `CylindricalPML` maps as the optical PML): transverse derivatives become
`grad J^-1`, the area element `det J dA`, in all four blocks `K0, K1, K2, M`. The stretch is
**frequency independent** (`sigma0` fixed per solve), so at fixed real `q` the problem stays a
*linear* generalised eigenproblem in `Omega^2`, now non-Hermitian: leaky modes come out with a
**complex frequency at real q** (temporal decay, `Im Omega < 0`). This keeps the fixed-wavenumber
driver of the elastic solver (no nonlinear eigenproblem, no change of driver), and the spatial
loss follows exactly from `alpha = -Im Omega / v_g` (amplitude), with `v_g` from Hellmann-Feynman
using the left eigenvector (`y = P u` for z-mirror-symmetric media, otherwise one solve at `-q`).
A complex-`q` formulation at fixed frequency would need the quadratic eigenproblem in `q` (the
fixed-frequency driver the solver does not have yet); for the modes here `Q > 40`, where the two
are related by `Im q = -Im Omega / v_g` to first order.

**Strength.** As in optics, leaky modes radiate at grazing incidence, so `sigma0` uses the
transverse wavenumber `k_t = sqrt((Omega_t/v)^2 - q^2)` of the slowest bulk wave of the cladding
that radiates at the target frequency (`geometry.pml.k_transverse: auto`), not `Omega_t / v`.
`solver.frequency_target_GHz` is therefore required with a PML.

**Benchmark (most defensible reference).** A thin silica ring (SiO2_2013_Laude, inner radius 5 um,
thickness t) inside Si3N4 (Si3N4_2014_Wolff, **exactly isotropic**: `c44 = (c11-c12)/2`), which also
fills the core: the core is *faster* than the wall (shear 6090 vs 3751 m/s), so core-guided modes
travel faster than the cladding's shear waves and leak, confined only by anti-resonant reflection
in the slow wall, the elastic analogue of the air-core mode of the optical anti-resonant capillary.
Reference: exact leaky modes of the 3-layer cylinder with an outgoing Hankel cladding.
Note: NumBAT's `Si3N4_2021_Steel` is labelled isotropic but has `c44 = 108 != (c11-c12)/2 = 119`
GPa (cubic); with it the FEM (correctly) sees an anisotropic cladding and the isotropic reference
is off by ~1e-3, so it is not used (the UI now flags such materials).

### Exact leaky modes, a = 5.0 um, t = 0.3 um, q = 4.0/um

| mode | f (GHz) | Im f (GHz) | Q | loss (dB/cm) |
|---|---|---|---|---|
| F (n=1) | 3.914412545 | -1.875165e-03 | 1044 | 171.04 |
| T (n=0) | 3.949369092 | -1.233104e-02 | 160 | 1133.67 |
| L (n=0) | 3.982572219 | -1.676774e-03 | 1188 | 156.85 |
| n=2 | 3.968780006 | -6.405363e-03 | 310 | 596.52 |

### FEM vs exact at t = 0.3 um (relative errors of Re f and Im f)

| configuration | dofs | time (s) | F (n=1) Re / Im | T (n=0) Re / Im | L (n=0) Re / Im | n=2 Re / Im | loss F (dB/cm) FEM / exact |
|---|---|---|---|---|---|---|---|
| circular PML, P2 | 85653 | 14 | 4.1e-07 / 1.9e-04 | 2.9e-07 / 1.4e-05 | 2.0e-06 / 7.7e-04 | 1.3e-06 / 1.6e-04 | 171.071 / 171.039 (v_g 5983.3 / 5983.3 m/s) |
| circular PML, P3 | 192315 | 100 | 9.3e-10 / 3.7e-06 | 7.7e-10 / 1.3e-07 | 2.3e-09 / 1.4e-06 | 2.0e-09 / 2.3e-07 | 171.038 / 171.039 (v_g 5983.3 / 5983.3 m/s) |
| rectangular PML, P2 | 96111 | 36 | 4.2e-07 / 1.7e-04 | 1.5e-07 / 1.7e-05 | 2.0e-06 / 7.7e-04 | 1.2e-06 / 1.6e-04 | 171.068 / 171.039 (v_g 5983.3 / 5983.3 m/s) |
| circular, P2, PML 2 um | 74370 | 18 | 1.7e-07 / 5.5e-05 | 8.7e-07 / 1.0e-03 | 1.6e-06 / 1.7e-04 | 1.2e-06 / 6.5e-04 | 171.048 / 171.039 (v_g 5983.3 / 5983.3 m/s) |
| circular, P2, k_t = Omega/v_s (normal incidence) | 85653 | 16 | 4.8e-05 / 1.7e-01 | 2.6e-04 / 1.6e-01 | 1.4e-05 / 7.6e-03 | 9.1e-05 / 4.6e-02 | 142.539 / 171.039 (v_g 5985.4 / 5983.3 m/s) |

### Quality factor against wall thickness (FEM circular PML P2 vs exact)

| t (um) | F (n=1): Q FEM / exact, Re err | L (n=0): Q FEM / exact, Re err |
|---|---|---|
| 0.1 | 45 / 45, 2.0e-08 | 38 / 38, 2.4e-06 |
| 0.2 | 204 / 204, 9.1e-07 | 202 / 202, 2.5e-06 |
| 0.3 | 1044 / 1044, 4.1e-07 | 1187 / 1188, 2.0e-06 |
| 0.4 | 1253 / 1253, 2.3e-07 | 4185 / 4189, 1.5e-06 |
| 0.5 | 804 / 804, 1.9e-07 | 7679 / 7685, 1.2e-06 |
| 0.6 | 222 / 222, 5.2e-08 | 5882 / 5886, 9.5e-07 |


The F (n = 1) and L (n = 0) modes show the anti-resonance: their quality factor peaks near
t = 0.37 um and t = 0.52 um and drops at the wall resonance (t ~ 0.62 um for F). With the PML tuned
for normal incidence (`k_t = Omega/v_s`) the loss is off by 17%, the same grazing-incidence
pitfall found for the optical capillary.

![capillary acoustic PML](capillary_acoustic_pml.png)
