# Cylindrical coordinates: axisymmetric resonators

Rings, disks, toroids and other bodies of revolution are solved on their 2D meridional cross
section, with the azimuthal dependence `exp(i m φ)` taken analytically.  The same coordinate
system serves both solvers:

* **optical**: at fixed wavelength the eigenvalue is the azimuthal order `m` (complex when the
  resonator radiates through a PML); at fixed `β = m / R_ref` (`solver.azimuthal_order`) it is the
  resonant frequency.
* **acoustic** (`physics: acoustic`): the azimuthal order `m` is given and the eigenvalue is the
  frequency `Ω / 2π` (complex with a PML).

## Conventions

| mesh | meaning |
|---|---|
| `x` | radial: `r = x − axis` (the whole domain must have `r ≥ 0`) |
| `y` | axial, the rotation axis (for a ring: the wafer normal) |
| solver `z` | azimuthal, `φ̂` |

The lab frame is `X = r cos φ`, `Y = y`, `Z = r sin φ`, so at `φ = 0` the local frame
`(r̂, ŷ, φ̂)` coincides with the lab `(x, y, z)` that every other capivarax input uses.

The azimuthal coordinate is measured as an arc length at a **reference radius** `R_ref`
(`ξ₃ = R_ref φ`), so the formulation is exactly the transformation-optics one of the twist and the
PML: the Jacobian is `diag(1, 1, r / R_ref)` and `ε̃ = det J · J⁻¹ ε J⁻ᵀ`.  Consequences:

* the solver's `β` is `m / R_ref`; it reports `azimuthal_order = m = β R_ref`, `n_eff = m / (k₀ R_ref)`,
  the group index at `R_ref` and the free spectral range `FSR = c / (2π R_ref n_g)`;
* `solver.n_target` stays an effective index (at `R_ref`); it is converted to the order
  `m_target = n_target k₀ R_ref`;
* with a PML, `m` is complex and the radiation quality factor is `Q = k₀ n_g R_ref / (2 Im m)`;
  the nearest integer order is also given (the actual resonances need integer `m`: run at fixed
  `β = m / R_ref` with `solver.azimuthal_order: [m₁, m₂, …]` to get their wavelengths).

`R_ref` defaults to the outer radial extent of the regions; any value gives the same `m`
(it only changes which radius `n_eff`, `n_g` refer to).

```yaml
geometry:
  coordinates: {system: cylindrical, axis: 0.0, reference_radius: 22.2, tensor_frame: lab}
```

`coordinates: cylindrical` (a bare string) takes all defaults.

## Material tensors

* `tensor_frame: lab` (default): permittivity and stiffness tensors are given (after the usual
  `orientation` rotation) in the lab frame.  They must then be invariant under rotation about the
  axis `y`, otherwise the problem is not axisymmetric: isotropic media, uniaxial crystals with the
  optic axis along `y` (z-cut LiNbO₃ in a ring), hexagonal stiffness with `c ∥ y`.  Anything else
  (x-cut LiNbO₃, cubic Si with `[100] ∥ y`...) is refused with a message naming the region.
* `tensor_frame: local`: the tensor is given in the co-rotating frame `(r̂, ŷ, φ̂)` (the crystal
  turns with `φ`): any tensor is accepted.  Example: optic axis azimuthal everywhere.

Stiffness tensors are rotated with the Bond (6×6 Voigt) matrix of the orientation, exactly as in
the Cartesian solver.

Note: a real x-cut LiNbO₃ or Si ring is *not* axisymmetric (the crystal does not turn with φ), so
its modes couple different `m`; this solver does not treat that case.

## Elastic formulation

The strain of `u = (u_r, u_y, u_φ) exp(i(m φ − Ω t))` in the local frame adds the hoop terms
`ε_φφ = (u_r + i m u_φ) / r`, `2ε_rφ = ∂_r u_φ + (i m u_r − u_φ) / r`, `2ε_yφ = ∂_y u_φ + i m u_y / r`;
all integrals carry the weight `r` (with a radial PML, the complex-stretched `r̃` and `det J`).

On the axis (`r = 0` inside the domain) the regularity conditions of each `m` are imposed
automatically: `m = 0`: `u_r = u_φ = 0`; `|m| = 1`: `u_y = 0`; `|m| ≥ 2`: all components 0.

## PML

`geometry.pml` works as in Cartesian coordinates.  On the outer radial side (`sides: [right]`) the
complex stretch `r̃` enters both the radial derivative and the hoop factor `r̃ / R_ref`; on top or
bottom it only stretches `y`.  For leaky acoustic modes set `solver.frequency_target_GHz` as usual.

## Boundaries and the "infinite" cylinder

A rectangular cross section `r₀ < r < r₁`, `0 < y < H` with suitable top and bottom conditions
describes a cylinder that is infinite along `y` (axial wavenumber 0), which has exact solutions:

| solver | top/bottom | modes | exact |
|---|---|---|---|
| optical | PEC (default domain edge) | TM (E ∥ y) | Bessel `J_m, Y_m`, `H⁽¹⁾_m` outside |
| optical | PMC (`geometry.symmetry` or PMC sides) | TE (H ∥ y) | idem, TE matching |
| acoustic | `symmetric` (u_y = 0) | plane strain | Pochhammer–Chree at q = 0 |
| acoustic | `antisymmetric` (u_r = u_φ = 0) | anti-plane shear | `J'_m(Ω a / c_T) = 0` |

The new per-side acoustic conditions (`solver.boundary: {default, left, right, top, bottom}`) are
also available in Cartesian coordinates: `symmetric` (alias `roller`, `slip`) is a mirror plane with
zero normal displacement, `antisymmetric` one with zero tangential displacement.  In the UI they are
in **Boundaries → Sides of the rectangular domain**.

Restrictions: twist and the `x` mirror plane are refused in cylindrical coordinates (the `y` mirror
plane is allowed).

## Examples

* `examples/cylinder_infinite_optical.yaml`: n = 2 cylinder between PEC walls, TM and TE orders.
* `examples/cylinder_infinite_acoustic.yaml`: free 1 µm silica rod, plane-strain modes, m = 0…6.
* `examples/si3n4_ring_cylindrical.yaml`: Si₃N₄ microring, R = 23 µm, radial PML, bending Q.
  TE₀₀ at 1.55 µm: m = 165.214, n_eff(R_ref = 22.2 µm) = 1.8359, n_g = 2.142, FSR = 1003 GHz.

## Validation (`validation/cylindrical_resonators.py`)

Full tables in `validation/cylindrical_resonators_results.md`; exact values from
`capivarax.axisym_analytic` (complex-order Hankel functions via mpmath).

| benchmark | P2 | P3 |
|---|---|---|
| O1 closed n = 2 cylinder, PEC at r = 1, 5 µm: abs. error in m (TM / TE) | 5.2e-6 / 1.3e-5 | 4.2e-9 / 3.6e-9 |
| O2 axis inside the domain: m / group index / integer-m resonant λ | | 1.3e-9 / 5.5e-10 / 7e-11 |
| O3 open cylinder, radial PML, complex m (rel. Re, Im) | 6.6e-7, 6.4e-6 | 2.3e-9, 1.4e-7 |
| O4 LiNbO₃: z-cut (lab frame) and azimuthal axis (local frame), abs. in m | | 2.9e-9 |
| M1 free silica rod, plane strain / anti-plane, rel. in f | 1.6e-5 / 2.2e-4 | 1.9e-8 / 7.5e-7 |
| M2 CdS, hexagonal c ∥ axis (Bond-rotated), rel. in f | | 7.4e-8 |
| M3 leaky anti-plane modes, silica rod in Si₃N₄, radial PML, rel. Re, Im | 6.5e-6, 5.4e-5 | 4.6e-9, 3.0e-8 |
