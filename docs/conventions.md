# Frames, orientation and units

## Solver frame
* Mesh coordinates `x`, `y` span the cross-section; `z` is the propagation direction.
* By convention `y` is the wafer normal (vertical) and `x` the in-plane transverse direction.
  The named orientations in the built-in library (`x-cut-y-prop`, ...) assume this.
* Fields are `E(x, y) exp(i(beta z - omega t))`. Lengths and wavelengths in um, `beta` in 1/um.
* "TE fraction" is `int |Ex|^2 / int (|Ex|^2 + |Ey|^2)` (quasi-TE = E mostly along `x`).
* Mode fields are normalised to `0.5 Re int (E x Z0 H*)_z dA = 1` (so `E` has units of
  `sqrt(Z0 W)/um` when read as physical); the phase makes the largest dof real.

## Crystal frame and orientation
* A material's tensors are tabulated in its crystal frame `X, Y, Z` (for LiNbO3, `Z` = c-axis;
  for KTP, `X, Y, Z` = alpha, beta, gamma).
* The orientation matrix `R` is the active rotation taking the crystal from the reference pose
  (crystal axes on lab axes) to its actual pose:
  * column `j` of `R` = crystal axis `j` in lab coordinates; row `i` = lab axis `i` in crystal coordinates;
  * `eps_lab = R eps_crystal R^T` (also `mu`); Voigt stiffness `c_lab = M c M^T` with the Bond
    stress matrix `M(R)` (Auld).
* Ways to specify `R` (all in YAML/JSON):

| form | meaning |
|---|---|
| `x-cut-y-prop` | named orientation stored with the material |
| `{lab_axes: {y: X, z: Y}}` | crystal direction along each lab axis (two suffice, third by right-hand rule; vectors such as `[0, 1, 1]` allowed) |
| `{crystal_axes: {X: y, Z: [1,0,0]}}` | lab direction of each crystal axis |
| `{axis_angle: {axis: [0,0,1], angle_deg: 90}}` | right-hand rule, active |
| `{euler: {seq: ZXZ, angles_deg: [a, b, c]}}` | upper-case intrinsic `R = R_Z(a) R_X(b) R_Z(c)`; lower-case extrinsic `R = R_z(c) R_x(b) R_z(a)`; identical to `scipy.spatial.transform.Rotation.from_euler` |
| `{matrix: [[...],[...],[...]]}` | checked to be proper orthogonal |
| `{numbat: "0,0,1,90"}` | NumBAT's axis-angle code (same active convention) |
| `{sequence: [s1, s2, ...]}` or `[s1, s2, ...]` | apply `s1`, then `s2`, ... about the **fixed lab axes**: `R = R_n ... R_1` |

Because each step in a sequence rotates about lab axes, "start from an x-cut, Y-propagating
wafer and then turn the propagation direction by phi within the wafer plane" is
`[x-cut-y-prop, {axis_angle: {axis: y, angle_deg: -phi}}]` (turning the crystal by `-phi`
about the wafer normal turns the guide by `+phi` relative to the crystal).

`brillouinx orient '<json spec>'` prints `R`; `brillouinx materials LiNbO3 --orientation x-cut-y-prop`
prints the crystal and lab-frame tensors.

## Tested properties (tests/test_rotations.py, tests/test_fem_consistency.py)
* axis-angle and every Euler sequence agree with SciPy; intrinsic = reversed extrinsic;
* sequences compose as `R_n ... R_1`, are associative, and `R` followed by `R^T` is the identity;
* `lab_axes` and `crystal_axes` give transposed descriptions of the same `R`; non-orthogonal or
  left-handed input is rejected;
* rank-2 rotation preserves the spectrum; a uniaxial crystal tilted by theta in the x-z plane gives
  the textbook extraordinary index `n(theta)` for a z-propagating, x-polarised plane wave;
* Bond-matrix rotation equals full 4th-rank rotation for an arbitrary stiffness;
* **FEM:** rotating the mesh by theta about z and the (arbitrarily tilted, biaxial) crystal by the
  same rotation reproduces all effective indices to 1e-10 relative; rotating the crystal alone does not.
