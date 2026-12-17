# Saved mode fields in native FEM form (`fem_*.npz`)

When fields are saved (`output.fields` in the input, or the *Save fields* / *Save displacement
fields* checkbox in the UI), every saved mode gets a file `fem_<label>.npz` next to
`results.json`. It holds the field on the FEM triangulation, as the piecewise polynomial the
solver works with: nodes, triangles and nodal values at the element order. No regular grid is
involved, so the field can be evaluated anywhere (and integrated) with the FEM interpolation.

| run | file names | listed in `results.json` as |
|---|---|---|
| optical, fixed wavelength | `fem_wl1.55_m0.npz` | `solves[i].modes[j].fem_file` |
| optical, tracked dispersion | `fem_wl1.55_tracked.npz` | `dispersion.fem_files` |
| acoustic | `fem_q4_m2.npz` | `solves[i].modes[j].fem_file` |

The grid-sampled `fields_*.npz` files (used by the UI for line cuts) are still written when
`output.fields.grid` is set. Input options:

```yaml
output:
  fields: {grid: [161, 121]}          # grid samples + native FEM file (default fem: true)
  fields: {grid: null, fem: true}     # native FEM file only
  fields: {grid: [161, 121], fem: false}   # grid samples only (old behaviour)
```

In the UI, the **Modes** tab (*Save field (FEM triangles, .npz)*) and the acoustic **Modes** tab
(*Save displacement (FEM triangles, .npz)*) download the file of the selected mode.

## Format `capivarax-fem/1`

| key | shape | meaning |
|---|---|---|
| `format` | str | `"capivarax-fem/1"` |
| `kind` | str | `"optical"` or `"acoustic"` |
| `fields` | (F,) str | `["E", "H"]` (H stored as Z0·H) or `["u"]` |
| `degree` | int | polynomial degree `k` on each triangle (≥ the mesh geometry order) |
| `continuous` | bool | `True`: neighbouring triangles share nodes (displacement, C0). `False`: every triangle has its own nodes, so fields that jump across cells (normal E at interfaces, and at the discretisation-error level across every Nédélec edge) are kept as they are |
| `ref_points` | (n, 2) | node positions on the reference triangle (0,0), (1,0), (0,1); `n = (k+1)(k+2)/2`, vertices first |
| `x`, `y` | (N,) | node coordinates, µm |
| `cells` | (C, n) int | node indices of each triangle, columns in `ref_points` order |
| `cell_tag` | (C,) int | region tag of each triangle; `region_names` / `region_tags` give the names |
| `Ex … Ez`, `Hx … Hz` / `ux uy uz` | (N,) complex | nodal values, lab-frame Cartesian components at z = 0; in cylindrical coordinates `Er Ephi Ez`, `Hr Hphi Hz` / `ur uphi uz` (see `docs/cylindrical.md`) |
| `component_labels` | (3,) str | `[x, y, z]` or `[r, phi, z]` |
| `mesh_nodes`, `mesh_cells`, `mesh_degree` | (P, 2), (C, 3 or 6), int | the gmsh geometry (for a curved mesh, columns 3–5 are the mid-nodes of edges 12, 02, 01) |
| `meta` | JSON str | mode index, wavelength and β/n_eff (optics) or q and frequency (acoustics), element, units, symmetry |

On triangle `c`, with nodes `I = cells[c]` and the Lagrange basis `φ_i` of `ref_points`
(`φ_i(ref_points[j]) = δ_ij`), the point and the field at reference coordinates ξ are

```
x(ξ) = Σ_i x[I_i] φ_i(ξ),   y(ξ) = Σ_i y[I_i] φ_i(ξ),   F(ξ) = Σ_i F[I_i] φ_i(ξ)
```

(isoparametric, so curved second-order cells are exact). Optical fields use one set of nodes
per cell (`continuous = False`), acoustic fields share them (`continuous = True`).

### Exactness

* Displacement `u`: stored in the solver's own Lagrange space, exact.
* Optical `E` with N1curl elements and no coordinate transform: N1curl of degree k lies in P_k,
  so the file reproduces the solver's E exactly (checked against the solver's own point
  evaluation to 1e-12, `tests/test_femfield.py`). N2curl of degree k is stored at degree k+1.
* `H = curl E / (i k0 μ)`, and E or H with a twist or PML transform: nodal interpolation of the
  solver's field at degree k, an error of the order of the discretisation error.
* Symmetry-reduced solves store the computed part only (`meta["symmetry"]`).

## Reading it

With capivarax installed (`capivarax.femfield` imports only NumPy):

```python
from capivarax.femfield import load

f = load("out/fem_wl1.55_m0.npz")
f.components                    # ['Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz']
f.meta["neff"], f.degree        # [2.4438, ~0], 2
f["Ex"]                         # nodal values (N,)

# point values with the FEM interpolation (NaN outside the mesh)
Ex = f.eval("Ex", [0.0, 0.1], [0.0, 0.05])
v = f.eval(["Ex", "Ey"], X, Y)  # any array shape

# integrals with a quadrature rule on every (curved) triangle; e.g. the power, = 1
P = f.integrate(lambda v, x, y: 0.5 * (v["Ex"] * v["Hy"].conj() - v["Ey"] * v["Hx"].conj()).real)
f.integrate("Ex", region="core")          # restrict to a region

# plotting: each triangle split into degree**2 linear pieces
import matplotlib.pyplot as plt, matplotlib.tri as mtri, numpy as np
x, y, tri, vals = f.refine()
plt.tripcolor(mtri.Triangulation(x, y, tri), np.abs(vals["Ex"]), shading="gouraud")
```

`f.quadrature(order)` returns the quadrature points and weights (|det J| included) of every cell,
`f.eval_ref(names, cells, xi, eta)` evaluates at given reference coordinates, and `f.locate(x, y)`
finds the cell and reference coordinates of points, for overlap integrals between optical and
acoustic files on different meshes.

Without capivarax: `numpy.load(path)`, build the Lagrange basis on `ref_points` (invert the
Vandermonde matrix of the monomials ξ^a η^b, a + b ≤ k) and apply the formulas above. For
P1/P2 with equispaced nodes (`degree` 1 or 2) the node order is the usual one: vertices, then the
mid-points of edges 12, 02, 01; for meshio or VTK (`VTK_QUADRATIC_TRIANGLE`) reorder the mid-nodes
to edges 01, 12, 20, that is columns `[0, 1, 2, 5, 3, 4]`.
