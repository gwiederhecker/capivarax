# Python geometry API (`capivarax.builder`)

A script builds the cross-section from shapes and writes the same input YAML that
`capivarax run` and the browser UI read. Loops, parameters and arithmetic stay in Python, the
YAML stays the reproducible record, and the API is small enough for an assistant (Claude in
VS Code, say) to write against reliably: `CLAUDE.md` at the repository root is the short guide
for that.

```python
from capivarax.builder import Model, rect, ridge

m = Model("x-cut TFLN ridge")
m.domain(rect(8.0, 5.0, center=(0, 0.5)), "Air")
m.layer("box", -2.0, 0.0, "SiO2")
m.layer("slab", 0.0, 0.3, "LiNbO3", orientation="x-cut-y-prop", mesh_size=0.04)
m.add("ridge", ridge(1.2, 0.3, 60, base_y=0.3), "LiNbO3", orientation="x-cut-y-prop", mesh_size=0.04)
m.mesh(size=0.25)
m.set(wavelength=1.55, solver={"num_modes": 4, "element": {"family": "N1curl", "degree": 2}})
m.check(); m.plot("tfln.png"); m.save("tfln.yaml")       # capivarax run tfln.yaml, or m.run()
```

Units and frame as everywhere in capivarax (`docs/conventions.md`): um, degrees, `y` = wafer
normal, `z` = propagation.

With the browser UI open on the same folder (`capivarax ui --folder DIR`), `m.save(...)` and
`m.run(...)` show up there as they happen: see "folder watching" in `docs/ui.md`.

## Shapes

| constructor | YAML shape | notes |
|---|---|---|
| `rect(width, height, center=(0, 0))` | `rectangle` | |
| `box(x0, y0, x1, y1)` | `rectangle` | from two corners |
| `circle(radius, center)` | `circle` | |
| `ellipse(rx, ry, center)` | `ellipse` | axis-aligned |
| `polygon(points)` | `polygon` | closed automatically, stored counter-clockwise |
| `trapezoid(bottom_width, top_width, height, center)` | `trapezoid` | `center` at mid-height |
| `ridge(width, height, sidewall_deg=90, base_y=0, x=0, width_at="top")` | `trapezoid` | etched ridge standing on `y = base_y`; wall-to-substrate angle |
| `hole_lattice(pitch, radius= or diameter=, rings, lattice="hexagonal", missing=1, center)` | `hole_lattice` | many holes, one region (PCF cladding) |

Shapes are immutable values with `translate(dx, dy)`, `moved_to(x, y)`, `rotate(deg, about=None)`,
`mirror("x"|"y", at=0)`, and queries `bbox()`, `area()`, `contains(x, y)`, `outlines()`.
A rectangle or trapezoid rotated by a non-multiple of 90 deg becomes a polygon; ellipses only
rotate by multiples of 90 deg and hole lattices by their symmetry angle.

## Model

| method | effect |
|---|---|
| `Model(name, physics=None, **blocks)` | new input; `blocks` as in `set` |
| `domain(shape, material, name="domain", ...)` | background rectangle or circle |
| `add(name, shape, material, orientation=, mesh_size=, edge_mesh_size=, edge_distance=)` | region; later wins |
| `layer(name, y0, y1, material, ...)` | full-width horizontal layer (rectangular domain) |
| `layers([(name, thickness, material), ...], start=y)` | stack going up from `y` |
| `ring(name, r_in, r_out, material, center=, fill=None, fill_name=None, ...)` | annulus: disk `name` plus inner disk of `fill` (default: what was at the centre) |
| `remove(name)`, `region(name)`, `regions` | edit and inspect |
| `mesh(size=, order=, algorithm=)` | global mesh controls |
| `symmetry(x=, y=)` | `"pec"`/`"pmc"` wall on the domain's mid-planes |
| `pml(thickness, **options)` | `shape`, `order`, `reflection`, `sides`, ... as in the YAML |
| `twist(period_mm= or rate= ...)` | helicoidal guide |
| `cylindrical(axis=0, reference_radius=None, tensor_frame=None)` | axisymmetric resonator |
| `define_material(name, spec)` | inline material under `materials.define` |
| `set(**blocks)` | top-level blocks verbatim (`wavelength`, `solver`, `output`, `physics`, ...); `None` removes |
| `material_at(x, y)`, `region_at(x, y)`, `materials_used()` | point queries |
| `to_dict()`, `to_yaml(header=)`, `save(path)` | output; `save` runs `check()` first |
| `Model.from_yaml(path)`, `Model.from_dict(cfg)` | load an existing input to modify it in Python |
| `check(materials=True, raise_on_warning=False)` | raises `GeometryError` on errors, returns warnings |
| `plot(path=None, ax=None)` | matplotlib drawing of the regions, PML edge and symmetry cut |
| `build_mesh()`, `mesh_arrays()`, `mesh_summary()` | gmsh mesh exactly as `capivarax run` builds it (needs DOLFINx) |
| `run(path=None)` | save and solve; returns the results dict |

`check()` reports as **errors**: schema violations, unknown materials, a region entirely outside
the domain, a rectangular PML on a circular domain, symmetry with twist. As **warnings**: no
wavelength/wavenumber yet, a region cut off by the domain edge, a region completely covered by
later regions (it would get no cells), a PML over half the domain, a region that is not mirror
symmetric about a requested symmetry plane.

From the shell, `capivarax check input.yaml [--plot geom.png] [--mesh]` runs the same checks on
any YAML input.

## Examples

`examples/python/`: `si3n4_ring_air_top.py`, `capillary_arf.py` (ring + PML + quarter symmetry),
`twisted_pcf.py` (hole lattice + twist) and `tfln_ridge_xcut.py` reproduce the YAML examples of the
same name (the tests check this); `coupler_gap_scan.py` writes one input per coupler gap and, with
`--run`, prints the supermode splitting and coupling length.
