"""Declarative 2D cross-section geometry, meshed with gmsh (OpenCASCADE kernel).

A geometry is a background ``domain`` plus an ordered list of ``regions``.
Regions are fragmented against each other; where shapes overlap, the region
listed *later* wins.  Each region becomes one cell tag (``domain`` = 1, then
2, 3, ... in list order) so material and orientation can be assigned per
region.

Shapes (all lengths in um)::

    {shape: rectangle, center: [x, y], width: w, height: h}
    {shape: circle,    center: [x, y], radius: r}
    {shape: ellipse,   center: [x, y], rx: a, ry: b}
    {shape: polygon,   points: [[x, y], ...]}
    {shape: trapezoid, center: [x, y], top_width: wt, bottom_width: wb, height: h}  # ridge with sloped walls
    {shape: hole_lattice, center: [x, y], lattice: hexagonal, pitch: L, radius: r, rings: N,
     missing: 1}   # many circles in one region, e.g. the air holes of a photonic crystal fibre

``hole_lattice`` places circles of radius ``r`` on a hexagonal (default) or square lattice of
pitch ``L`` around ``center``, in rings ``missing .. N`` (ring ``k`` has ``6k`` sites on a
hexagonal and ``8k`` on a square lattice; ring 0 is the centre).  ``missing: 1`` (default)
leaves out only the central hole, giving a solid-core PCF with ``N`` rings of holes;
``missing: 2`` leaves out the first ring as well (a 7-cell core).  ``diameter`` may be given
instead of ``radius``.

An optional ``pml`` block turns the outer part of the domain into a perfectly matched layer::

    pml: {thickness: 2.0, order: 2, reflection: 1e-8, sides: [left, right, bottom, top]}   # rectangular frame
    pml: {shape: circular, thickness: 2.0}      # annulus r > R - d of a circular domain (or r > min(w,h)/2 - d)

(see :class:`capivarax.transforms.CartesianPML` and :class:`~capivarax.transforms.CylindricalPML`).

The mesh is cut along the inner edges of the layer, so regions keep their materials inside the
PML (a substrate reaching the domain edge continues into the layer, as it should).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Region", "Geometry", "build_mesh", "MeshBundle"]


_NON_SHAPE = ("name", "material", "orientation", "mesh_size", "edge_mesh_size", "edge_distance")


@dataclass
class Region:
    name: str
    shape: dict[str, Any]
    material: str
    orientation: Any = None
    mesh_size: float | None = None
    edge_mesh_size: float | None = None  # size on the region's boundary (corners/interfaces)
    edge_distance: float | None = None  # grade from edge_mesh_size to mesh_size over this distance
    tag: int = 0


@dataclass
class Geometry:
    domain: Region
    regions: list[Region] = field(default_factory=list)
    mesh_size: float = 0.1
    mesh_order: int = 1
    algorithm: int = 6
    pml: dict[str, Any] | None = None
    clip: tuple[float, float, float, float] | None = None  # (x0, y0, x1, y1): domain cut to this box (symmetry)
    #: ``geometry.coordinates``: None (Cartesian, straight guide) or the normalised cylindrical spec
    #: ``{"system": "cylindrical", "axis": x_a, "reference_radius": R, "tensor_frame": "lab"|"local"}``
    coordinates: dict[str, Any] | None = None
    #: ``geometry.mesh.refine``: mesh-only zones ``{shape: rectangle|circle, center, width/height|radius,
    #: size, transition}`` (element size inside, graded to the global size over ``transition``)
    refine: list[dict[str, Any]] = field(default_factory=list)

    @property
    def cylindrical(self) -> bool:
        return bool(self.coordinates) and self.coordinates.get("system") == "cylindrical"

    @property
    def all_regions(self) -> list[Region]:
        return [self.domain, *self.regions]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Geometry":
        dom = d["domain"]
        domain = Region(
            name=dom.get("name", "domain"),
            shape={k: v for k, v in dom.items() if k not in _NON_SHAPE},
            material=dom["material"],
            orientation=dom.get("orientation"),
            mesh_size=dom.get("mesh_size"),
            tag=1,
        )
        regions = []
        for i, r in enumerate(d.get("regions", []) or []):
            regions.append(
                Region(
                    name=r.get("name", f"region{i + 1}"),
                    shape={k: v for k, v in r.items() if k not in _NON_SHAPE},
                    material=r["material"],
                    orientation=r.get("orientation"),
                    mesh_size=r.get("mesh_size"),
                    edge_mesh_size=r.get("edge_mesh_size"),
                    edge_distance=r.get("edge_distance"),
                    tag=i + 2,
                )
            )
        names = [domain.name] + [r.name for r in regions]
        if len(set(names)) != len(names):
            raise ValueError(f"region names must be unique: {names}")
        m = d.get("mesh", {}) or {}
        pml = d.get("pml")
        if pml:
            pml = dict(pml)
            pshape = str(pml.get("shape", "rectangular")).lower()
            if pshape == "rectangular" and domain.shape.get("shape") != "rectangle":
                raise ValueError("a rectangular geometry.pml needs a rectangular domain (use shape: circular)")
            if pshape == "circular" and domain.shape.get("shape") not in ("rectangle", "circle"):
                raise ValueError("a circular geometry.pml needs a circular or rectangular domain")
            if float(pml.get("thickness", 0)) <= 0:
                raise ValueError("geometry.pml.thickness must be > 0")
        clip = d.get("clip")
        g = cls(domain, regions, float(m.get("size", 0.1)), int(m.get("order", 1)), int(m.get("algorithm", 6)),
                pml or None, tuple(map(float, clip)) if clip else None)
        g.coordinates = coordinates_spec(d.get("coordinates"), g)
        for z in m.get("refine", []) or []:
            z = dict(z)
            if z.get("shape") == "rectangle" and not (z.get("width") and z.get("height")):
                raise ValueError("geometry.mesh.refine: a rectangle zone needs width and height")
            if z.get("shape") == "circle" and not z.get("radius"):
                raise ValueError("geometry.mesh.refine: a circle zone needs radius")
            if z.get("shape") not in ("rectangle", "circle"):
                raise ValueError("geometry.mesh.refine: shape must be rectangle or circle")
            g.refine.append(z)
        return g

    def pml_transform(self):
        """The :class:`~capivarax.transforms.CartesianPML` of this geometry, or ``None``."""
        from .transforms import make_pml

        return make_pml(self.pml, self.full_bounding_box(), self.domain.shape)

    def bounding_box(self) -> tuple[float, float, float, float]:
        b = self._full_box()
        if self.clip:
            c = self.clip
            return (max(b[0], c[0]), max(b[1], c[1]), min(b[2], c[2]), min(b[3], c[3]))
        return b

    def full_bounding_box(self) -> tuple[float, float, float, float]:
        """Bounding box of the domain before any symmetry clip."""
        return self._full_box()

    def _full_box(self) -> tuple[float, float, float, float]:
        s = self.domain.shape
        c = np.asarray(s.get("center", [0.0, 0.0]), float)
        if s["shape"] == "rectangle":
            return (c[0] - s["width"] / 2, c[1] - s["height"] / 2, c[0] + s["width"] / 2, c[1] + s["height"] / 2)
        if s["shape"] == "circle":
            r = s["radius"]
            return (c[0] - r, c[1] - r, c[0] + r, c[1] + r)
        raise ValueError("domain must be a rectangle or a circle")


def shape_x_extent(s: dict[str, Any]) -> tuple[float, float]:
    """``(x_min, x_max)`` of a region shape (um)."""
    kind = s["shape"]
    c = np.asarray(s.get("center", [0.0, 0.0]), float)
    if kind == "rectangle":
        return c[0] - float(s["width"]) / 2, c[0] + float(s["width"]) / 2
    if kind == "circle":
        return c[0] - float(s["radius"]), c[0] + float(s["radius"])
    if kind == "ellipse":
        return c[0] - float(s["rx"]), c[0] + float(s["rx"])
    if kind == "trapezoid":
        w = max(float(s["top_width"]), float(s["bottom_width"])) / 2
        return c[0] - w, c[0] + w
    if kind == "polygon":
        xs = [float(p[0]) for p in s["points"]]
        return min(xs), max(xs)
    if kind == "hole_lattice":
        sites = lattice_sites(s)
        r = _lattice_radius(s)
        return float(sites[:, 0].min() - r), float(sites[:, 0].max() + r)
    raise ValueError(f"unknown shape {kind!r}")


COORDINATE_SYSTEMS = ("cartesian", "cylindrical")


def coordinates_spec(spec: Any, geom: "Geometry") -> dict[str, Any] | None:
    """Normalise ``geometry.coordinates`` (``None``/``cartesian`` -> ``None``).

    Cylindrical (axisymmetric resonator): the mesh ``x`` is the radial coordinate measured from
    the rotation axis at ``x = axis`` (``r = x - axis >= 0`` everywhere in the domain), the mesh
    ``y`` is the axial coordinate (parallel to the rotation axis, the wafer normal of a ring or
    disk), and the third direction ``z`` of the straight-guide solver becomes the azimuth ``phi``.
    ``reference_radius`` (default: the largest ``r`` reached by a region other than the domain,
    i.e. the outer radius of the ring or disk) converts the azimuthal order ``m`` to the
    propagation constant and effective index used by the solvers and the input
    (``beta = m / R_ref``, ``n_eff = m / (k0 R_ref)``).
    ``tensor_frame``: ``lab`` (default) takes the material orientation in the fixed lab frame and
    requires every tensor to be invariant under rotations about the axis (``y``), as an
    axisymmetric structure must be; ``local`` takes the tensor in the local frame
    ``(r, axis, phi) = (x, y, z)``, i.e. crystal axes co-rotating with ``phi`` (e.g. radial poling).
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        spec = {"system": spec}
    spec = dict(spec)
    system = str(spec.get("system", "cartesian")).lower()
    if system not in COORDINATE_SYSTEMS:
        raise ValueError(f"geometry.coordinates.system must be one of {COORDINATE_SYSTEMS}, got {system!r}")
    if system == "cartesian":
        return None
    axis = float(spec.get("axis", 0.0))
    x0, _, x1, _ = geom.full_bounding_box()
    span = x1 - x0
    if x0 < axis - 1e-9 * span:
        raise ValueError(f"cylindrical coordinates: the domain reaches x = {x0:g} < axis = {axis:g}; "
                         "the mesh x is the radius r = x - axis and must be >= 0")
    R = spec.get("reference_radius")
    if R in (None, "auto"):
        xs = [shape_x_extent(r.shape)[1] for r in geom.regions]
        R = (max(xs) if xs else x1) - axis
    R = float(R)
    if R <= 0:
        raise ValueError("cylindrical coordinates: reference_radius must be > 0")
    frame = str(spec.get("tensor_frame", "lab")).lower()
    if frame not in ("lab", "local"):
        raise ValueError("geometry.coordinates.tensor_frame must be lab or local")
    return {"system": "cylindrical", "axis": axis, "reference_radius": R, "tensor_frame": frame}


def lattice_sites(s: dict[str, Any]) -> np.ndarray:
    """Centres of the circles of a ``hole_lattice`` shape, shape ``(n, 2)``."""
    c = np.asarray(s.get("center", [0.0, 0.0]), float)
    L = float(s["pitch"])
    rings = int(s["rings"])
    first = int(s.get("missing", 1))
    kind = s.get("lattice", "hexagonal")
    pts: list[tuple[float, float]] = []
    for k in range(first, rings + 1):
        if k == 0:
            pts.append((0.0, 0.0))
            continue
        if kind == "hexagonal":
            u = [np.array([np.cos(np.pi / 3 * m), np.sin(np.pi / 3 * m)]) for m in range(6)]
            for m in range(6):
                for t in range(k):
                    p = L * (k * u[m] + t * u[(m + 2) % 6])
                    pts.append((p[0], p[1]))
        elif kind == "square":
            for i in range(-k, k + 1):
                for j in range(-k, k + 1):
                    if max(abs(i), abs(j)) == k:
                        pts.append((L * i, L * j))
        else:
            raise ValueError(f"hole_lattice: unknown lattice {kind!r} (hexagonal, square)")
    return np.asarray(pts, float).reshape(-1, 2) + c


def _lattice_radius(s: dict[str, Any]) -> float:
    if "radius" in s:
        return float(s["radius"])
    if "diameter" in s:
        return 0.5 * float(s["diameter"])
    raise ValueError("hole_lattice needs radius or diameter")


def _add_shapes(occ, s: dict[str, Any]) -> list[int]:
    """OCC surface tags of a region (several for ``hole_lattice``)."""
    if s["shape"] == "hole_lattice":
        r = _lattice_radius(s)
        sites = lattice_sites(s)
        if len(sites) == 0:
            raise ValueError("hole_lattice has no holes (rings < missing)")
        return [occ.addDisk(float(x), float(y), 0.0, r, r) for x, y in sites]
    return [_add_shape(occ, s)]


def _add_shape(occ, s: dict[str, Any]) -> int:
    kind = s["shape"]
    c = np.asarray(s.get("center", [0.0, 0.0]), float)
    if kind == "rectangle":
        w, h = float(s["width"]), float(s["height"])
        return occ.addRectangle(c[0] - w / 2, c[1] - h / 2, 0.0, w, h)
    if kind == "circle":
        r = float(s["radius"])
        return occ.addDisk(c[0], c[1], 0.0, r, r)
    if kind == "ellipse":
        rx, ry = float(s["rx"]), float(s["ry"])
        if rx >= ry:
            return occ.addDisk(c[0], c[1], 0.0, rx, ry)
        tag = occ.addDisk(c[0], c[1], 0.0, ry, rx)
        occ.rotate([(2, tag)], c[0], c[1], 0.0, 0, 0, 1, np.pi / 2)
        return tag
    if kind in ("polygon", "trapezoid"):
        if kind == "trapezoid":
            wt, wb, h = float(s["top_width"]), float(s["bottom_width"]), float(s["height"])
            pts = [(c[0] - wb / 2, c[1] - h / 2), (c[0] + wb / 2, c[1] - h / 2), (c[0] + wt / 2, c[1] + h / 2), (c[0] - wt / 2, c[1] + h / 2)]
        else:
            pts = [tuple(map(float, p)) for p in s["points"]]
        ptags = [occ.addPoint(x, y, 0.0) for x, y in pts]
        ltags = [occ.addLine(ptags[i], ptags[(i + 1) % len(ptags)]) for i in range(len(ptags))]
        loop = occ.addCurveLoop(ltags)
        return occ.addPlaneSurface([loop])
    raise ValueError(f"unknown shape {kind!r}")


@dataclass
class MeshBundle:
    mesh: Any
    cell_tags: Any
    facet_tags: Any
    geometry: Geometry
    #: line elements of every gmsh curve (outer boundary, interfaces): ``{"xy": (M, 2, 2) end points,
    #: "curve": (M,) gmsh curve tag}``; used to pick boundary segments (acoustic clamping, UI)
    edges: dict[str, np.ndarray] | None = None


def _curve_edges() -> dict[str, np.ndarray]:
    """End points (corner nodes) and curve tag of every 1D mesh element of the current gmsh model."""
    import gmsh

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    pos = np.zeros((int(node_tags.max()) + 1 if len(node_tags) else 1, 2))
    pos[node_tags.astype(np.int64)] = coords.reshape(-1, 3)[:, :2]
    xy, cv = [], []
    for _, ctag in gmsh.model.getEntities(1):
        types, _, nodes = gmsh.model.mesh.getElements(1, ctag)
        for et, nd in zip(types, nodes):
            nn = gmsh.model.mesh.getElementProperties(et)[3]
            ends = np.asarray(nd, np.int64).reshape(-1, nn)[:, :2]
            xy.append(pos[ends])
            cv.append(np.full(len(ends), ctag, np.int32))
    if not xy:
        return {"xy": np.zeros((0, 2, 2)), "curve": np.zeros(0, np.int32)}
    return {"xy": np.concatenate(xy), "curve": np.concatenate(cv)}


def build_mesh(geom: Geometry, comm=None, verbose: bool = False, msh_file: str | None = None) -> MeshBundle:
    """Mesh ``geom`` with gmsh and return a DOLFINx mesh with region cell tags."""
    import gmsh
    from mpi4py import MPI

    from dolfinx.io import gmsh as gmshio

    comm = comm or MPI.COMM_WORLD
    initialized_here = not gmsh.isInitialized()
    if initialized_here:
        gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.model.add("cross_section")
    try:
        if comm.rank == 0:
            occ = gmsh.model.occ
            if geom.domain.shape.get("shape") == "hole_lattice":
                raise ValueError("the domain must be a rectangle or a circle")
            tags, region_of = [], []
            for idx, r in enumerate(geom.all_regions):
                for t in _add_shapes(occ, r.shape):
                    tags.append(t)
                    region_of.append(idx)
            if geom.clip:  # symmetry-reduced circular domain: intersect the disk with the kept box
                cx0, cy0, cx1, cy1 = geom.clip
                box = occ.addRectangle(cx0, cy0, 0.0, cx1 - cx0, cy1 - cy0)
                cut, _ = occ.intersect([(2, tags[0])], [(2, box)])
                tags[0] = cut[0][1]
            nreg = len(tags)
            pml = geom.pml_transform()
            if pml is not None:  # cut the mesh along the PML's inner edge (owns no cells)
                if hasattr(pml, "r0"):
                    tags.append(occ.addDisk(pml.center[0], pml.center[1], 0.0, pml.r0, pml.r0))
                else:
                    xi0, eta0, xi1, eta1 = pml.inner
                    tags.append(occ.addRectangle(xi0, eta0, 0.0, xi1 - xi0, eta1 - eta0))
            if len(tags) > 1:
                _, out_map = occ.fragment([(2, tags[0])], [(2, t) for t in tags[1:]])
            else:
                out_map = [[(2, tags[0])]]
            occ.synchronize()
            owner: dict[int, int] = {}
            for k, pieces in enumerate(out_map[:nreg]):  # later inputs override earlier
                for dim, t in pieces:
                    if dim == 2:
                        owner[t] = region_of[k]
            # Pieces outside the domain are dropped.
            dom_pieces = {t for d, t in out_map[0] if d == 2}
            every = {t for pieces in out_map for d, t in pieces if d == 2}  # incl. PML-cut pieces
            outside = [(2, t) for t in every if t not in dom_pieces]
            if outside:
                gmsh.model.occ.remove(outside, recursive=True)
                gmsh.model.occ.synchronize()
                for _, t in outside:
                    owner.pop(t, None)
            for idx, reg in enumerate(geom.all_regions):
                surf = [t for t, o in owner.items() if o == idx]
                if surf:
                    gmsh.model.addPhysicalGroup(2, surf, reg.tag, name=reg.name)
            bnd = gmsh.model.getBoundary([(2, t) for t in owner], oriented=False, combined=True)
            gmsh.model.addPhysicalGroup(1, [abs(t) for _, t in bnd], 1, name="outer")

            # Mesh size: global max, per-region constant fields.
            gmsh.option.setNumber("Mesh.MeshSizeMax", geom.mesh_size)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
            gmsh.option.setNumber("Mesh.Algorithm", geom.algorithm)
            fields = []
            for idx, reg in enumerate(geom.all_regions):
                surf = [t for t, o in owner.items() if o == idx]
                if reg.mesh_size and surf:
                    f = gmsh.model.mesh.field.add("Constant")
                    gmsh.model.mesh.field.setNumbers(f, "SurfacesList", surf)
                    gmsh.model.mesh.field.setNumber(f, "VIn", float(reg.mesh_size))
                    gmsh.model.mesh.field.setNumber(f, "VOut", geom.mesh_size)
                    gmsh.model.mesh.field.setNumber(f, "IncludeBoundary", 1)
                    fields.append(f)
                if reg.edge_mesh_size and surf:
                    curves = gmsh.model.getBoundary([(2, t) for t in surf], oriented=False, combined=True)
                    fd = gmsh.model.mesh.field.add("Distance")
                    gmsh.model.mesh.field.setNumbers(fd, "CurvesList", [abs(c) for _, c in curves])
                    gmsh.model.mesh.field.setNumber(fd, "Sampling", 200)
                    ft = gmsh.model.mesh.field.add("Threshold")
                    gmsh.model.mesh.field.setNumber(ft, "InField", fd)
                    gmsh.model.mesh.field.setNumber(ft, "SizeMin", float(reg.edge_mesh_size))
                    gmsh.model.mesh.field.setNumber(ft, "SizeMax", float(geom.mesh_size))
                    gmsh.model.mesh.field.setNumber(ft, "StopAtDistMax", 1)
                    gmsh.model.mesh.field.setNumber(ft, "DistMin", 0.0)
                    gmsh.model.mesh.field.setNumber(ft, "DistMax", float(reg.edge_distance or 5 * reg.edge_mesh_size))
                    fields.append(ft)
            for z in geom.refine:  # mesh-only zones (gmsh Box / Ball fields), material independent
                cx, cy = (float(v) for v in z.get("center", (0.0, 0.0)))
                size, tr = float(z["size"]), float(z.get("transition", 0.0))
                if z["shape"] == "rectangle":
                    fz = gmsh.model.mesh.field.add("Box")
                    w, h = float(z["width"]), float(z["height"])
                    for key, val in (("XMin", cx - w / 2), ("XMax", cx + w / 2), ("YMin", cy - h / 2),
                                     ("YMax", cy + h / 2), ("ZMin", -1.0), ("ZMax", 1.0)):
                        gmsh.model.mesh.field.setNumber(fz, key, val)
                else:
                    fz = gmsh.model.mesh.field.add("Ball")
                    for key, val in (("XCenter", cx), ("YCenter", cy), ("ZCenter", 0.0), ("Radius", float(z["radius"]))):
                        gmsh.model.mesh.field.setNumber(fz, key, val)
                gmsh.model.mesh.field.setNumber(fz, "VIn", size)
                gmsh.model.mesh.field.setNumber(fz, "VOut", geom.mesh_size)
                gmsh.model.mesh.field.setNumber(fz, "Thickness", tr)
                fields.append(fz)
            if fields:
                fmin = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", fields)
                gmsh.model.mesh.field.setAsBackgroundMesh(fmin)
            gmsh.model.mesh.generate(2)
            if geom.mesh_order > 1:
                gmsh.model.mesh.setOrder(geom.mesh_order)
            if msh_file:
                gmsh.write(msh_file)
        edges = comm.bcast(_curve_edges() if comm.rank == 0 else None, root=0)
        data = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    finally:
        gmsh.model.remove()
        if initialized_here:
            gmsh.finalize()
    return MeshBundle(data.mesh, data.cell_tags, data.facet_tags, geom, edges)


def mesh_arrays(bundle: MeshBundle) -> dict[str, Any]:
    """Vertices, triangles (vertex corners only) and region tags of a serial mesh, for plotting.

    For curved (order > 1) meshes the triangles use the corner nodes only, so the plot shows
    straight edges; the region map and cell count are exact.
    """
    msh = bundle.mesh
    tdim = msh.topology.dim
    ncell = msh.topology.index_map(tdim).size_local
    # Geometry dofmap: the first three nodes of each cell are its corners (any geometric order).
    tri = np.asarray(msh.geometry.dofmap)[:ncell, :3]
    xy = msh.geometry.x[:, :2]
    tags = np.zeros(ncell, np.int32)
    ct = bundle.cell_tags
    keep = ct.indices < ncell
    tags[ct.indices[keep]] = ct.values[keep]
    regs = bundle.geometry.all_regions
    return {
        "points": xy,
        "triangles": tri.astype(np.int32),
        "cell_tags": tags,
        "region_tags": np.array([r.tag for r in regs], np.int32),
        "region_names": np.array([r.name for r in regs]),
        "region_materials": np.array([r.material for r in regs]),
        **({"edge_xy": bundle.edges["xy"], "edge_curve": bundle.edges["curve"]} if bundle.edges else {}),
    }
