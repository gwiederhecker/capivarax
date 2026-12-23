"""Python API for building capivarax cross-sections: shapes in, input YAML out.

A script describes the cross-section with shape constructors and a :class:`Model`, and the model
emits exactly the declarative input that ``capivarax run`` and the browser UI read (see
:mod:`capivarax.geometry` for the YAML side).  The builder holds no physics: blocks such as
``wavelength``, ``solver`` or ``brillouin`` are passed through unchanged with :meth:`Model.set`.

Conventions (the same as the YAML input):

* lengths in um; ``x`` horizontal, ``y`` the wafer normal (up), ``z`` the propagation direction;
* a background ``domain`` (rectangle or circle) plus an ordered list of regions; where regions
  overlap, the one added *later* wins, so build from the outside in (substrate, cladding, core);
* angles in degrees, counter-clockwise.

Example (the Si3N4 guide of ``examples/si3n4_ring_air_top.yaml``)::

    from capivarax.builder import Model, rect

    m = Model("Si3N4 ring waveguide, 100 nm top cladding")
    m.domain(rect(6.0, 5.0), "Air")
    m.layer("clad", -2.5, 0.5, "SiO2")                       # full domain width
    m.add("clad_top", rect(3.0, 0.5, center=(0, 0.25)), "SiO2", mesh_size=0.04)
    m.add("core", rect(1.6, 0.8), "Si3N4", mesh_size=0.06)
    m.mesh(size=0.3)
    m.set(wavelength=1.55, solver={"num_modes": 4, "element": {"family": "N1curl", "degree": 2}})
    m.check()                    # schema, materials, regions outside the domain or hidden
    m.plot("geometry.png")       # quick look without gmsh
    m.save("si3n4.yaml")         # then: capivarax run si3n4.yaml (or m.run())
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

__all__ = [
    "Shape", "Model", "GeometryError",
    "rect", "box", "circle", "ellipse", "polygon", "trapezoid", "ridge", "hole_lattice",
]

Point = Sequence[float]


class GeometryError(ValueError):
    """A model that capivarax would reject (bad shape, unknown material, schema violation)."""


def _num(v: Any) -> float:
    v = float(v)
    if not math.isfinite(v):
        raise GeometryError(f"non-finite number {v!r}")
    return v


def _clean(v: float) -> float | int:
    """Round away binary noise (0.30000000000000004 -> 0.3) so the YAML stays readable."""
    r = float(f"{float(v):.12g}")
    return 0.0 if r == 0 else r


def _pt(p: Point) -> list[float]:
    if len(p) != 2:
        raise GeometryError(f"a point needs two coordinates (x, y), got {p!r}")
    return [_num(p[0]), _num(p[1])]


# --------------------------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    """One cross-section shape: ``spec`` is the YAML shape dict without name/material.

    Build shapes with :func:`rect`, :func:`circle`, ... rather than directly.  Shapes are
    immutable; :meth:`translate`, :meth:`rotate` and :meth:`mirror` return new shapes.
    """

    spec: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        return self.spec["shape"]

    @property
    def center(self) -> tuple[float, float]:
        if self.kind == "polygon":
            p = np.asarray(self.spec["points"], float)
            return float(p[:, 0].mean()), float(p[:, 1].mean())
        c = self.spec.get("center", [0.0, 0.0])
        return float(c[0]), float(c[1])

    # ---- geometry queries ------------------------------------------------------------------
    def vertices(self, n: int = 96) -> np.ndarray:
        """Outline as an ``(N, 2)`` array (circles and ellipses sampled with ``n`` points).

        For ``hole_lattice`` this is the outline of the first hole only; use :meth:`outlines`.
        """
        return self.outlines(n)[0]

    def outlines(self, n: int = 96) -> list[np.ndarray]:
        """Closed outlines (one per connected piece) as ``(N, 2)`` arrays."""
        s, k = self.spec, self.kind
        cx, cy = self.center
        if k == "rectangle":
            w, h = s["width"] / 2, s["height"] / 2
            return [np.array([[cx - w, cy - h], [cx + w, cy - h], [cx + w, cy + h], [cx - w, cy + h]])]
        if k in ("circle", "ellipse"):
            rx, ry = (s["radius"], s["radius"]) if k == "circle" else (s["rx"], s["ry"])
            t = np.linspace(0, 2 * np.pi, n, endpoint=False)
            return [np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t)]]
        if k == "trapezoid":
            wb, wt, h = s["bottom_width"] / 2, s["top_width"] / 2, s["height"] / 2
            return [np.array([[cx - wb, cy - h], [cx + wb, cy - h], [cx + wt, cy + h], [cx - wt, cy + h]])]
        if k == "polygon":
            return [np.asarray(s["points"], float)]
        if k == "hole_lattice":
            from .geometry import _lattice_radius, lattice_sites

            r = _lattice_radius(s)
            t = np.linspace(0, 2 * np.pi, max(n // 3, 24), endpoint=False)
            return [np.c_[x + r * np.cos(t), y + r * np.sin(t)] for x, y in lattice_sites(s)]
        raise GeometryError(f"unknown shape {k!r}")

    def bbox(self) -> tuple[float, float, float, float]:
        """``(x_min, y_min, x_max, y_max)`` in um (exact for every shape)."""
        s, k = self.spec, self.kind
        cx, cy = self.center
        if k == "circle":
            r = s["radius"]
            return cx - r, cy - r, cx + r, cy + r
        if k == "ellipse":
            return cx - s["rx"], cy - s["ry"], cx + s["rx"], cy + s["ry"]
        if k == "hole_lattice":
            from .geometry import _lattice_radius, lattice_sites

            p, r = lattice_sites(s), _lattice_radius(s)
            if len(p) == 0:
                return cx, cy, cx, cy
            return (float(p[:, 0].min() - r), float(p[:, 1].min() - r),
                    float(p[:, 0].max() + r), float(p[:, 1].max() + r))
        p = np.concatenate(self.outlines())
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())

    def contains(self, x: Any, y: Any) -> np.ndarray:
        """Boolean mask: which points ``(x, y)`` lie inside (boundary counts as inside)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        s, k = self.spec, self.kind
        cx, cy = self.center
        eps = 1e-12
        if k == "rectangle":
            return (np.abs(x - cx) <= s["width"] / 2 + eps) & (np.abs(y - cy) <= s["height"] / 2 + eps)
        if k == "circle":
            return (x - cx) ** 2 + (y - cy) ** 2 <= s["radius"] ** 2 * (1 + 1e-12)
        if k == "ellipse":
            return ((x - cx) / s["rx"]) ** 2 + ((y - cy) / s["ry"]) ** 2 <= 1 + 1e-12
        if k == "hole_lattice":
            from .geometry import _lattice_radius, lattice_sites

            r = _lattice_radius(s)
            out = np.zeros(np.broadcast(x, y).shape, bool)
            for px, py in lattice_sites(s):
                out |= (x - px) ** 2 + (y - py) ** 2 <= r * r * (1 + 1e-12)
            return out
        return _in_polygon(self.outlines()[0], x, y)

    def area(self) -> float:
        s, k = self.spec, self.kind
        if k == "rectangle":
            return s["width"] * s["height"]
        if k == "circle":
            return math.pi * s["radius"] ** 2
        if k == "ellipse":
            return math.pi * s["rx"] * s["ry"]
        if k == "hole_lattice":
            from .geometry import _lattice_radius, lattice_sites

            return len(lattice_sites(s)) * math.pi * _lattice_radius(s) ** 2
        p = self.outlines()[0]
        return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))

    # ---- transformations -------------------------------------------------------------------
    def translate(self, dx: float, dy: float) -> "Shape":
        s = copy.deepcopy(self.spec)
        if self.kind == "polygon":
            s["points"] = [[px + dx, py + dy] for px, py in s["points"]]
        else:
            cx, cy = self.center
            s["center"] = [cx + dx, cy + dy]
        return Shape(s)

    def moved_to(self, x: float, y: float) -> "Shape":
        """The same shape with its centre (polygon: vertex mean) at ``(x, y)``."""
        cx, cy = self.center
        return self.translate(x - cx, y - cy)

    def rotate(self, angle_deg: float, about: Point | None = None) -> "Shape":
        """Rotate counter-clockwise by ``angle_deg`` about ``about`` (default: the shape centre).

        Rectangles and trapezoids become polygons unless the angle keeps them axis-aligned;
        ellipses only rotate by multiples of 90 deg (the YAML ellipse has no angle; use
        :func:`polygon` with sampled points otherwise); a hole lattice only by multiples of its
        symmetry angle (60 deg hexagonal, 90 deg square).
        """
        a = float(angle_deg) % 360.0
        about = self.center if about is None else tuple(_pt(about))
        c, sn = math.cos(math.radians(a)), math.sin(math.radians(a))

        def rot(p):
            x, y = p[0] - about[0], p[1] - about[1]
            return [about[0] + c * x - sn * y, about[1] + sn * x + c * y]

        k, s = self.kind, copy.deepcopy(self.spec)
        quarter = abs(a / 90.0 - round(a / 90.0)) < 1e-12
        if k == "polygon":
            s["points"] = [rot(p) for p in s["points"]]
            return Shape(s)
        new_c = rot(self.center)
        if k == "circle":
            s["center"] = new_c
            return Shape(s)
        if k == "rectangle" and quarter:
            if round(a / 90.0) % 2:
                s["width"], s["height"] = s["height"], s["width"]
            s["center"] = new_c
            return Shape(s)
        if k == "ellipse":
            if not quarter:
                raise GeometryError("ellipses rotate only by multiples of 90 deg; sample it as a polygon")
            if round(a / 90.0) % 2:
                s["rx"], s["ry"] = s["ry"], s["rx"]
            s["center"] = new_c
            return Shape(s)
        if k == "hole_lattice":
            step = 60.0 if s.get("lattice", "hexagonal") == "hexagonal" else 90.0
            if abs(a / step - round(a / step)) > 1e-12:
                raise GeometryError(f"a {s.get('lattice', 'hexagonal')} hole lattice rotates only by "
                                    f"multiples of {step:g} deg")
            s["center"] = new_c
            return Shape(s)
        if k == "trapezoid" and abs(a) < 1e-12:
            return Shape(s)
        # rectangle / trapezoid at a general angle -> polygon
        return Shape({"shape": "polygon", "points": [rot(p) for p in self.outlines()[0].tolist()]})

    def mirror(self, axis: str = "x", at: float = 0.0) -> "Shape":
        """Mirror image across the line ``x = at`` (``axis="x"``) or ``y = at`` (``axis="y"``)."""
        if axis not in ("x", "y"):
            raise GeometryError("mirror axis must be 'x' or 'y'")
        i = 0 if axis == "x" else 1
        s = copy.deepcopy(self.spec)
        if self.kind == "polygon":
            pts = [list(p) for p in s["points"]]
            for p in pts:
                p[i] = 2 * at - p[i]
            s["points"] = pts[::-1]  # keep the orientation counter-clockwise
            return Shape(s)
        c = list(self.center)
        c[i] = 2 * at - c[i]
        s["center"] = c
        if self.kind == "trapezoid" and axis == "y":
            s["top_width"], s["bottom_width"] = s["bottom_width"], s["top_width"]
        return Shape(s)

    def __repr__(self) -> str:
        return f"Shape({_flow(self.spec)})"


def _in_polygon(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Even-odd ray casting, plus points within 1e-12 of an edge counted as inside."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    inside = np.zeros(x.shape, bool)
    on_edge = np.zeros(x.shape, bool)
    n = len(poly)
    scale = max(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]), 1e-30)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (x < xi)
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        if L2 > 0:
            t = np.clip(((x - x1) * dx + (y - y1) * dy) / L2, 0, 1)
            on_edge |= np.hypot(x - (x1 + t * dx), y - (y1 + t * dy)) <= 1e-12 * scale
    return inside | on_edge


def _positive(name: str, v: Any) -> float:
    v = _num(v)
    if v <= 0:
        raise GeometryError(f"{name} must be > 0, got {v:g}")
    return v


def rect(width: float, height: float, center: Point = (0.0, 0.0)) -> Shape:
    """Axis-aligned rectangle ``width`` x ``height`` (um) centred at ``center``."""
    return Shape({"shape": "rectangle", "center": _pt(center),
                  "width": _positive("width", width), "height": _positive("height", height)})


def box(x0: float, y0: float, x1: float, y1: float) -> Shape:
    """Axis-aligned rectangle from two opposite corners ``(x0, y0)``, ``(x1, y1)`` (um)."""
    xa, xb = sorted((_num(x0), _num(x1)))
    ya, yb = sorted((_num(y0), _num(y1)))
    return rect(xb - xa, yb - ya, ((xa + xb) / 2, (ya + yb) / 2))


def circle(radius: float, center: Point = (0.0, 0.0)) -> Shape:
    """Disk of ``radius`` (um)."""
    return Shape({"shape": "circle", "center": _pt(center), "radius": _positive("radius", radius)})


def ellipse(rx: float, ry: float, center: Point = (0.0, 0.0)) -> Shape:
    """Axis-aligned ellipse with semi-axes ``rx`` (along x) and ``ry`` (along y), um."""
    return Shape({"shape": "ellipse", "center": _pt(center), "rx": _positive("rx", rx), "ry": _positive("ry", ry)})


def polygon(points: Iterable[Point]) -> Shape:
    """Simple polygon through ``points`` (um), closed automatically; at least 3 distinct vertices."""
    pts = [_pt(p) for p in points]
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise GeometryError("a polygon needs at least 3 vertices")
    p = np.asarray(pts)
    a = 0.5 * (np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    if abs(a) < 1e-14 * max(np.ptp(p) ** 2, 1e-30):
        raise GeometryError("polygon has zero area")
    if a < 0:  # store counter-clockwise
        pts = pts[::-1]
    return Shape({"shape": "polygon", "points": pts})


def trapezoid(bottom_width: float, top_width: float, height: float, center: Point = (0.0, 0.0)) -> Shape:
    """Trapezoid with horizontal bottom and top edges, symmetric about ``x = center[0]``.

    ``center`` is the midpoint of the bounding box (half way up), as in the YAML ``trapezoid``.
    """
    bw, tw = _num(bottom_width), _num(top_width)
    if bw < 0 or tw < 0 or max(bw, tw) == 0:
        raise GeometryError("trapezoid widths must be >= 0 and not both zero")
    return Shape({"shape": "trapezoid", "center": _pt(center), "bottom_width": bw, "top_width": tw,
                  "height": _positive("height", height)})


def ridge(width: float, height: float, sidewall_deg: float = 90.0, *, base_y: float = 0.0, x: float = 0.0,
          width_at: str = "top") -> Shape:
    """Etched ridge standing on ``y = base_y``: a trapezoid with walls at ``sidewall_deg``.

    ``sidewall_deg`` is the angle between the wall and the substrate (90 = vertical walls,
    < 90 = the ridge widens towards the bottom).  ``width`` is the top width by default
    (``width_at="bottom"`` for the bottom width), as fabrication specs usually quote.
    """
    h = _positive("height", height)
    ang = _num(sidewall_deg)
    if not 0 < ang <= 90:
        raise GeometryError("sidewall_deg must be in (0, 90]")
    spread = 0.0 if ang == 90 else 2 * h / math.tan(math.radians(ang))
    w = _positive("width", width)
    if width_at == "top":
        top, bottom = w, w + spread
    elif width_at == "bottom":
        top, bottom = w - spread, w
        if top < 0:
            raise GeometryError("sidewalls meet below the top: increase width or sidewall_deg")
    else:
        raise GeometryError("width_at must be 'top' or 'bottom'")
    return trapezoid(bottom, top, h, (x, base_y + h / 2))


def hole_lattice(pitch: float, *, radius: float | None = None, diameter: float | None = None, rings: int,
                 lattice: str = "hexagonal", missing: int = 1, center: Point = (0.0, 0.0)) -> Shape:
    """Circles of one radius on a hexagonal or square lattice (e.g. the holes of a PCF).

    Rings ``missing .. rings`` are kept (ring k has 6k sites hexagonal, 8k square);
    ``missing=1`` leaves the central site out (solid-core PCF), ``missing=2`` a 7-cell core.
    """
    if (radius is None) == (diameter is None):
        raise GeometryError("give exactly one of radius or diameter")
    if lattice not in ("hexagonal", "square"):
        raise GeometryError("lattice must be 'hexagonal' or 'square'")
    s = {"shape": "hole_lattice", "center": _pt(center), "lattice": lattice,
         "pitch": _positive("pitch", pitch), "rings": int(rings), "missing": int(missing)}
    if radius is not None:
        s["radius"] = _positive("radius", radius)
    else:
        s["diameter"] = _positive("diameter", diameter)
    if s["rings"] < 0 or s["missing"] < 0:
        raise GeometryError("rings and missing must be >= 0")
    if s["rings"] < s["missing"]:
        raise GeometryError("hole_lattice has no holes (rings < missing)")
    r = s.get("radius", s.get("diameter", 0) / 2)
    if 2 * r >= s["pitch"]:
        raise GeometryError("holes touch or overlap: diameter must be < pitch")
    return Shape(s)


_SHAPE_KEYS = {
    "rectangle": ("center", "width", "height"),
    "circle": ("center", "radius"),
    "ellipse": ("center", "rx", "ry"),
    "polygon": ("points",),
    "trapezoid": ("center", "bottom_width", "top_width", "height"),
    "hole_lattice": ("center", "lattice", "pitch", "radius", "diameter", "rings", "missing"),
}
_REGION_KEYS = ("name", "material", "orientation", "mesh_size", "edge_mesh_size", "edge_distance")


def shape_from_dict(d: dict[str, Any]) -> Shape:
    """Shape from a YAML region dict (extra region keys such as name or material are ignored)."""
    k = d.get("shape")
    if k not in _SHAPE_KEYS:
        raise GeometryError(f"unknown shape {k!r}; one of {sorted(_SHAPE_KEYS)}")
    s = {"shape": k}
    for key in _SHAPE_KEYS[k]:
        if key in d:
            s[key] = d[key]
    s.setdefault("center", [0.0, 0.0]) if k != "polygon" else None
    if k == "rectangle":
        return rect(s["width"], s["height"], s["center"])
    if k == "circle":
        return circle(s["radius"], s["center"])
    if k == "ellipse":
        return ellipse(s["rx"], s["ry"], s["center"])
    if k == "polygon":
        return Shape({"shape": "polygon", "points": [_pt(p) for p in s["points"]]})  # keep order as given
    if k == "trapezoid":
        return trapezoid(s["bottom_width"], s["top_width"], s["height"], s["center"])
    return hole_lattice(s["pitch"], radius=s.get("radius"), diameter=s.get("diameter"), rings=s["rings"],
                        lattice=s.get("lattice", "hexagonal"), missing=s.get("missing", 1), center=s["center"])


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------


@dataclass
class RegionSpec:
    name: str
    shape: Shape
    material: str
    orientation: Any = None
    mesh_size: float | None = None
    edge_mesh_size: float | None = None
    edge_distance: float | None = None

    def to_dict(self, domain: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {} if domain and self.name == "domain" else {"name": self.name}
        d.update(_clean_tree(self.shape.spec))
        d["material"] = self.material
        for k in ("orientation", "mesh_size", "edge_mesh_size", "edge_distance"):
            v = getattr(self, k)
            if v is not None:
                d[k] = _clean_tree(v)
        return d


_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_GEOMETRY_ONLY = ("domain", "regions", "mesh", "symmetry", "twist", "pml", "coordinates", "clip")


class Model:
    """A capivarax input under construction: geometry from shapes, other blocks passed through.

    Methods that change the model return the model, so calls can be chained.
    """

    def __init__(self, name: str = "capivarax model", physics: str | None = None, **blocks: Any):
        self.name = str(name)
        self._domain: RegionSpec | None = None
        self._regions: list[RegionSpec] = []
        self._geo: dict[str, Any] = {}  # mesh, symmetry, twist, pml, coordinates
        self._blocks: dict[str, Any] = {}
        if physics is not None:
            self._blocks["physics"] = physics
        self.set(**blocks)
        self.path: str | None = None  # where save() last wrote the YAML

    # ---- geometry ----------------------------------------------------------------------------
    def domain(self, shape: Shape, material: str, *, name: str = "domain", orientation: Any = None,
               mesh_size: float | None = None) -> "Model":
        """Set the background: a rectangle or circle filled with ``material``.

        Its outer edge carries the boundary conditions (``solver.boundary``) and, if set, the PML.
        """
        if shape.kind not in ("rectangle", "circle"):
            raise GeometryError("the domain must be a rectangle or a circle")
        self._check_name(name, replacing=self._domain.name if self._domain else None)
        self._domain = RegionSpec(name, shape, str(material), orientation,
                                  None if mesh_size is None else _positive("mesh_size", mesh_size))
        return self

    def add(self, name: str, shape: Shape, material: str, *, orientation: Any = None, mesh_size: float | None = None,
            edge_mesh_size: float | None = None, edge_distance: float | None = None) -> "Model":
        """Append a region; it overrides every earlier region (and the domain) where they overlap.

        ``orientation``: crystal orientation spec (named cut such as ``"x-cut-y-prop"``, or a dict,
        see ``docs/conventions.md``).  ``mesh_size``: max element size inside (um);
        ``edge_mesh_size``/``edge_distance``: finer elements along its boundary, graded to the
        global size over ``edge_distance``.
        """
        if not isinstance(shape, Shape):
            raise GeometryError(f"region {name!r}: expected a Shape (rect(...), circle(...), ...)")
        self._check_name(name)
        kw = {}
        for k, v in (("mesh_size", mesh_size), ("edge_mesh_size", edge_mesh_size), ("edge_distance", edge_distance)):
            kw[k] = None if v is None else _positive(k, v)
        self._regions.append(RegionSpec(str(name), shape, str(material), orientation, **kw))
        return self

    def layer(self, name: str, y0: float, y1: float, material: str, **region_kw: Any) -> "Model":
        """A horizontal layer ``y0 <= y <= y1`` across the full width of a rectangular domain."""
        x0, _, x1, _ = self._domain_box("layer")
        return self.add(name, box(x0, y0, x1, y1), material, **region_kw)

    def layers(self, stack: Sequence[tuple[str, float, str]], *, start: float, **region_kw: Any) -> "Model":
        """A stack of full-width layers going up from ``y = start``: ``[(name, thickness, material), ...]``."""
        y = _num(start)
        for name, t, mat in stack:
            t = _positive(f"layer {name!r} thickness", t)
            self.layer(name, y, y + t, mat, **region_kw)
            y += t
        return self

    def ring(self, name: str, inner_radius: float, outer_radius: float, material: str, *,
             center: Point = (0.0, 0.0), fill: str | None = None, fill_name: str | None = None,
             **region_kw: Any) -> "Model":
        """An annulus (e.g. a capillary wall): two regions, the disk ``name`` of ``material`` and,
        on top of it, the inner disk ``fill_name`` (default ``name + "_inside"``) of ``fill``
        (default: whatever material is at ``center`` before the ring is added).

        ``region_kw`` (mesh_size, edge_mesh_size, ...) apply to the wall region.
        """
        ri, ro = _positive("inner_radius", inner_radius), _positive("outer_radius", outer_radius)
        if ri >= ro:
            raise GeometryError("inner_radius must be < outer_radius")
        c = _pt(center)
        if fill is None:
            fill = self.material_at(*c)
        self.add(name, circle(ro, c), material, **region_kw)
        return self.add(fill_name or f"{name}_inside", circle(ri, c), fill)

    def remove(self, name: str) -> "Model":
        n = len(self._regions)
        self._regions = [r for r in self._regions if r.name != name]
        if len(self._regions) == n:
            raise KeyError(f"no region named {name!r}")
        return self

    def region(self, name: str) -> RegionSpec:
        for r in self.regions:
            if r.name == name:
                return r
        raise KeyError(f"no region named {name!r}; regions: {[r.name for r in self.regions]}")

    @property
    def regions(self) -> list[RegionSpec]:
        """Domain first, then regions in the order they were added (later wins)."""
        return ([self._domain] if self._domain else []) + list(self._regions)

    def mesh(self, size: float | None = None, order: int | None = None, algorithm: int | None = None) -> "Model":
        """Global mesh controls: max element ``size`` (um), geometric ``order`` (2 = curved cells)."""
        m = dict(self._geo.get("mesh", {}))
        if size is not None:
            m["size"] = _positive("mesh size", size)
        if order is not None:
            if int(order) not in (1, 2, 3):
                raise GeometryError("mesh order must be 1, 2 or 3")
            m["order"] = int(order)
        if algorithm is not None:
            m["algorithm"] = int(algorithm)
        self._geo["mesh"] = m
        return self

    def refine(self, name: str, mesh_size: float | None = None, edge_mesh_size: float | None = None,
               edge_distance: float | None = None, clear: bool = False) -> "Model":
        """Change the mesh controls of an existing region (or the domain): ``mesh_size`` (max element
        size inside, um), ``edge_mesh_size`` / ``edge_distance`` (finer along its boundary, graded to
        the global size).  ``clear=True`` first removes the region's own controls."""
        r = self.region(name)
        if clear:
            r.mesh_size = r.edge_mesh_size = r.edge_distance = None
        for k, v in (("mesh_size", mesh_size), ("edge_mesh_size", edge_mesh_size), ("edge_distance", edge_distance)):
            if v is not None:
                if k != "mesh_size" and r is self._domain:
                    raise GeometryError(f"the domain takes mesh_size only, not {k}")
                setattr(r, k, _positive(k, v))
        return self

    def mesh_zone(self, shape: Shape, size: float, transition: float = 0.0, name: str | None = None) -> "Model":
        """Mesh-only refinement zone (``geometry.mesh.refine``): element ``size`` (um) inside a
        rectangle or circle whatever the materials there, graded to the global size over
        ``transition`` (um).  Use it for the gap of a coupler, the evanescent tail of a mode or a
        slot, where adding a region would need one material."""
        if shape.kind not in ("rectangle", "circle"):
            raise GeometryError("mesh_zone: use rect(...)/box(...) or circle(...)")
        z: dict[str, Any] = {**_clean_tree(shape.spec), "size": _positive("size", size)}
        if transition:
            z["transition"] = _positive("transition", transition)
        if name is not None:
            z["name"] = str(name)
        m = dict(self._geo.get("mesh", {}))
        m["refine"] = list(m.get("refine", [])) + [z]
        self._geo["mesh"] = m
        return self

    def scale_mesh(self, factor: float) -> "Model":
        """Multiply every element size (global ``mesh.size``, each region's ``mesh_size`` and
        ``edge_mesh_size``) by ``factor``: < 1 refines.  ``edge_distance`` is kept.  For mesh
        convergence studies (:func:`capivarax.api.mesh_convergence`); use ``copy()`` first to keep
        the original."""
        f = _positive("factor", factor)
        m = dict(self._geo.get("mesh", {}))
        m["size"] = _clean(float(m.get("size", 0.1)) * f)
        if m.get("refine"):
            m["refine"] = [{**z, "size": _clean(float(z["size"]) * f)} for z in m["refine"]]
        self._geo["mesh"] = m
        for r in self.regions:
            for k in ("mesh_size", "edge_mesh_size"):
                v = getattr(r, k)
                if v is not None:
                    setattr(r, k, _clean(float(v) * f))
        return self

    def mesh_controls(self) -> dict[str, dict[str, Any]]:
        """Global and per-region mesh controls as given (None = global size applies)."""
        out: dict[str, dict[str, Any]] = {"global": dict(self._geo.get("mesh", {}))}
        for r in self.regions:
            out[r.name] = {"mesh_size": r.mesh_size, "edge_mesh_size": r.edge_mesh_size,
                           "edge_distance": r.edge_distance}
        return out

    def symmetry(self, x: str | None = None, y: str | None = None) -> "Model":
        """Solve half/quarter of a mirror-symmetric section: ``"pec"`` or ``"pmc"`` wall on the plane
        through the domain centre normal to x and/or y (quasi-TE fundamental: ``x="pec"``)."""
        sym = {}
        for axis, v in (("x", x), ("y", y)):
            if v is not None:
                v = str(v).lower()
                if v not in ("pec", "pmc"):
                    raise GeometryError(f"symmetry {axis}: 'pec' or 'pmc', got {v!r}")
                sym[axis] = v
        if sym:
            self._geo["symmetry"] = sym
        else:
            self._geo.pop("symmetry", None)
        return self

    def pml(self, thickness: float, **options: Any) -> "Model":
        """Perfectly matched layer of ``thickness`` (um) inside the domain edge.

        Options as in the YAML: ``shape`` ("rectangular"/"circular"), ``order``, ``reflection``,
        ``sides`` (rectangular), ``n_background``, ...
        """
        self._geo["pml"] = {"thickness": _positive("pml thickness", thickness), **options}
        return self

    def twist(self, **rate: float) -> "Model":
        """Helical twist; one of ``rate`` (rad/um), ``rate_per_mm``, ``period`` (um), ``period_mm``;
        optional ``center``.  Isotropic materials only, no symmetry."""
        keys = {"rate", "rate_per_mm", "period", "period_mm"}
        if len(keys & set(rate)) != 1 or set(rate) - keys - {"center"}:
            raise GeometryError("twist: give exactly one of rate, rate_per_mm, period, period_mm (and optionally center)")
        self._geo["twist"] = dict(rate)
        return self

    def cylindrical(self, axis: float = 0.0, reference_radius: float | None = None,
                    tensor_frame: str | None = None) -> "Model":
        """Axisymmetric resonator: mesh x is the radius from the rotation axis at ``x = axis``."""
        c: dict[str, Any] = {"system": "cylindrical", "axis": _num(axis)}
        if reference_radius is not None:
            c["reference_radius"] = _positive("reference_radius", reference_radius)
        if tensor_frame is not None:
            c["tensor_frame"] = tensor_frame
        self._geo["coordinates"] = c
        return self

    # ---- non-geometry blocks -----------------------------------------------------------------
    def set(self, **blocks: Any) -> "Model":
        """Set top-level input blocks verbatim: ``wavelength``, ``solver``, ``output``, ``materials``,
        ``physics``, ``dispersion``, ``wavenumber``, ``acoustic_solver``, ``brillouin``, ...
        ``None`` removes a block.  Geometry goes through the geometry methods instead."""
        for k, v in blocks.items():
            if k in ("geometry", "name"):
                raise GeometryError(f"use the geometry methods / Model(name=...) instead of set({k}=...)")
            if v is None:
                self._blocks.pop(k, None)
            else:
                self._blocks[k] = copy.deepcopy(v)
        return self

    def define_material(self, name: str, spec: dict[str, Any]) -> "Model":
        """Add an inline material under ``materials.define`` (e.g. ``{"optical": {"type": "isotropic", "n": 1.45}}``)."""
        mats = self._blocks.setdefault("materials", {})
        mats.setdefault("define", {})[str(name)] = copy.deepcopy(spec)
        return self

    # ---- queries -----------------------------------------------------------------------------
    def material_at(self, x: float, y: float) -> str:
        """Material at a point (the last region containing it, else the domain)."""
        return self.region_at(x, y).material

    def region_at(self, x: float, y: float) -> RegionSpec:
        for r in reversed(self.regions):
            if bool(r.shape.contains(x, y)):
                return r
        if self._domain is None:
            raise GeometryError("no domain set")
        raise GeometryError(f"point ({x:g}, {y:g}) is outside the domain")

    def materials_used(self) -> list[str]:
        return list(dict.fromkeys(r.material for r in self.regions))

    # ---- output ------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """The input as a plain dict (what ``capivarax run`` reads)."""
        if self._domain is None:
            raise GeometryError("call domain(...) before exporting")
        geo: dict[str, Any] = {}
        if "coordinates" in self._geo:
            geo["coordinates"] = copy.deepcopy(self._geo["coordinates"])
        dom = self._domain.to_dict()
        if self._domain.name == "domain":
            dom.pop("name")
        geo["domain"] = dom
        if self._regions:
            geo["regions"] = [r.to_dict() for r in self._regions]
        for k in ("symmetry", "twist", "pml", "mesh"):
            if self._geo.get(k):
                geo[k] = _clean_tree(copy.deepcopy(self._geo[k]))
        out: dict[str, Any] = {"name": self.name}
        if "physics" in self._blocks:
            out["physics"] = self._blocks["physics"]
        if "materials" in self._blocks:
            out["materials"] = copy.deepcopy(self._blocks["materials"])
        out["geometry"] = geo
        for k, v in self._blocks.items():
            if k not in ("physics", "materials"):
                out[k] = copy.deepcopy(v)
        return out

    def to_yaml(self, header: str | None = None) -> str:
        """YAML text in the style of ``examples/``: one flow-style line per region."""
        return dump_yaml(self.to_dict(), header=header)

    def save(self, path: str, header: str | None = None, check: bool = True) -> str:
        """Write the YAML input to ``path`` (after :meth:`check` unless ``check=False``).

        ``output.directory`` in the YAML is relative to the YAML file's folder.
        """
        if check:
            self.check()
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_yaml(header=header))
        self.path = os.path.abspath(path)
        return self.path

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "Model":
        """Model from an input dict (e.g. one of ``examples/``), to modify it in Python."""
        cfg = copy.deepcopy(cfg)
        geo = cfg.pop("geometry", None) or {}
        m = cls(cfg.pop("name", "capivarax model"))
        dom = geo.get("domain")
        if dom is None:
            raise GeometryError("input has no geometry.domain")
        m.domain(shape_from_dict(dom), dom["material"], name=dom.get("name", "domain"),
                 orientation=dom.get("orientation"), mesh_size=dom.get("mesh_size"))
        for i, r in enumerate(geo.get("regions", []) or []):
            m.add(r.get("name", f"region{i + 1}"), shape_from_dict(r), r["material"], orientation=r.get("orientation"),
                  mesh_size=r.get("mesh_size"), edge_mesh_size=r.get("edge_mesh_size"),
                  edge_distance=r.get("edge_distance"))
        for k in ("mesh", "symmetry", "twist", "pml", "coordinates"):
            if geo.get(k) is not None:
                m._geo[k] = copy.deepcopy(geo[k])
        extra = set(geo) - set(_GEOMETRY_ONLY)
        if extra:
            raise GeometryError(f"unknown geometry keys {sorted(extra)}")
        m._blocks.update(cfg)
        return m

    @classmethod
    def from_yaml(cls, path: str) -> "Model":
        with open(path, encoding="utf-8") as fh:
            txt = fh.read()
        m = cls.from_dict(json.loads(txt) if path.endswith(".json") else yaml.safe_load(txt))
        m.path = os.path.abspath(path)
        return m

    def copy(self) -> "Model":
        return copy.deepcopy(self)

    # ---- checks ------------------------------------------------------------------------------
    def check(self, materials: bool = True, raise_on_warning: bool = False) -> list[str]:
        """Validate without meshing; raise :class:`GeometryError` on errors, return warnings.

        Errors: JSON-schema violations, duplicate names, unknown materials (``materials=True``),
        a region entirely outside the domain, a rectangular PML on a circular domain.
        Warnings: no wavelength/wavenumber yet (geometry only), a region partly outside the
        domain (cut off), a region completely covered by later regions (it would get no cells),
        a PML thicker than half the domain, a region that breaks a requested mirror symmetry.
        """
        cfg = self.to_dict()
        errors, warnings = [], []
        try:
            import jsonschema
        except ImportError:  # pragma: no cover - optional dependency
            jsonschema = None
        schema = _schema()
        if not any(k in cfg for k in ("wavelength", "wavenumber", "azimuthal_order")):
            warnings.append("geometry only: set wavelength (optics, brillouin, chi2) or physics='acoustic' with "
                            "wavenumber before running")
            schema = {k: v for k, v in schema.items() if k != "anyOf"}
        if jsonschema is not None:
            v = jsonschema.Draft202012Validator(schema)
            for e in sorted(v.iter_errors(cfg), key=lambda e: list(e.path)):
                e = jsonschema.exceptions.best_match([e])
                where = "/".join(map(str, e.path)) or "(top)"
                msg = e.message if len(e.message) < 300 else e.message[:300] + " ..."
                if not e.path and e.validator == "anyOf":
                    msg = "needs wavelength, or physics: acoustic with wavenumber or azimuthal_order"
                errors.append(f"schema: {where}: {msg}")
        dom = self._domain
        dx0, dy0, dx1, dy1 = dom.shape.bbox()
        span = max(dx1 - dx0, dy1 - dy0)
        for r in self._regions:
            x0, y0, x1, y1 = r.shape.bbox()
            if x1 < dx0 or x0 > dx1 or y1 < dy0 or y0 > dy1:
                errors.append(f"region {r.name!r} lies entirely outside the domain")
                continue
            pts = _sample(r.shape, 400)
            outside = ~dom.shape.contains(pts[:, 0], pts[:, 1])
            if outside.any():
                warnings.append(f"region {r.name!r} extends beyond the domain and is cut off there")
        for i, r in enumerate(self._regions):
            later = self._regions[i + 1:]
            if not later:
                continue
            pts = _sample(r.shape, 400)
            pts = pts[dom.shape.contains(pts[:, 0], pts[:, 1])]
            if len(pts) == 0:
                continue
            covered = np.zeros(len(pts), bool)
            for q in later:
                covered |= q.shape.contains(pts[:, 0], pts[:, 1])
            if covered.all():
                warnings.append(f"region {r.name!r} is completely covered by later regions and gets no cells "
                                "(regions added later win; add it after the ones that cover it)")
        pml = self._geo.get("pml")
        if pml:
            pshape = str(pml.get("shape", "rectangular")).lower()
            if pshape == "rectangular" and dom.shape.kind != "rectangle":
                errors.append("a rectangular PML needs a rectangular domain (use pml(..., shape='circular'))")
            if 2 * float(pml["thickness"]) >= 0.5 * span:
                warnings.append("the PML takes up more than half the domain")
        sym = self._geo.get("symmetry")
        if sym and self._geo.get("twist"):
            errors.append("symmetry cannot be combined with twist")
        if sym:
            cx, cy = dom.shape.center
            for axis in sym:
                for r in self._regions:
                    m = r.shape.mirror(axis, cx if axis == "x" else cy)
                    if not _same_shape(m, r.shape):
                        warnings.append(f"symmetry {axis}: region {r.name!r} is not mirror symmetric about "
                                        f"{axis} = {cx if axis == 'x' else cy:g}")
        if materials:
            missing = self._missing_materials()
            if missing:
                errors.append(f"unknown materials {missing}; define them with define_material() or pick from "
                              "`capivarax materials`")
        if errors:
            raise GeometryError("; ".join(errors))
        if raise_on_warning and warnings:
            raise GeometryError("; ".join(warnings))
        return warnings

    def _missing_materials(self) -> list[str]:
        from .materials import load_library

        mcfg = self._blocks.get("materials", {}) or {}
        base = os.path.dirname(self.path) if self.path else os.getcwd()
        try:
            lib = load_library(mcfg.get("library", ["builtin"]), base_dir=base)
        except Exception as exc:  # unreadable library file: report, don't crash the check
            return [f"(library could not be loaded: {exc})"]
        defined = set((mcfg.get("define") or {}).keys())
        return [m for m in self.materials_used() if m not in lib and m not in defined]

    # ---- previews ----------------------------------------------------------------------------
    def plot(self, path: str | None = None, ax: Any = None, labels: bool = True, show_symmetry: bool = True):
        """Draw the regions (painter's order: later on top) with matplotlib; no gmsh needed.

        Saves a PNG when ``path`` is given; returns the matplotlib axes.
        """
        import matplotlib

        if ax is None and path is not None:
            matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch, PathPatch
        from matplotlib.path import Path as MPath

        if ax is None:
            x0, y0, x1, y1 = self._domain.shape.bbox()
            aspect = (y1 - y0) / max(x1 - x0, 1e-12)
            fig, ax = plt.subplots(figsize=(7, max(2.5, min(9, 7 * aspect)) + 0.6))
        mats = self.materials_used()
        cmap = plt.get_cmap("tab10" if len(mats) <= 10 else "tab20")
        color = {m: cmap(i % cmap.N) for i, m in enumerate(mats)}
        for z, r in enumerate(self.regions):
            for poly in r.shape.outlines(180):
                path_ = MPath(np.vstack([poly, poly[:1]]), closed=True)
                ax.add_patch(PathPatch(path_, facecolor=color[r.material], edgecolor="k", lw=0.6,
                                       alpha=0.85, zorder=z))
            if labels and r is not self._domain:
                cx, cy = self._label_point(r)
                ax.annotate(r.name, (cx, cy), ha="center", va="center", fontsize=7, zorder=1000,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        x0, y0, x1, y1 = self._domain.shape.bbox()
        pml = self._geo.get("pml")
        if pml:
            t = float(pml["thickness"])
            if str(pml.get("shape", "rectangular")).lower() == "circular":
                rr = (x1 - x0) / 2 - t if self._domain.shape.kind == "circle" else min(x1 - x0, y1 - y0) / 2 - t
                tt = np.linspace(0, 2 * np.pi, 200)
                cx, cy = self._domain.shape.center
                ax.plot(cx + rr * np.cos(tt), cy + rr * np.sin(tt), "k--", lw=0.8, zorder=999)
            else:
                sides = pml.get("sides", ["left", "right", "bottom", "top"])
                ix0, iy0 = x0 + t * ("left" in sides), y0 + t * ("bottom" in sides)
                ix1, iy1 = x1 - t * ("right" in sides), y1 - t * ("top" in sides)
                ax.plot([ix0, ix1, ix1, ix0, ix0], [iy0, iy0, iy1, iy1, iy0], "k--", lw=0.8, zorder=999)
        sym = self._geo.get("symmetry") or {}
        if show_symmetry and sym:
            cx, cy = self._domain.shape.center
            if "x" in sym:
                ax.axvline(cx, color="r", lw=1, zorder=999)
                ax.axvspan(x0, cx, color="grey", alpha=0.35, zorder=998)
            if "y" in sym:
                ax.axhline(cy, color="r", lw=1, zorder=999)
                ax.axhspan(y0, cy, color="grey", alpha=0.35, zorder=998)
        for z in (self._geo.get("mesh") or {}).get("refine", []) or []:  # mesh-only zones: dotted
            for o in shape_from_dict(z).outlines():
                ax.plot(*np.vstack([o, o[:1]]).T, color="m", ls=":", lw=1.0, zorder=999)
        pad = 0.02 * max(x1 - x0, y1 - y0)
        ax.set_xlim(x0 - pad, x1 + pad)
        ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_aspect("equal")
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")
        ax.set_title(self.name, fontsize=9)
        ax.legend(handles=[Patch(color=color[m], label=m) for m in mats], fontsize=7, loc="upper right",
                  framealpha=0.8).set_zorder(1001)
        if path is not None:
            ax.figure.tight_layout()
            ax.figure.savefig(path, dpi=150)
        return ax

    def _label_point(self, r: RegionSpec) -> tuple[float, float]:
        """A point where region ``r`` is visible (not covered by later regions), near its centre."""
        c = np.asarray(r.shape.center)
        if r.shape.kind == "hole_lattice":
            c = r.shape.outlines()[0].mean(axis=0)
        pts = np.vstack([c, _sample(r.shape, 900)])
        later = self._regions[self._regions.index(r) + 1:]
        vis = np.ones(len(pts), bool)
        for q in later:
            vis &= ~q.shape.contains(pts[:, 0], pts[:, 1])
        vis &= r.shape.contains(pts[:, 0], pts[:, 1])
        if not vis.any():
            return float(c[0]), float(c[1])
        p = pts[vis]
        k = int(np.argmin(np.hypot(*(p - c).T)))
        return float(p[k, 0]), float(p[k, 1])

    def build_mesh(self, msh_file: str | None = None, verbose: bool = False):
        """Mesh with gmsh exactly as ``capivarax run`` would (symmetry applied); a
        :class:`capivarax.geometry.MeshBundle`.  Needs gmsh and DOLFINx."""
        from .geometry import Geometry, build_mesh
        from .symmetry import apply_symmetry

        cfg, _ = apply_symmetry(self.to_dict())
        return build_mesh(Geometry.from_dict(cfg["geometry"]), msh_file=msh_file, verbose=verbose)

    def mesh_arrays(self) -> dict[str, np.ndarray]:
        """``points``, ``triangles``, ``cell_tags`` and region tables of the mesh (as ``capivarax mesh``)."""
        from .geometry import mesh_arrays

        return mesh_arrays(self.build_mesh())

    def mesh_summary(self) -> dict[str, Any]:
        """Triangle count overall and per region, and the smallest/largest element size (um)."""
        a = self.mesh_arrays()
        p, t = a["points"], a["triangles"]
        e = np.linalg.norm(p[t] - p[np.roll(t, -1, axis=1)], axis=2).max(axis=1)
        per = {str(n): int((a["cell_tags"] == tag).sum()) for n, tag in zip(a["region_names"], a["region_tags"])}
        return {"triangles": int(len(t)), "vertices": int(len(p)), "per_region": per,
                "h_min": float(e.min()), "h_max": float(e.max())}

    def plot_mesh(self, path: str | None = None, ax: Any = None, color_by: str | None = "region", **kw):
        """Build the mesh (as ``capivarax run`` would) and draw it: triangles coloured by region,
        element size (``"size"``) or quality (``"quality"``).  Returns the matplotlib axes."""
        from .api import MeshData

        return MeshData.from_bundle(self.build_mesh()).plot(ax=ax, color_by=color_by, path=path, **kw)

    def optical(self, base_dir: str | None = None):
        """Live optical simulation of this model (:class:`capivarax.api.OpticalSimulation`): solve,
        modes, fields, FEM matrices and dofs from Python, without writing files."""
        from .api import OpticalSimulation

        return OpticalSimulation(self, base_dir)

    def acoustic(self, base_dir: str | None = None, settings: dict[str, Any] | None = None):
        """Live elastic simulation (:class:`capivarax.api.AcousticSimulation`); settings from
        ``solver`` when ``physics`` is ``acoustic``, else from ``acoustic_solver``."""
        from .api import AcousticSimulation

        return AcousticSimulation(self, base_dir, settings=settings)

    def brillouin(self, base_dir: str | None = None, acoustic_settings: dict[str, Any] | None = None):
        """Optics and acoustics on one mesh with the Brillouin coupling (:class:`capivarax.api.BrillouinSimulation`)."""
        from .api import BrillouinSimulation

        return BrillouinSimulation(self, base_dir, acoustic_settings)

    def chi2(self, base_dir: str | None = None):
        """SHG, SFG, DFG and SPDC overlaps between the modes of this guide (:class:`capivarax.api.Chi2Simulation`)."""
        from .api import Chi2Simulation

        return Chi2Simulation(self, base_dir)

    def simulation(self, base_dir: str | None = None):
        """The live simulation matching ``physics`` (optical, acoustic, brillouin or chi2)."""
        from .api import load

        return load(self, base_dir)

    def run(self, path: str | None = None, write: bool = True, verbose: bool = True) -> dict[str, Any]:
        """Save the YAML (to ``path``, the last saved path, or ``<name>.yaml``) and solve it with
        :func:`capivarax.runner.run`; returns the results dict (also written as results.json)."""
        from .runner import run

        path = path or self.path or (_slug(self.name) + ".yaml")
        self.save(path)
        return run(path, write=write, verbose=verbose)

    # ---- helpers -----------------------------------------------------------------------------
    def _check_name(self, name: str, replacing: str | None = None) -> None:
        if not _NAME_RE.match(str(name)):
            raise GeometryError(f"region name {name!r}: use letters, digits, _ . - (start with a letter)")
        taken = {r.name for r in self.regions} - ({replacing} if replacing else set())
        if name in taken:
            raise GeometryError(f"region name {name!r} is already used")

    def _domain_box(self, what: str) -> tuple[float, float, float, float]:
        if self._domain is None:
            raise GeometryError(f"call domain(...) before {what}(...)")
        if self._domain.shape.kind != "rectangle":
            raise GeometryError(f"{what}(...) needs a rectangular domain")
        return self._domain.shape.bbox()

    def __repr__(self) -> str:
        lines = [f"Model({self.name!r})"]
        for r in self.regions:
            lines.append(f"  {r.name:<14} {r.material:<10} {_flow(r.shape.spec)}")
        for k, v in self._geo.items():
            lines.append(f"  [{k}] {_flow(v)}")
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _same_shape(a: Shape, b: Shape, n: int = 200) -> bool:
    if a.kind == "polygon" or b.kind == "polygon":
        pa, pb = a.outlines()[0], b.outlines()[0]
        if len(pa) != len(pb):
            return False
        key = lambda p: np.lexsort((np.round(p[:, 1], 9), np.round(p[:, 0], 9)))  # noqa: E731
        return np.allclose(pa[key(pa)], pb[key(pb)], atol=1e-9)
    if a.kind != b.kind:
        return False
    pa = np.concatenate(a.outlines(n))
    pb = np.concatenate(b.outlines(n))
    lex = lambda p: p[np.lexsort((np.round(p[:, 1], 9), np.round(p[:, 0], 9)))]  # noqa: E731
    return pa.shape == pb.shape and np.allclose(lex(pa), lex(pb), atol=1e-9)


def _sample(shape: Shape, n: int) -> np.ndarray:
    """Points inside ``shape``: a grid over its bounding box, kept where inside, plus the outline."""
    x0, y0, x1, y1 = shape.bbox()
    k = max(int(math.sqrt(n)), 4)
    gx, gy = np.meshgrid(np.linspace(x0, x1, k + 2)[1:-1], np.linspace(y0, y1, k + 2)[1:-1])
    g = np.c_[gx.ravel(), gy.ravel()]
    g = g[shape.contains(g[:, 0], g[:, 1])]
    outl = np.concatenate(shape.outlines(64))
    c = np.asarray(shape.center)
    inner = c + (outl - c) * (1 - 1e-6)  # just inside the boundary
    return np.vstack([g, inner]) if len(g) else inner


def _clean_tree(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _clean_tree(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean_tree(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return _clean(v)
    return v


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower() or "model"


def _flow(d: Any) -> str:
    return yaml.safe_dump(_clean_tree(d), default_flow_style=True, sort_keys=False, width=10_000).strip()


_SCHEMA: dict | None = None


def _schema() -> dict:
    global _SCHEMA
    if _SCHEMA is None:
        _SCHEMA = json.loads(resources.files("capivarax").joinpath("schema/input.schema.json").read_text())
    return _SCHEMA


def _kv(k: str, v: Any) -> str:
    """``key: value`` on one line, the value in YAML flow style."""
    if isinstance(v, (dict, list)) and v:
        return f"{k}: {_flow(v)}"
    return yaml.safe_dump({k: v}, default_flow_style=False, sort_keys=False, width=10_000).strip()


def dump_yaml(cfg: dict[str, Any], header: str | None = None) -> str:
    """YAML text with geometry regions on one flow-style line each, like the hand-written examples."""
    cfg = _clean_tree(cfg)
    out = []
    if header:
        out += [f"# {ln}".rstrip() for ln in header.strip("\n").splitlines()]
    for key, val in cfg.items():
        if key == "geometry":
            out.append("geometry:")
            for gk, gv in val.items():
                if gk == "regions":
                    out.append("  regions:")
                    out += [f"    - {_flow(r)}" for r in gv]
                else:
                    out.append("  " + _kv(gk, gv))
        elif isinstance(val, dict) and val and len(_kv(key, val)) > 100:
            out.append(f"{key}:")
            out += ["  " + _kv(sk, sv) for sk, sv in val.items()]
        else:
            out.append(_kv(key, val))
    text = "\n".join(out) + "\n"
    if yaml.safe_load(text) != cfg:  # pragma: no cover - guard against a formatting bug
        text = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None)
    return text
