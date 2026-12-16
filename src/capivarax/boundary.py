"""Boundary conditions of the acoustic (elastic) solver on boundary *segments* (no DOLFINx import).

A segment is one geometric curve of the meshed cross-section (a side of a rectangle, a circle, the
part of an interface between two regions, ...): gmsh keeps it as one curve, and every mesh edge on
it carries that curve's tag (:attr:`capivarax.geometry.MeshBundle.edges`).  Only the surface of
the solid can carry a condition: the outer boundary where the solid touches it, and interfaces
between a solid and a void region (vacuum/air, left out of the elastic problem).

Input (``solver.boundary``), all forms are accepted::

    boundary: free                       # every surface traction-free (default)
    boundary: fixed                      # clamp the solid where it touches the domain boundary
    boundary: {default: free, bottom: fixed}          # per side of a rectangular domain
    boundary:
      default: free
      segments:                          # picked segments; later entries win
        - {at: [0.0, -0.6], condition: fixed}       # the segment through (or nearest to) this point
        - {at: [0.5, 0.0], condition: clamped}      # 'clamped' = 'fixed'

Sides of a rectangular domain also accept the mirror conditions ``symmetric`` (normal displacement
zero, shear traction free: a mirror-symmetry plane, a "roller") and ``antisymmetric`` (tangential
displacement zero, normal traction free).  In cylindrical coordinates they truncate an axially
uniform structure (``symmetric`` top and bottom: plane-strain modes, ``antisymmetric``: anti-plane
shear modes of an infinite cylinder).

Precedence: ``default`` (``fixed`` = all solid facets on the domain bounding box), then the sides,
then the segments in order.  A segment is identified by a point on it, so the input stays valid
when the mesh is refined; the point is matched to the nearest solid-surface segment and must lie
within ``2 %`` of the domain diagonal of it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["normalise", "facet_conditions", "side_masks", "mirror_facets", "SIDE_CONDITIONS", "match_curves", "solid_surface", "segment_table", "set_segment",
           "CONDITIONS", "SIDES"]

CONDITIONS = ("free", "fixed")
SIDE_CONDITIONS = ("free", "fixed", "symmetric", "antisymmetric")
SIDES = ("left", "right", "bottom", "top")
_ALIAS = {"clamped": "fixed", "clamp": "fixed", "fixed": "fixed", "free": "free", "traction-free": "free"}
_SIDE_ALIAS = {**_ALIAS, "symmetric": "symmetric", "symmetry": "symmetric", "roller": "symmetric",
               "slip": "symmetric", "antisymmetric": "antisymmetric", "antisymmetry": "antisymmetric"}
#: displacement components (mesh x, y, z) held at zero by a mirror condition on each side
MIRROR_COMPONENTS = {
    ("left", "symmetric"): (0,), ("right", "symmetric"): (0,),
    ("bottom", "symmetric"): (1,), ("top", "symmetric"): (1,),
    ("left", "antisymmetric"): (1, 2), ("right", "antisymmetric"): (1, 2),
    ("bottom", "antisymmetric"): (0, 2), ("top", "antisymmetric"): (0, 2),
}
PICK_TOL = 0.02  # of the domain diagonal


def _cond(v: Any, where: str) -> str:
    c = _ALIAS.get(str(v).strip().lower())
    if c is None:
        raise ValueError(f"acoustic boundary {where}: {v!r} not supported (free, fixed/clamped)")
    return c


def normalise(b: Any) -> dict[str, Any]:
    """``{"default": ..., <side>: ..., "segments": [{"at": [x, y], "condition": ...}]}`` from any input form."""
    if b is None:
        b = "free"
    if isinstance(b, str):
        b = {"default": b}
    if not isinstance(b, dict):
        raise ValueError("solver.boundary must be free, fixed or a mapping")
    out: dict[str, Any] = {"default": _cond(b.get("default", "free"), "default")}
    for k, v in b.items():
        if k in ("default", "segments"):
            continue
        if k not in SIDES:
            raise ValueError(f"unknown boundary key {k!r}; use default, left/right/top/bottom or segments")
        c = _SIDE_ALIAS.get(str(v).strip().lower())
        if c is None:
            raise ValueError(f"acoustic boundary {k}: {v!r} not supported (free, fixed, symmetric, antisymmetric)")
        out[k] = c
    segs = []
    for i, s in enumerate(b.get("segments") or []):
        if not isinstance(s, dict) or "at" not in s:
            raise ValueError(f"boundary segment {i}: needs at: [x, y] and condition")
        at = [float(v) for v in s["at"]]
        if len(at) != 2:
            raise ValueError(f"boundary segment {i}: at must be [x, y]")
        segs.append({"at": at, "condition": _cond(s.get("condition", "fixed"), f"segment {i}")})
    if segs:
        out["segments"] = segs
    return out


def match_curves(ends: np.ndarray, edge_xy: np.ndarray, edge_curve: np.ndarray, tol: float) -> np.ndarray:
    """Curve tag of each facet ``ends`` (F, 2, 2), from the mesh edges of the gmsh curves (-1 if none)."""
    from scipy.spatial import cKDTree

    out = np.full(len(ends), -1, np.int32)
    if len(ends) == 0 or len(edge_xy) == 0:
        return out
    tree = cKDTree(edge_xy.mean(axis=1))
    d, k = tree.query(ends.mean(axis=1))
    ok = d <= tol
    out[ok] = np.asarray(edge_curve)[k[ok]]
    return out


def _point_segment_distance(p: np.ndarray, ends: np.ndarray) -> np.ndarray:
    a, b = ends[:, 0], ends[:, 1]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300), 0, 1)
    return np.hypot(*(a + t[:, None] * ab - p).T)


def pick(at, ends: np.ndarray, curve: np.ndarray, diag: float) -> int:
    """Curve tag of the surface segment nearest to ``at``; raises if none is within the pick tolerance."""
    if len(ends) == 0:
        raise ValueError("the solid has no surface to put a boundary condition on")
    d = _point_segment_distance(np.asarray(at, float)[None, :], ends)
    k = int(np.argmin(d))
    if d[k] > PICK_TOL * diag:
        raise ValueError(f"boundary segment at {list(at)}: no solid surface within {PICK_TOL * diag:.3g} µm "
                         f"(nearest {d[k]:.3g} µm); was the geometry changed?")
    return int(curve[k])


def side_masks(ends: np.ndarray, bbox: tuple[float, float, float, float]) -> dict[str, np.ndarray]:
    """Boolean masks of the facets ``ends`` (F, 2, 2) lying on each side of the bounding box."""
    x0, y0, x1, y1 = bbox
    tol = 1e-8 * float(np.hypot(x1 - x0, y1 - y0))
    ex, ey = ends[..., 0], ends[..., 1]
    return {
        "left": np.all(np.abs(ex - x0) <= tol, axis=1), "right": np.all(np.abs(ex - x1) <= tol, axis=1),
        "bottom": np.all(np.abs(ey - y0) <= tol, axis=1), "top": np.all(np.abs(ey - y1) <= tol, axis=1),
    }


def mirror_facets(spec: dict[str, Any], ends: np.ndarray, fixed: np.ndarray,
                  bbox: tuple[float, float, float, float]) -> dict[int, np.ndarray]:
    """``{component: facet mask}`` of the mirror (symmetric/antisymmetric) side conditions, on facets
    that are not clamped."""
    spec = normalise(spec)
    on = side_masks(ends, bbox)
    out: dict[int, np.ndarray] = {}
    for side in SIDES:
        cond = spec.get(side)
        if cond not in ("symmetric", "antisymmetric"):
            continue
        for c in MIRROR_COMPONENTS[(side, cond)]:
            out[c] = out.get(c, np.zeros(len(ends), bool)) | (on[side] & ~fixed)
    return out


def facet_conditions(spec: dict[str, Any], ends: np.ndarray, curve: np.ndarray,
                     bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Boolean mask, True = clamped, over the solid-surface facets ``ends`` (F, 2, 2) with curve tags."""
    spec = normalise(spec)
    x0, y0, x1, y1 = bbox
    diag = float(np.hypot(x1 - x0, y1 - y0))
    on = side_masks(ends, bbox)
    fixed = np.zeros(len(ends), bool)
    if spec["default"] == "fixed":
        fixed |= on["left"] | on["right"] | on["bottom"] | on["top"]
    for side in SIDES:
        if side in spec:
            fixed[on[side]] = spec[side] == "fixed"
    for s in spec.get("segments", []):
        c = pick(s["at"], ends, curve, diag)
        fixed[curve == c] = s["condition"] == "fixed"
    return fixed


# ------------------------------------------------------------------ helpers for the UI (plain arrays)
def solid_surface(points: np.ndarray, triangles: np.ndarray, solid_cell: np.ndarray) -> np.ndarray:
    """End points (F, 2, 2) of the edges bounding the solid cells: edges with one solid neighbour."""
    t = np.asarray(triangles)[np.asarray(solid_cell, bool)]
    e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    u = u[cnt == 1]
    return np.asarray(points)[:, :2][u]


def segment_table(ends: np.ndarray, curve: np.ndarray, spec: dict[str, Any],
                  bbox: tuple[float, float, float, float]) -> list[dict[str, Any]]:
    """One row per surface segment: curve tag, a point on it (``at``), its facets and its condition."""
    fixed = facet_conditions(spec, ends, curve, bbox)
    rows = []
    for c in np.unique(curve[curve >= 0]):
        idx = np.nonzero(curve == c)[0]
        mids = ends[idx].mean(axis=1)
        # a point on the segment: the facet midpoint closest to the segment's centroid
        k = idx[int(np.argmin(np.hypot(*(mids - mids.mean(axis=0)).T)))]
        at = ends[k].mean(axis=0)
        rows.append({"curve": int(c), "at": [float(at[0]), float(at[1])], "facets": idx,
                     "condition": "fixed" if fixed[idx].mean() >= 0.5 else "free",
                     "length": float(np.hypot(*(ends[idx, 1] - ends[idx, 0]).T).sum())})
    return rows


def set_segment(spec: Any, at, condition: str, ends: np.ndarray, curve: np.ndarray,
                bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Return ``spec`` with the segment through ``at`` set to ``condition`` (replacing older entries for it)."""
    spec = normalise(spec)
    diag = float(np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]))
    c = pick(at, ends, curve, diag)
    keep = []
    for s in spec.get("segments", []):
        try:
            same = pick(s["at"], ends, curve, diag) == c
        except ValueError:
            same = False  # stale entry (geometry changed): keep it, the solver reports it
        if not same:
            keep.append(s)
    keep.append({"at": [round(float(at[0]), 6), round(float(at[1]), 6)], "condition": _cond(condition, "segment")})
    spec["segments"] = keep
    return spec
