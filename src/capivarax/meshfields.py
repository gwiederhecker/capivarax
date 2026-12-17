"""Mode fields on the FEM triangulation itself, for plotting without interpolation onto a grid.

Each mesh cell is split into ``level**2`` sub-triangles on the reference lattice of order ``level``
(``level`` = the element degree, so a P2 field is drawn on 4 linear pieces per cell); the field is
evaluated exactly (from its UFL expression) at the lattice points of every cell.  Points are not
shared between cells, so jumps across material interfaces (normal E, for instance) stay sharp.

Arrays written into the field ``.npz`` files (all prefixed ``mesh_``):

``mesh_x, mesh_y`` (N,)          lattice points (um), ``n_cells * (level+1)(level+2)/2``
``mesh_tri`` (T, 3)              sub-triangles (indices into the points)
``mesh_tag`` (T,)                region tag of the parent cell
``mesh_<C>`` (N,)                field components (complex), e.g. ``mesh_Ex`` or ``mesh_ux``
``mesh_edges`` (E, 2, 2)         region boundaries and the outer boundary (segments)
``mesh_void`` (V, 3, 2)          cells of regions left out of the solve (no material), if any
``mesh_level``                   the subdivision order
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .components import component_map

__all__ = ["reference_lattice", "sample_on_mesh", "region_edges", "cell_corners"]


def reference_lattice(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Points (P, 2) of the order-``level`` lattice on the reference triangle and its sub-triangles."""
    n = max(int(level), 1)
    idx: dict[tuple[int, int], int] = {}
    pts = []
    for j in range(n + 1):
        for i in range(n + 1 - j):
            idx[(i, j)] = len(pts)
            pts.append((i / n, j / n))
    tris = []
    for j in range(n):
        for i in range(n - j):
            tris.append((idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]))
            if i + j < n - 1:
                tris.append((idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]))
    return np.array(pts, float), np.array(tris, np.int32)


def cell_corners(msh, cell_tags) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex coordinates (P, 2), triangles (C, 3) (corner nodes) and region tag (C,) of the local cells."""
    tdim = msh.topology.dim
    ncell = msh.topology.index_map(tdim).size_local
    tri = np.asarray(msh.geometry.dofmap)[:ncell, :3].astype(np.int32)
    tags = np.zeros(ncell, np.int32)
    keep = cell_tags.indices < ncell
    tags[cell_tags.indices[keep]] = cell_tags.values[keep]
    return msh.geometry.x[:, :2], tri, tags


def region_edges(points: np.ndarray, tri: np.ndarray, tags: np.ndarray) -> np.ndarray:
    """Segments (E, 2, 2) between cells of different regions, plus the outer boundary."""
    tri = np.asarray(tri)
    if len(tri) == 0:
        return np.zeros((0, 2, 2))
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    owner_tag = np.tile(np.asarray(tags), 3)
    uniq, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    tmin = np.full(len(uniq), np.iinfo(np.int64).max)
    tmax = np.full(len(uniq), np.iinfo(np.int64).min)
    np.minimum.at(tmin, inv, owner_tag)
    np.maximum.at(tmax, inv, owner_tag)
    sel = (cnt == 1) | (tmin != tmax)
    return np.asarray(points)[:, :2][uniq[sel]]


def sample_on_mesh(msh, cell_tags, fields: dict[str, Any], level: int, frame: str = "cartesian") -> dict[str, np.ndarray]:
    """Evaluate the UFL expressions ``fields`` (name -> vector-valued expression with 3 components)
    at the lattice points of every local cell; ``name`` + x/y/z (or r/phi/z in the cylindrical
    ``frame``, :mod:`capivarax.components`) become the ``mesh_`` components."""
    import ufl
    from dolfinx import fem

    X, sub = reference_lattice(level)
    tdim = msh.topology.dim
    ncell = msh.topology.index_map(tdim).size_local
    cells = np.arange(ncell, dtype=np.int32)
    xy = np.real(fem.Expression(ufl.SpatialCoordinate(msh), X).eval(msh, cells)).reshape(ncell, len(X), -1)[:, :, :2]
    _, _, tags = cell_corners(msh, cell_tags)
    npc = len(X)
    out: dict[str, np.ndarray] = {
        "mesh_x": xy[:, :, 0].ravel(), "mesh_y": xy[:, :, 1].ravel(),
        "mesh_tri": (sub[None, :, :] + npc * cells[:, None, None]).reshape(-1, 3).astype(np.int32),
        "mesh_tag": np.repeat(tags, len(sub)).astype(np.int32),
        "mesh_level": np.int32(max(int(level), 1)),
    }
    for name, expr in fields.items():
        v = fem.Expression(expr, X).eval(msh, cells).reshape(ncell, npc, -1)
        for c, j, sgn in component_map(name, frame):
            out[f"mesh_{name}{c}"] = sgn * v[:, :, j].ravel().astype(np.complex128)
    return out
