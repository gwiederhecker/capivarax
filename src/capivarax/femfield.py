"""Mode fields in their native finite-element form: nodes, triangles and nodal values.

The solver writes one ``fem_*.npz`` file per saved mode (next to the grid-sampled ``fields_*.npz``).
It holds the field as a piecewise polynomial of degree ``k`` on the FEM triangulation, so the
field can be evaluated anywhere with the solver's own interpolation, with no resampling onto a
regular grid.  Reading it needs only NumPy (:class:`FEMField` below has no FEniCSx import; the
file can also be read by hand, see ``docs/fem_fields.md``).

File format ``capivarax-fem/1`` (``numpy.load(path)``):

``format``         ``"capivarax-fem/1"``
``kind``           ``"optical"`` or ``"acoustic"``
``fields``         field names, ``["E", "H"]`` (H stored as Z0*H) or ``["u"]``
``degree``         ``k``, polynomial degree on each triangle
``continuous``     True: neighbouring triangles share their nodes (C0 field, the displacement);
                   False: every triangle has its own nodes (fields that jump across interfaces,
                   such as normal E), so a node position can appear several times
``ref_points``     (n, 2) node positions on the reference triangle (0,0), (1,0), (0,1),
                   ``n = (k+1)(k+2)/2``; the three vertices come first
``x``, ``y``       (N,) node coordinates (um)
``cells``          (C, n) node indices of every triangle, columns in ``ref_points`` order
``cell_tag``       (C,) region tag of every triangle
``Ex`` ... ``Hz``  (N,) complex nodal values (``ux uy uz`` for acoustics); in cylindrical coordinates
                   ``Er Ephi Ez Hr Hphi Hz`` / ``ur uphi uz`` (:mod:`capivarax.components`)
``component_labels`` component suffixes, ``[x, y, z]`` or ``[r, phi, z]``
``mesh_nodes``     (P, 2), ``mesh_cells`` (C, 3 or 6), ``mesh_degree``: the gmsh geometry itself
                   (corner nodes, then edge mid-nodes on edges 12, 02, 01 for curved cells)
``region_names``, ``region_tags``   region table
``meta``           JSON string: wavelength / wavenumber, beta or frequency, mode index, units

On triangle ``c`` with nodes ``I = cells[c]`` and the Lagrange basis ``phi_i`` of ``ref_points``:
``x(xi) = sum_i x[I_i] phi_i(xi)`` (isoparametric, exact also for curved cells since
``k >= mesh_degree``) and ``F(xi) = sum_i F[I_i] phi_i(xi)``.

Exactness: the displacement is stored in the solver's own Lagrange space (exact).  Optical E is
exact for the default N1curl elements without a coordinate transform (its polynomials lie in
P_k); H, and E with a twist or PML transform, are interpolated at the nodes (error of the order
of the discretisation error).
"""

from __future__ import annotations

import json
from typing import Any, Callable

import numpy as np

__all__ = ["FEMField", "load", "export_fem", "FORMAT"]

FORMAT = "capivarax-fem/1"


# =============================================================================== writer (FEniCSx)
def export_fem(msh, cell_tags, fields: dict[str, Any], degree: int, continuous: bool, kind: str,
               regions=(), meta: dict[str, Any] | None = None, frame: str = "cartesian") -> dict[str, np.ndarray]:
    """Arrays of a ``capivarax-fem/1`` file for the vector UFL expressions ``fields`` (3 components
    each) or ``dolfinx.fem.Function`` objects, on the local cells of ``msh`` (serial output)."""
    from dolfinx import fem

    tdim = msh.topology.dim
    ncell = msh.topology.index_map(tdim).size_local
    k = max(int(degree), int(msh.geometry.cmap.degree), 1)
    family = "Lagrange" if continuous else "DG"
    V = fem.functionspace(msh, (family, k, (3,)))
    X = np.asarray(V.element.interpolation_points)
    cells = np.asarray(V.dofmap.list)[:ncell].astype(np.int64)
    coords = V.tabulate_dof_coordinates()[:, :2]
    out: dict[str, np.ndarray] = {}
    vals: dict[str, np.ndarray] = {}
    for name, f in fields.items():
        g = fem.Function(V)
        g.interpolate(fem.Expression(f, X))  # also for Functions: mixed spaces cannot interpolate directly
        vals[name] = g.x.array.reshape(-1, 3).astype(np.complex128)
    # Guard: the columns of `cells` must follow the reference node order on every cell.
    import ufl

    xy = np.real(fem.Expression(ufl.SpatialCoordinate(msh), X).eval(msh, np.arange(ncell, dtype=np.int32)))
    xy = xy.reshape(ncell, len(X), -1)[:, :, :2]
    h = float(np.ptp(coords, axis=0).max()) or 1.0
    if not np.allclose(coords[cells], xy, rtol=0, atol=1e-9 * h):
        raise RuntimeError("dof ordering differs from the reference node order; cannot write native FEM data")
    used, inv = np.unique(cells.ravel(), return_inverse=True)
    out["cells"] = inv.reshape(cells.shape).astype(np.int32)
    out["x"], out["y"] = coords[used, 0].copy(), coords[used, 1].copy()
    from .components import component_map

    for name, v in vals.items():
        for c, j, sgn in component_map(name, frame):
            out[f"{name}{c}"] = sgn * v[used, j]
    tags = np.zeros(ncell, np.int32)
    keep = cell_tags.indices < ncell
    tags[cell_tags.indices[keep]] = cell_tags.values[keep]
    gdof = np.asarray(msh.geometry.dofmap)[:ncell]
    gused, ginv = np.unique(gdof.ravel(), return_inverse=True)
    regions = list(regions)
    out.update({
        "format": np.str_(FORMAT), "kind": np.str_(kind), "fields": np.array(list(fields), dtype=str),
        "component_labels": np.array([c for c, _, _ in component_map("", frame)], dtype=str),
        "degree": np.int32(k), "continuous": np.bool_(continuous), "ref_points": X[:, :2].astype(float),
        "cell_tag": tags,
        "mesh_nodes": msh.geometry.x[gused, :2].copy(), "mesh_cells": ginv.reshape(gdof.shape).astype(np.int32),
        "mesh_degree": np.int32(msh.geometry.cmap.degree),
        "region_names": np.array([r.name for r in regions], dtype=str),
        "region_tags": np.array([r.tag for r in regions], dtype=np.int32),
        "meta": np.str_(json.dumps(meta or {}, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))),
    })
    return out


# =============================================================================== reader (NumPy only)
def _monomial_powers(k: int) -> np.ndarray:
    return np.array([(a, d - a) for d in range(k + 1) for a in range(d, -1, -1)], dtype=int)


def _monomials(pw: np.ndarray, xi: np.ndarray, eta: np.ndarray, d: int = 0) -> np.ndarray:
    """Monomials xi^a eta^b (m, n) or their xi- (d=1) / eta- (d=2) derivatives."""
    a, b = pw[:, 0], pw[:, 1]
    xi, eta = np.asarray(xi, float)[:, None], np.asarray(eta, float)[:, None]
    if d == 0:
        return xi ** a * eta ** b
    if d == 1:
        return np.where(a > 0, a * xi ** np.maximum(a - 1, 0), 0.0) * eta ** b
    return xi ** a * np.where(b > 0, b * eta ** np.maximum(b - 1, 0), 0.0)


def _triangle_quadrature(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Collapsed Gauss rule on the reference triangle, exact for total degree <= ``order``."""
    n = max(int(np.ceil((order + 2) / 2)), 1)
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = 0.5 * (g + 1), 0.5 * w
    S, T = np.meshgrid(g, g, indexing="ij")
    WS, WT = np.meshgrid(w, w, indexing="ij")
    xi, eta = S.ravel(), (T * (1 - S)).ravel()
    return np.c_[xi, eta], (WS * WT * (1 - S)).ravel()


class FEMField:
    """A mode field read from a ``capivarax-fem/1`` file.

    >>> f = FEMField.load("out/fem_wl1.55_m0.npz")
    >>> f.components                       # ['Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz']
    >>> f.eval("Ex", [0.0, 0.1], [0.0, 0.0])  # complex, NaN outside the mesh
    >>> f.integrate(lambda v, x, y: abs(v["Ex"])**2 + abs(v["Ey"])**2 + abs(v["Ez"])**2)
    >>> x, y, tri, vals = f.refine()       # for matplotlib.tri.Triangulation(x, y, tri)
    """

    def __init__(self, data: dict[str, np.ndarray]):
        if str(data.get("format", "")) != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format = {data.get('format')!r})")
        self.data = data
        self.degree = int(data["degree"])
        self.continuous = bool(data["continuous"])
        self.kind = str(data["kind"])
        self.fields = [str(s) for s in data["fields"]]
        labels = [str(c) for c in data["component_labels"]] if "component_labels" in data else list("xyz")
        #: component names: ``Ex, Ey, Ez, ...`` or, in cylindrical coordinates, ``Er, Ephi, Ez, ...``
        self.components = [f + c for f in self.fields for c in labels]
        self.x, self.y = np.asarray(data["x"], float), np.asarray(data["y"], float)
        self.cells = np.asarray(data["cells"], np.int64)
        self.cell_tag = np.asarray(data["cell_tag"])
        self.ref_points = np.asarray(data["ref_points"], float)
        self.meta: dict[str, Any] = json.loads(str(data.get("meta", "{}")))
        self.regions = dict(zip((str(s) for s in data.get("region_names", [])),
                                (int(t) for t in data.get("region_tags", []))))
        self._pw = _monomial_powers(self.degree)
        V = _monomials(self._pw, self.ref_points[:, 0], self.ref_points[:, 1])
        self._C = np.linalg.inv(V)  # phi(xi) = monomials(xi) @ C
        self._index = None

    @classmethod
    def load(cls, path: str) -> FEMField:
        with np.load(path, allow_pickle=False) as d:
            return cls({k: d[k] for k in d.files})

    def __getitem__(self, name: str) -> np.ndarray:
        """Nodal values of a component (``"Ex"``, ``"uz"``, ...)."""
        return self.data[name]

    # ---------------------------------------------------------------- basis
    def basis(self, xi, eta, d: int = 0) -> np.ndarray:
        """Lagrange basis (m, n) at reference points (``d`` = 1, 2: derivative in xi, eta)."""
        return _monomials(self._pw, xi, eta, d) @ self._C

    def _map(self, cells: np.ndarray, xi: np.ndarray, eta: np.ndarray):
        nodes = self.cells[cells]
        phi = self.basis(xi, eta)
        X = np.einsum("mn,mn->m", phi, self.x[nodes])
        Y = np.einsum("mn,mn->m", phi, self.y[nodes])
        return X, Y, nodes, phi

    def _jacobian(self, cells, xi, eta) -> np.ndarray:
        nodes = self.cells[cells]
        dxi, deta = self.basis(xi, eta, 1), self.basis(xi, eta, 2)
        px, py = self.x[nodes], self.y[nodes]
        J = np.empty((len(cells), 2, 2))
        J[:, 0, 0] = np.einsum("mn,mn->m", dxi, px)
        J[:, 0, 1] = np.einsum("mn,mn->m", deta, px)
        J[:, 1, 0] = np.einsum("mn,mn->m", dxi, py)
        J[:, 1, 1] = np.einsum("mn,mn->m", deta, py)
        return J

    # ---------------------------------------------------------------- point location
    def _build_index(self):
        corners = self.cells[:, :3]
        cx, cy = self.x[self.cells], self.y[self.cells]
        lo = np.c_[cx.min(1), cy.min(1)]
        hi = np.c_[cx.max(1), cy.max(1)]
        pad = 0.05 * (hi - lo).max(1, keepdims=True)  # curved edges may bulge past their nodes
        lo, hi = lo - pad, hi + pad
        x0, y0 = lo.min(0)
        x1, y1 = hi.max(0)
        nb = max(int(np.sqrt(len(corners))), 1)
        hx, hy = (x1 - x0) / nb or 1.0, (y1 - y0) / nb or 1.0
        i0 = np.clip(((lo[:, 0] - x0) / hx).astype(int), 0, nb - 1)
        i1 = np.clip(((hi[:, 0] - x0) / hx).astype(int), 0, nb - 1)
        j0 = np.clip(((lo[:, 1] - y0) / hy).astype(int), 0, nb - 1)
        j1 = np.clip(((hi[:, 1] - y0) / hy).astype(int), 0, nb - 1)
        buckets: list[list[int]] = [[] for _ in range(nb * nb)]
        for c in range(len(corners)):
            for i in range(i0[c], i1[c] + 1):
                for j in range(j0[c], j1[c] + 1):
                    buckets[i * nb + j].append(c)
        ptr = np.cumsum([0] + [len(b) for b in buckets])
        self._index = (x0, y0, hx, hy, nb, ptr, np.array([c for b in buckets for c in b], np.int64), lo, hi)

    def locate(self, x, y, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
        """Cell (-1 outside) and reference coordinates (m, 2) of points (x, y)."""
        if self._index is None:
            self._build_index()
        x0, y0, hx, hy, nb, ptr, members, lo, hi = self._index
        x, y = np.atleast_1d(np.asarray(x, float)).ravel(), np.atleast_1d(np.asarray(y, float)).ravel()
        m = len(x)
        bi = np.clip(((x - x0) / hx).astype(int), 0, nb - 1) * nb + np.clip(((y - y0) / hy).astype(int), 0, nb - 1)
        cnt = ptr[bi + 1] - ptr[bi]
        pt = np.repeat(np.arange(m), cnt)
        start = np.repeat(ptr[bi], cnt)
        off = np.arange(len(pt)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cand = members[start + off]
        inbox = (x[pt] >= lo[cand, 0]) & (x[pt] <= hi[cand, 0]) & (y[pt] >= lo[cand, 1]) & (y[pt] <= hi[cand, 1])
        pt, cand = pt[inbox], cand[inbox]
        # affine guess from the corners, then Newton on the isoparametric map (curved cells)
        c3 = self.cells[cand, :3]
        ax, ay = self.x[c3], self.y[c3]
        d = (ax[:, 1] - ax[:, 0]) * (ay[:, 2] - ay[:, 0]) - (ax[:, 2] - ax[:, 0]) * (ay[:, 1] - ay[:, 0])
        rx, ry = x[pt] - ax[:, 0], y[pt] - ay[:, 0]
        xi = ((ay[:, 2] - ay[:, 0]) * rx - (ax[:, 2] - ax[:, 0]) * ry) / d
        eta = (-(ay[:, 1] - ay[:, 0]) * rx + (ax[:, 1] - ax[:, 0]) * ry) / d
        if self.degree > 1 and len(cand):
            for _ in range(8):
                X, Y, _, _ = self._map(cand, xi, eta)
                J = self._jacobian(cand, xi, eta)
                det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
                ex, ey = x[pt] - X, y[pt] - Y
                xi = xi + (J[:, 1, 1] * ex - J[:, 0, 1] * ey) / det
                eta = eta + (-J[:, 1, 0] * ex + J[:, 0, 0] * ey) / det
        inside = (xi >= -tol) & (eta >= -tol) & (xi + eta <= 1 + tol)
        cell = np.full(m, -1, np.int64)
        ref = np.full((m, 2), np.nan)
        sel = np.flatnonzero(inside)[::-1]  # first hit wins (written last)
        cell[pt[sel]] = cand[sel]
        ref[pt[sel]] = np.c_[xi[sel], eta[sel]]
        return cell, ref

    # ---------------------------------------------------------------- evaluation
    def eval_ref(self, names, cells, xi, eta) -> dict[str, np.ndarray]:
        """Components at reference points of given cells (no point location)."""
        names = [names] if isinstance(names, str) else list(names)
        phi = self.basis(xi, eta)
        nodes = self.cells[np.asarray(cells)]
        return {n: np.einsum("mn,mn->m", phi, self.data[n][nodes]) for n in names}

    def eval(self, names, x, y):
        """Component(s) at physical points (NaN outside the mesh); one name -> array, list -> dict."""
        cell, ref = self.locate(x, y)
        ok = cell >= 0
        single = isinstance(names, str)
        got = self.eval_ref(names, cell[ok], ref[ok, 0], ref[ok, 1])
        out = {}
        for n, v in got.items():
            full = np.full(len(cell), np.nan + 0j)
            full[ok] = v
            out[n] = full.reshape(np.shape(x)) if np.ndim(x) else full
        return out[names] if single else out

    def quadrature(self, order: int | None = None):
        """Quadrature points of every cell: (cells, xi, eta, x, y, weights incl. |det J|)."""
        q = 2 * self.degree + 2 if order is None else int(order)
        R, w = _triangle_quadrature(q)
        nc, nq = len(self.cells), len(w)
        cells = np.repeat(np.arange(nc), nq)
        xi, eta = np.tile(R[:, 0], nc), np.tile(R[:, 1], nc)
        X, Y, _, _ = self._map(cells, xi, eta)
        J = self._jacobian(cells, xi, eta)
        det = np.abs(J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])
        return cells, xi, eta, X, Y, np.tile(w, nc) * det

    def integrate(self, f: str | Callable[..., np.ndarray], order: int | None = None, region: str | int | None = None):
        """Integral over the cross-section of a component name or of ``f(values, x, y)``, where
        ``values`` maps every component name to its values at the quadrature points."""
        cells, xi, eta, X, Y, w = self.quadrature(order)
        if region is not None:
            tag = self.regions[region] if isinstance(region, str) else int(region)
            keep = self.cell_tag[cells] == tag
            cells, xi, eta, X, Y, w = cells[keep], xi[keep], eta[keep], X[keep], Y[keep], w[keep]
        vals = self.eval_ref(self.components, cells, xi, eta)
        g = vals[f] if isinstance(f, str) else f(vals, X, Y)
        return np.sum(w * g)

    def refine(self, level: int | None = None):
        """Sub-triangulation for plotting: (x, y, triangles, {component: values}); each cell is split
        into ``level**2`` triangles (default: the degree), points not shared between cells."""
        n = max(int(level or self.degree), 1)
        pts, tris = [], []
        idx = {}
        for j in range(n + 1):
            for i in range(n + 1 - j):
                idx[(i, j)] = len(pts)
                pts.append((i / n, j / n))
        for j in range(n):
            for i in range(n - j):
                tris.append((idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]))
                if i + j < n - 1:
                    tris.append((idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]))
        R, T = np.array(pts), np.array(tris)
        nc, npc = len(self.cells), len(R)
        cells = np.repeat(np.arange(nc), npc)
        xi, eta = np.tile(R[:, 0], nc), np.tile(R[:, 1], nc)
        X, Y, _, _ = self._map(cells, xi, eta)
        tri = (T[None] + npc * np.arange(nc)[:, None, None]).reshape(-1, 3)
        return X, Y, tri, self.eval_ref(self.components, cells, xi, eta)


def load(path: str) -> FEMField:
    """Read a ``capivarax-fem/1`` file."""
    return FEMField.load(path)
