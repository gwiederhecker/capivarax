r"""Simulations driven from Python: live solvers, FEM data, matrices, modes, sweeps.

:mod:`capivarax.builder` writes the input; this module turns an input (a
:class:`~capivarax.builder.Model`, a dict or a YAML path) into a *live* simulation that keeps the
mesh, function spaces and assembled operators in memory, so a script or notebook can solve,
inspect and post-process without going through files::

    from capivarax import api
    sim = api.optical(model)                  # or model.optical(), api.optical("x.yaml")
    modes = sim.solve(1.55, num_modes=4)       # list[OpticalMode]
    modes[0].neff, modes[0].properties["effective_area_um2"]
    modes[0].field().eval("Ex", x, y)          # FEMField (capivarax.femfield), NumPy only
    A = sim.matrices(1.55)                     # K0, K1, K2, M as scipy.sparse.csr_matrix
    A.residual(modes[0])                       # ||T(beta) u|| / ||K0 u||
    sim.mesh.plot(); sim.dofs.counts()

Everything here is a thin layer over the solver classes (:class:`capivarax.solver.OpticalModeSolver`,
:class:`capivarax.elastic.ElasticModeSolver`, :class:`capivarax.brillouin.BrillouinCoupling`), which
stay reachable as ``sim.solver`` for anything not wrapped.  Numbers are the ones ``capivarax run``
writes to ``results.json`` (same normalisation, same symmetry rescaling).

Matrix and dof access is serial (one MPI process): the arrays are the process's own.

FEM matrices
------------
Optics (unknowns ``u = (e_t, e_z)``, :mod:`capivarax.forms`): ``T(beta, k0) = K0 + beta K1 +
beta^2 K2 - k0^2 M``, fixed wavelength = quadratic eigenproblem in ``beta``, fixed ``beta`` =
generalised problem in ``k0^2``.  Acoustics (``u = (u_x, u_y, u_z)``): ``(K0 + q K1 + q^2 K2) u =
lambda M u`` with ``Omega^2 = lambda omega_scale^2``; stiffness and density are stored divided by
``c_ref`` and ``rho_ref`` (``Matrices.scales``).  By default the matrices are those the eigensolver
uses: constrained (PEC / clamped) rows and columns zeroed, ``1`` on the diagonal of ``K0`` and
``0`` on the others, so the constrained dofs decouple; :meth:`Matrices.reduced` removes them,
``raw=True`` assembles with no boundary conditions at all.
"""

from __future__ import annotations

import copy
import csv
import itertools
import json
import math
import os
import time
import traceback
from typing import Any, Callable, Iterable, Sequence

import numpy as np

__all__ = ["optical", "acoustic", "brillouin", "chi2", "load", "OpticalSimulation", "AcousticSimulation",
           "BrillouinSimulation", "GainSpectrum", "Chi2Simulation", "OpticalMode", "AcousticMode", "Matrices", "DofInfo",
           "MeshData", "sweep", "SweepResult", "mesh_convergence"]


# =============================================================================== inputs
def _as_cfg(src: Any, base_dir: str | None = None) -> tuple[dict[str, Any], str]:
    """(input dict, base directory) from a Model, a dict or a YAML/JSON path."""
    from .builder import Model
    from .runner import load_input

    if isinstance(src, Model):
        bd = base_dir or (os.path.dirname(os.path.abspath(src.path)) if src.path else os.getcwd())
        return src.to_dict(), bd
    if isinstance(src, dict):
        return copy.deepcopy(src), base_dir or os.getcwd()
    cfg, bd = load_input(str(src))
    return cfg, base_dir or bd


def _first(v: Any) -> float | None:
    if v is None:
        return None
    from .dispersion import wavelength_grid

    return float(wavelength_grid(v)[0])


def _serial(comm) -> None:
    if comm.size != 1:
        raise RuntimeError("matrix and dof access is serial: run with one MPI process")


def _petsc_to_scipy(A):
    import scipy.sparse as sp

    ia, ja, a = A.getValuesCSR()
    n, m = A.getSize()
    return sp.csr_matrix((np.array(a, dtype=np.complex128), np.array(ja), np.array(ia)), shape=(n, m))


def _rescale_props(props: dict[str, Any], factor: int | None) -> dict[str, Any]:
    """Refer power-normalised scalars of a symmetry-reduced solve to the full guide (as the runner)."""
    if not factor:
        return props
    if props.get("effective_area_um2") is not None:
        props["effective_area_um2"] = props["effective_area_um2"] * factor
    if props.get("gamma_per_W_per_m") is not None:
        props["gamma_per_W_per_m"] = props["gamma_per_W_per_m"] / factor
    return props


# =============================================================================== mesh
class MeshData:
    """NumPy view of a triangulation and its regions.

    ``points`` (P, 2) vertex/node coordinates, ``triangles`` (C, 3) corner nodes, ``cell_tags`` (C,)
    region tag per triangle, ``regions`` = list of ``(name, tag, material)``.  For curved meshes
    (``order`` 2) ``nodes``/``cells`` hold the full geometry (6 nodes per cell).  ``edges`` are the
    gmsh curves (interfaces, outer boundary) as segments, when known.
    """

    def __init__(self, msh, cell_tags, regions, edges=None, parent_cells=None):
        tdim = msh.topology.dim
        ncell = msh.topology.index_map(tdim).size_local
        gdof = np.asarray(msh.geometry.dofmap)[:ncell]
        self.nodes = msh.geometry.x[:, :2].copy()
        self.cells = gdof.astype(np.int32)
        self.triangles = self.cells[:, :3]
        self.points = self.nodes
        self.order = int(msh.geometry.cmap.degree)
        tags = np.zeros(ncell, np.int32)
        keep = cell_tags.indices < ncell
        tags[cell_tags.indices[keep]] = cell_tags.values[keep]
        self.cell_tags = tags
        self.regions = [(r.name, int(r.tag), r.material) for r in regions]
        self.edges = edges
        #: cell of the parent (optical) mesh for every cell, for the solid sub-mesh of acoustics
        self.parent_cells = None if parent_cells is None else np.asarray(parent_cells[:ncell])

    @classmethod
    def from_bundle(cls, bundle) -> "MeshData":
        return cls(bundle.mesh, bundle.cell_tags, bundle.geometry.all_regions, bundle.edges)

    @property
    def num_cells(self) -> int:
        return int(len(self.triangles))

    @property
    def region_names(self) -> list[str]:
        return [n for n, _, _ in self.regions]

    def tag(self, region: str) -> int:
        for n, t, _ in self.regions:
            if n == region:
                return t
        raise KeyError(f"no region {region!r}; regions: {self.region_names}")

    def region_cells(self, region: str) -> np.ndarray:
        """Indices of the triangles of a region."""
        return np.flatnonzero(self.cell_tags == self.tag(region))

    def edge_lengths(self) -> np.ndarray:
        """(C, 3) straight edge lengths of every triangle (corners)."""
        p, t = self.points, self.triangles
        return np.linalg.norm(p[t] - p[np.roll(t, -1, axis=1)], axis=2)

    def cell_sizes(self) -> np.ndarray:
        """Longest edge of every triangle (um): the ``h`` that ``mesh_size`` bounds."""
        return self.edge_lengths().max(axis=1)

    def areas(self) -> np.ndarray:
        p, t = self.points, self.triangles
        a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))

    def quality(self) -> np.ndarray:
        """Shape quality per triangle, 4 sqrt(3) area / sum(edge^2): 1 equilateral, -> 0 degenerate."""
        e = self.edge_lengths()
        return 4 * np.sqrt(3) * self.areas() / (e**2).sum(axis=1)

    def summary(self) -> dict[str, Any]:
        """Triangles, nodes and element sizes overall and per region."""
        h, q = self.cell_sizes(), self.quality()
        per = {}
        for n, t, mat in self.regions:
            sel = self.cell_tags == t
            per[n] = {"material": mat, "triangles": int(sel.sum()),
                      "h_min": float(h[sel].min()) if sel.any() else None,
                      "h_max": float(h[sel].max()) if sel.any() else None,
                      "h_mean": float(h[sel].mean()) if sel.any() else None}
        return {"triangles": self.num_cells, "nodes": int(len(self.nodes)), "order": self.order,
                "h_min": float(h.min()), "h_max": float(h.max()), "min_quality": float(q.min()), "regions": per}

    def plot(self, ax=None, color_by: str | None = "region", path: str | None = None, **kw):
        """Triangles coloured by region (``color_by="region"``), element size (``"size"``),
        quality (``"quality"``) or plain (``None``); see :func:`capivarax.plotting.plot_mesh`."""
        from .plotting import plot_mesh

        return plot_mesh(self, ax=ax, color_by=color_by, path=path, **kw)

    def __repr__(self) -> str:
        s = self.summary()
        return (f"MeshData({s['triangles']} triangles, {s['nodes']} nodes, order {s['order']}, "
                f"h {s['h_min']:.3g}..{s['h_max']:.3g} um, regions {self.region_names})")


# =============================================================================== dofs
class DofInfo:
    """Where every degree of freedom lives.

    Arrays of length ``n`` (the matrix size), indexed by global dof number:

    ``space``       subspace label per dof: ``"e_t"`` (Nedelec) / ``"e_z"`` (Lagrange) for optics,
                    ``"u_x"``, ``"u_y"``, ``"u_z"`` for acoustics (see ``labels``)
    ``space_index`` the same as an integer index into ``labels``
    ``entity_dim``  0 vertex, 1 edge, 2 cell interior
    ``entity``      local mesh entity index (of that dimension)
    ``coords``      (n, 2) representative point: the vertex, the edge midpoint or the cell centroid
    ``constrained`` bool, True on dofs fixed by a Dirichlet condition (PEC, clamped, mirror plane)

    ``cell_dofs[label]`` is the (C, k) table of dofs of every cell for one subspace, in the
    element's local order (the dolfinx dofmap); ``free`` the indices of the unconstrained dofs.
    """

    def __init__(self, V, bcs, labels: Sequence[str], blocked: bool):
        from dolfinx.mesh import entities_to_geometry

        msh = V.mesh
        _serial(msh.comm)
        tdim = msh.topology.dim
        ncell = msh.topology.index_map(tdim).size_local
        self.n = int(V.dofmap.index_map.size_local * V.dofmap.index_map_bs)
        self.labels = list(labels)
        self.space_index = np.full(self.n, -1, np.int32)
        self.entity_dim = np.full(self.n, -1, np.int8)
        self.entity = np.full(self.n, -1, np.int64)
        self.cell_dofs: dict[str, np.ndarray] = {}
        conn = {}
        for d in range(tdim + 1):
            if d == tdim:
                conn[d] = np.arange(ncell)[:, None]
            else:
                msh.topology.create_connectivity(tdim, d)
                c = msh.topology.connectivity(tdim, d)
                conn[d] = np.asarray(c.array).reshape(-1, 3)[:ncell]  # triangles: 3 vertices, 3 edges
        X = msh.geometry.x[:, :2]
        mids = {}
        for d in range(tdim + 1):
            nent = msh.topology.index_map(d).size_local + msh.topology.index_map(d).num_ghosts
            if d < tdim:
                msh.topology.create_connectivity(d, tdim)
            g = np.asarray(entities_to_geometry(msh, d, np.arange(nent, dtype=np.int32), False))
            mids[d] = X[g[:, : d + 1]].mean(axis=1)
        if blocked:  # vector Lagrange, dof = 3 * node + component
            dm = V.dofmap
            bs = dm.index_map_bs
            subs = [(lab, dm, c, bs) for c, lab in enumerate(self.labels)]
        else:  # mixed space: one dofmap per subspace (indices in the parent numbering)
            subs = [(lab, V.sub(i).dofmap, None, 1) for i, lab in enumerate(self.labels)]
        for k, (lab, dm, comp, bs) in enumerate(subs):
            lay = dm.dof_layout
            cd = np.asarray(dm.list)[:ncell].astype(np.int64)
            cd = cd * bs + comp if comp is not None else cd
            self.cell_dofs[lab] = cd
            for d in range(tdim + 1):
                nloc = conn[d].shape[1]
                for j in range(nloc):
                    for loc in lay.entity_dofs(d, j):
                        g = cd[:, loc]
                        self.space_index[g] = k
                        self.entity_dim[g] = d
                        self.entity[g] = conn[d][:, j]
        self.coords = np.zeros((self.n, 2))
        for d in range(tdim + 1):
            sel = self.entity_dim == d
            self.coords[sel] = mids[d][self.entity[sel]]
        # constrained dofs: let every Dirichlet condition write its (zero) value into a vector of ones
        mask = np.ones(V.dofmap.index_map.size_local * V.dofmap.index_map_bs + V.dofmap.index_map.num_ghosts * V.dofmap.index_map_bs,
                       dtype=np.complex128)
        for bc in bcs:
            bc.set(mask)
        self.constrained = (mask[: self.n] == 0)
        self.free = np.flatnonzero(~self.constrained)

    @property
    def space(self) -> np.ndarray:
        return np.array(self.labels, dtype=object)[self.space_index]

    def of(self, label: str) -> np.ndarray:
        """Dof indices of one subspace (``"e_t"``, ``"e_z"``, ``"u_x"``, ...)."""
        return np.flatnonzero(self.space_index == self.labels.index(label))

    def counts(self) -> dict[str, int]:
        out = {lab: int((self.space_index == k).sum()) for k, lab in enumerate(self.labels)}
        out["total"] = self.n
        out["constrained"] = int(self.constrained.sum())
        out["free"] = int(len(self.free))
        return out

    def plot(self, ax=None, mesh: MeshData | None = None, path: str | None = None, **kw):
        """Dof positions coloured by subspace, constrained dofs as crosses."""
        from .plotting import plot_dofs

        return plot_dofs(self, mesh=mesh, ax=ax, path=path, **kw)

    def __repr__(self) -> str:
        return f"DofInfo({self.counts()})"


# =============================================================================== matrices
class Matrices:
    """Assembled FEM blocks as ``scipy.sparse.csr_matrix`` (complex), keyed ``K0, K1, K2, M``.

    ``kind`` is ``"optical"`` (parameter: wavelength) or ``"acoustic"`` (parameter: q).
    ``constrained`` marks the Dirichlet dofs; ``index`` maps rows of a reduced set back to full dofs.
    """

    def __init__(self, blocks: dict[str, Any], kind: str, parameter: dict[str, float], constrained: np.ndarray,
                 raw: bool = False, scales: dict[str, float] | None = None, index: np.ndarray | None = None):
        self.blocks = blocks
        self.kind = kind
        self.parameter = parameter
        self.constrained = constrained
        self.raw = raw
        self.scales = scales or {}
        self.index = np.arange(len(constrained)) if index is None else index

    def __getitem__(self, k: str):
        return self.blocks[k]

    def __iter__(self):
        return iter(self.blocks)

    def keys(self):
        return self.blocks.keys()

    def items(self):
        return self.blocks.items()

    @property
    def K0(self):
        return self.blocks["K0"]

    @property
    def K1(self):
        return self.blocks["K1"]

    @property
    def K2(self):
        return self.blocks["K2"]

    @property
    def M(self):
        return self.blocks["M"]

    @property
    def shape(self) -> tuple[int, int]:
        return self.K0.shape

    def stiffness(self, p: complex):
        """``K(p) = K0 + p K1 + p^2 K2`` (``p = beta`` for optics, ``q`` for acoustics)."""
        return self.K0 + p * self.K1 + (p * p) * self.K2

    def T(self, p: complex, lam: complex | None = None):
        """The pencil at a parameter: optics ``K0 + beta K1 + beta^2 K2 - k0^2 M`` (``lam = k0^2``,
        default the assembly wavelength's); acoustics ``K(q) - lambda M`` (``lam`` scaled ``Omega^2``)."""
        if lam is None:
            if self.kind != "optical":
                raise ValueError("acoustic T(q, lam) needs lam (scaled Omega^2, Matrices.scales)")
            lam = self.parameter["k0_per_um"] ** 2
        return self.stiffness(p) - lam * self.M

    def reduced(self) -> "Matrices":
        """The blocks restricted to the unconstrained dofs (what a generic eigensolver should see)."""
        free = np.flatnonzero(~self.constrained)
        blocks = {k: A[free][:, free].tocsr() for k, A in self.blocks.items()}
        return Matrices(blocks, self.kind, self.parameter, np.zeros(len(free), bool), self.raw, self.scales,
                        self.index[free])

    def restrict(self, x: np.ndarray) -> np.ndarray:
        """A full-length dof vector restricted to this set's rows."""
        return np.asarray(x)[self.index]

    def expand(self, x: np.ndarray, n: int | None = None) -> np.ndarray:
        """A vector on this set's rows put back into a full-length dof vector (zeros elsewhere)."""
        out = np.zeros(n or (int(self.index.max()) + 1 if len(self.index) else 0), dtype=np.complex128)
        out[self.index] = x
        return out

    def residual(self, mode) -> float:
        """Relative residual ``||T u|| / ||K(p) u||`` of an :class:`OpticalMode` / :class:`AcousticMode`
        (assembled at the same wavelength / for the same q)."""
        u = self.restrict(mode.vector)
        if self.kind == "optical":
            p, lam = mode.beta, mode.k0**2
        else:
            p, lam = mode.q, mode.eigenvalue_scaled
        Ku = self.stiffness(p) @ u
        r = Ku - lam * (self.M @ u)
        return float(np.linalg.norm(r) / max(np.linalg.norm(Ku), 1e-300))

    def quadratic_form(self, key: str, x: np.ndarray, y: np.ndarray | None = None) -> complex:
        """``y^H A x`` for a block (``y = x`` by default) with full-length dof vectors."""
        x = self.restrict(x)
        y = x if y is None else self.restrict(y)
        return complex(np.vdot(y, self.blocks[key] @ x))

    def spy(self, key: str = "K0", ax=None, path: str | None = None, **kw):
        from .plotting import plot_spy

        return plot_spy(self.blocks[key], ax=ax, path=path, title=key, **kw)

    def __repr__(self) -> str:
        nnz = {k: A.nnz for k, A in self.blocks.items()}
        return f"Matrices({self.kind}, n={self.shape[0]}, {self.parameter}, nnz={nnz}, raw={self.raw})"


# =============================================================================== modes
class _ModeBase:
    def __init__(self, sim, raw):
        self.sim = sim
        self.raw = raw  #: the solver's own mode object (capivarax.solver.Mode / elastic.ElasticMode)
        self._props: dict[str, Any] | None = None
        self._field = None

    @property
    def index(self) -> int:
        return self.raw.index

    @property
    def function(self):
        """The dolfinx Function holding the eigenvector."""
        return self.raw.u

    @property
    def vector(self) -> np.ndarray:
        """Eigenvector (copy) in the dof numbering of :class:`DofInfo` / :class:`Matrices`."""
        n = self.sim.dofs_count()
        return np.array(self.raw.u.x.array[:n], dtype=np.complex128)

    def parts(self) -> dict[str, np.ndarray]:
        """Eigenvector split by subspace (``e_t``, ``e_z`` or ``u_x``, ``u_y``, ``u_z``)."""
        d = self.sim.dofs
        v = self.vector
        return {lab: v[d.of(lab)] for lab in d.labels}

    def eval(self, x, y, components: Sequence[str] | str | None = None):
        """Field components at points (NaN outside the mesh), via :meth:`field`."""
        f = self.field()
        return f.eval(components or f.components, np.asarray(x, float), np.asarray(y, float))

    def plot(self, component: str | None = None, ax=None, path: str | None = None, **kw):
        """Map of a component or of ``|E|``, ``Sz``, ``|u|`` (:func:`capivarax.plotting.plot_field`)."""
        from .plotting import plot_field

        return plot_field(self.field(), component, ax=ax, path=path, **kw)

    def save(self, path: str) -> str:
        """Write the native FEM file (``capivarax-fem/1``, same as ``capivarax run``'s ``fem_*.npz``)."""
        np.savez_compressed(path, **self.field().data)
        return path


class OpticalMode(_ModeBase):
    """An optical eigenmode, normalised to unit power ``0.5 Re int (E x Z0 H*)_z dA = 1``."""

    def __init__(self, sim: "OpticalSimulation", raw, material_wavelength: float, driver: str):
        super().__init__(sim, raw)
        self.material_wavelength = material_wavelength
        self.driver = driver

    @property
    def wavelength(self) -> float:
        return self.raw.wavelength

    @property
    def k0(self) -> float:
        return self.raw.k0

    @property
    def beta(self) -> complex:
        return self.raw.beta

    @property
    def neff(self) -> complex:
        return self.raw.neff

    @property
    def residual(self) -> float:
        return self.raw.residual

    @property
    def properties(self) -> dict[str, Any]:
        """Scalars as in ``results.json`` (n_eff, losses, power fractions, A_eff, n_g, gamma, ...).
        The group index is computed for fixed-wavelength modes only."""
        if self._props is None:
            s = self.sim.solver
            s.set_wavelength(self.material_wavelength)
            p = s.mode_properties(self.raw, group_index=self.driver == "fixed_wavelength")
            self._props = _rescale_props(dict(p), self.sim.symmetry and self.sim.symmetry["factor"])
        return self._props

    def field(self):
        """E and Z0*H on the triangulation as a :class:`capivarax.femfield.FEMField` (in memory)."""
        if self._field is None:
            from .femfield import FEMField
            from .runner import fem_fields

            self.sim.solver.set_wavelength(self.material_wavelength)
            self._field = FEMField(fem_fields(self.sim.solver, self.raw, self.sim.symmetry))
        return self._field

    def expressions(self, physical: bool = True):
        """UFL expressions ``(E, Z0 H)`` for custom integrals with dolfinx (``sim.solver.dx``)."""
        self.sim.solver.set_wavelength(self.material_wavelength)
        return self.sim.solver.fields(self.raw.u, self.raw.beta, self.raw.k0, physical=physical)

    def __repr__(self) -> str:
        n = self.neff
        return f"OpticalMode({self.index}, wl={self.wavelength:.6g} um, neff={n.real:.8f}{n.imag:+.2e}j)"


class AcousticMode(_ModeBase):
    """An elastic eigenmode at axial wavenumber ``q`` (or azimuthal order in cylindrical coordinates)."""

    @property
    def q(self) -> float:
        """Eigen-parameter: axial wavenumber (1/um), or the azimuthal order ``m`` in cylindrical coordinates."""
        return self.raw.q

    @property
    def wavenumber(self) -> float:
        """Physical wavenumber (1/um): ``q``, or ``m / R_ref`` in cylindrical coordinates."""
        return self.raw.q * self.sim.solver.q_scale

    @property
    def omega(self) -> complex:
        return self.raw.omega_complex

    @property
    def frequency_GHz(self) -> float:
        return self.raw.frequency_GHz

    @property
    def eigenvalue_scaled(self) -> complex:
        return complex(self.raw.data["eigenvalue_scaled"])

    @property
    def residual(self) -> float:
        return self.raw.residual

    @property
    def properties(self) -> dict[str, Any]:
        """Scalars as in ``results.json`` (frequency, velocities, family, fractions, ...)."""
        if self._props is None:
            self.sim._restore(self.raw)
            self._props = dict(self.sim.solver.mode_properties(self.raw))
        return self._props

    @property
    def family(self) -> str:
        return self.properties["family"]

    def field(self):
        """Displacement u on the solid triangulation as a :class:`capivarax.femfield.FEMField`."""
        if self._field is None:
            from .femfield import FEMField
            from .runner import fem_displacement

            self._field = FEMField(fem_displacement(self.sim.solver, self.raw, self.properties))
        return self._field

    def __repr__(self) -> str:
        return f"AcousticMode({self.index}, q={self.q:.6g}, f={self.frequency_GHz:.6f} GHz)"


# =============================================================================== optics
class OpticalSimulation:
    """A live optical problem: mesh, spaces and solver built once, solved as often as needed.

    ``sim.solver`` is the :class:`capivarax.solver.OpticalModeSolver`, ``sim.bundle`` the mesh bundle
    (dolfinx mesh, cell and facet tags), ``sim.V`` the mixed function space.
    """

    labels = ("e_t", "e_z")

    def __init__(self, src: Any, base_dir: str | None = None, comm=None, pml: bool = True):
        from .runner import build_problem
        from .symmetry import apply_symmetry, check_tensors

        cfg, self.base_dir = _as_cfg(src, base_dir)
        self.input = cfg
        red, self.symmetry = apply_symmetry(cfg)
        self.cfg = red
        #: ``pml=False``: geometry.pml is left out of the optical operator (Brillouin: acoustic PML only)
        self.solver = build_problem(red, self.base_dir, comm=comm, pml=pml)
        s = self.solver
        scfg = red.get("solver", {}) or {}
        self.wavelength = _first(red.get("wavelength", red.get("wavelengths")))
        self.num_modes = int(scfg.get("num_modes", 4))
        self.n_target = scfg.get("n_target")
        if self.symmetry:
            wl0 = self.wavelength or float(scfg.get("material_wavelength", 1.55))
            check_tensors(self.symmetry["planes"], {r.name: s.region_eps(r, wl0) for r in s.regions})
            check_tensors(self.symmetry["planes"], {r.name: s.region_mu(r) for r in s.regions})
        self._mesh: MeshData | None = None
        self._dofs: DofInfo | None = None

    # ---- data structures -----------------------------------------------------------------------
    @property
    def bundle(self):
        return self.solver.bundle

    @property
    def V(self):
        return self.solver.V

    @property
    def mesh(self) -> MeshData:
        if self._mesh is None:
            self._mesh = MeshData.from_bundle(self.bundle)
        return self._mesh

    @property
    def dofs(self) -> DofInfo:
        if self._dofs is None:
            self._dofs = DofInfo(self.V, self.solver.bcs, self.labels, blocked=False)
        return self._dofs

    def dofs_count(self) -> int:
        im = self.V.dofmap.index_map
        return int(im.size_local * self.V.dofmap.index_map_bs)

    def info(self) -> dict[str, Any]:
        """Sizes and settings, as in the ``mesh`` and ``solver`` blocks of ``results.json``."""
        from .runner import _sub_dofs

        s, msh = self.solver, self.solver.mesh
        return {"num_cells": int(msh.topology.index_map(2).size_global),
                "num_dofs": int(self.V.dofmap.index_map.size_global * self.V.dofmap.index_map_bs),
                "num_dofs_transverse": _sub_dofs(self.V, 0), "num_dofs_longitudinal": _sub_dofs(self.V, 1),
                "num_constrained_dofs": int(sum(len(bc.dof_indices()[0]) for bc in s.bcs)),
                "element": {"family": s.settings.element_family, "degree": s.settings.degree},
                "geometric_order": int(msh.geometry.cmap.degree), "boundary": dict(s.settings.boundary),
                "transform": s.transform.describe(), "symmetry": self.symmetry,
                "regions": [r.name for r in s.regions]}

    def region(self, name: str):
        for r in self.solver.regions:
            if r.name == name:
                return r
        raise KeyError(f"no region {name!r}; regions: {[r.name for r in self.solver.regions]}")

    def permittivity(self, region: str, wavelength: float | None = None) -> np.ndarray:
        """Lab-frame relative permittivity tensor (3x3 complex) of a region."""
        return self.solver.region_eps(self.region(region), self._wl(wavelength))

    def tensors(self, wavelength: float | None = None) -> dict[str, dict[str, np.ndarray]]:
        """eps, mu and the rotation matrix of every region."""
        wl = self._wl(wavelength)
        s = self.solver
        return {r.name: {"eps": s.region_eps(r, wl), "mu": s.region_mu(r), "rotation": s.region_rotation(r),
                         "material": r.material} for r in s.regions}

    # ---- changes without remeshing ---------------------------------------------------------
    def set_material(self, region: str, material: str) -> "OpticalSimulation":
        """Change the material of a region in place (same mesh); next solve uses it."""
        if material not in self.solver.lib:
            raise KeyError(f"material {material!r} not in the library {self.solver.lib.names()}")
        self.region(region).material = material
        return self

    def set_orientation(self, region: str, orientation: Any) -> "OpticalSimulation":
        """Change the crystal orientation of a region in place (same mesh)."""
        self.solver.orientation_override[region] = orientation
        self.region(region)  # name check
        return self

    def define_material(self, name: str, spec: dict[str, Any]) -> "OpticalSimulation":
        """Add an inline material (same spec as ``materials.define``) to the live library."""
        from .materials import Material

        self.solver.lib.add(Material.from_dict(name, spec, base_dir=self.base_dir, source="python"))
        return self

    # ---- solving ----------------------------------------------------------------------------
    def _wl(self, wavelength: float | None) -> float:
        wl = wavelength if wavelength is not None else self.wavelength
        if wl is None:
            raise ValueError("give a wavelength (um): the input has none")
        return float(wl)

    def solve(self, wavelength: float | None = None, num_modes: int | None = None, n_target: float | None = None,
              backward: bool = False) -> list[OpticalMode]:
        """Modes at a fixed wavelength (um), ordered by decreasing Re n_eff (quadratic problem in beta)."""
        wl = self._wl(wavelength)
        nt = n_target if n_target is not None else self.n_target
        raw = self.solver.solve_wavelength(wl, int(num_modes or self.num_modes), nt, backward=backward)
        return [OpticalMode(self, md, wl, "fixed_wavelength") for md in raw]

    def solve_beta(self, beta: float | None = None, neff: float | None = None, material_wavelength: float | None = None,
                   num_modes: int | None = None, n_target: float | None = None) -> list[OpticalMode]:
        """Modes at a fixed real propagation constant ``beta`` (1/um), or ``beta = k0 neff`` at the
        material wavelength; materials are frozen at ``material_wavelength``."""
        mwl = self._wl(material_wavelength)
        if beta is None:
            if neff is None:
                raise ValueError("give beta (1/um) or neff")
            beta = 2 * np.pi / mwl * float(neff)
        nt = n_target if n_target is not None else self.n_target
        raw = self.solver.solve_beta(float(beta), mwl, int(num_modes or self.num_modes), nt)
        return [OpticalMode(self, md, mwl, "fixed_beta") for md in raw]

    def track(self, wavelengths: Iterable[float], start_mode: int = 0, num_modes: int = 6,
              n_target: float | None = None) -> list[OpticalMode]:
        """Follow one mode over wavelengths by maximum field overlap (as the dispersion run)."""
        nt = n_target if n_target is not None else self.n_target
        raw = self.solver.track(list(wavelengths), start_mode, num_modes, nt, props=False)
        return [OpticalMode(self, md, md.wavelength, "fixed_wavelength") for md in raw]

    def dispersion(self, wavelengths: Iterable[float], start_mode: int = 0, num_modes: int = 6,
                   n_target: float | None = None) -> dict[str, np.ndarray]:
        """Track a mode and return the dispersion table (beta_1..4, D, n_g, ...; :mod:`capivarax.dispersion`)."""
        from .dispersion import dispersion_table

        modes = self.track(wavelengths, start_mode, num_modes, n_target)
        ng = [m.properties["group_index"] for m in modes]
        tab = dispersion_table([m.wavelength for m in modes], [m.beta for m in modes], ng)
        return {k: np.asarray(v) for k, v in tab.items()}

    def kerr_overlaps(self, modes: Sequence[OpticalMode], quartets: Iterable[Sequence[int]] | None = None, *,
                      reference: int = 0, chi3_wavelength: float | None = None, radius_um: float | None = None,
                      length_um: float | None = None) -> dict[str, Any]:
        """Per-mode Kerr couplings of a comb, beyond the single ``g0`` of the Lugiato-Lefever equation.

        ``modes``: optical modes on this mesh (e.g. ``sim.track(...)``, one per comb line); ``quartets``:
        index tuples ``(mu, nu, eta, rho)`` into ``modes`` for the term ``a_nu a_eta a_rho*`` in the
        equation of ``a_mu`` (default: the diagonal ``(i, i, i, i)``).  Returns

        * ``K_per_W``: ``1/4 int n^2 n2 F dA`` with unit-power fields (complex; ``K_iiii = gamma_i/k0_i``),
          chi(3) frozen at ``chi3_wavelength`` (default: the reference mode's wavelength);
        * ``gamma_per_W_per_m``: ``k0_i K_iiii`` per mode, ``group_index``, ``omega_rad_per_s``, ``phase``;
        * with ``radius_um`` or ``length_um`` (ring as a straight guide of round trip ``L``):
          ``g_over_2pi_Hz = hbar sqrt(prod omega_i v_i) K / (2 pi c L)`` in photon-number units, its
          rank-1 estimate ``g_rank1_over_2pi_Hz = (prod g_iiii)^(1/4)`` and ``rank1_error = |g| / g_rank1 - 1``.

        The symmetric ``sqrt(prod omega_i v_i)`` prefactor conserves photon number; the diagonal equals
        ``hbar omega gamma v_g^2 / L``.  Selection rules (``nu + eta = mu + rho`` in mode number) are the
        caller's.  Modes need a group index: solve at fixed wavelength (``solve`` or ``track``).
        """
        from .dispersion import C0, HBAR

        modes = list(modes)
        if not modes:
            raise ValueError("kerr_overlaps needs at least one mode")
        quartets = [tuple(int(i) for i in q) for q in (quartets if quartets is not None
                                                        else [(i, i, i, i) for i in range(len(modes))])]
        for q in quartets:
            if len(q) != 4 or min(q) < 0 or max(q) >= len(modes):
                raise ValueError(f"quartet {q}: four indices into modes (0..{len(modes) - 1})")
        if any(m.driver != "fixed_wavelength" for m in modes):
            raise ValueError("kerr_overlaps needs modes solved at fixed wavelength (group index)")
        cwl = float(chi3_wavelength if chi3_wavelength is not None else modes[reference].material_wavelength)
        s = self.solver
        diag = sorted({i for q in quartets for i in q})
        K, phases = s.kerr_overlap_integrals([m.raw for m in modes], quartets + [(i, i, i, i) for i in diag],
                                             cwl, reference)
        factor = self.symmetry["factor"] if self.symmetry else 1
        K = K / factor
        Kq, Kd = K[: len(quartets)], dict(zip(diag, K[len(quartets):].real))
        omega = np.array([2 * np.pi * C0 / (m.wavelength * 1e-6) for m in modes])
        ng = np.array([m.properties["group_index"] for m in modes])
        k0 = omega / C0
        out: dict[str, Any] = {
            "quartets": np.array(quartets, int),
            "K_per_W": Kq,
            "omega_rad_per_s": omega,
            "group_index": ng,
            "phase": phases,
            "gamma_per_W_per_m": np.array([k0[i] * Kd[i] if i in Kd else np.nan for i in range(len(modes))]),
            "chi3_wavelength_um": cwl,
        }
        if radius_um is not None or length_um is not None:
            L = float(length_um) * 1e-6 if length_um is not None else 2 * np.pi * float(radius_um) * 1e-6
            wv = omega * C0 / ng  # omega_i v_i

            def g(q, k):
                return HBAR * np.sqrt(np.prod(wv[list(q)])) * k / (C0 * L) / (2 * np.pi)

            gq = np.array([g(q, k) for q, k in zip(quartets, Kq)])
            gd = {i: g((i, i, i, i), Kd[i]) for i in diag}
            r1 = np.array([np.prod([gd[i] for i in q]) ** 0.25 for q in quartets])
            out.update(round_trip_length_um=L * 1e6, g_over_2pi_Hz=gq, g_rank1_over_2pi_Hz=r1,
                       rank1_error=np.abs(gq) / r1 - 1)
        return out

    def overlap(self, a: OpticalMode, b: OpticalMode) -> float:
        """``|a^H M b| / sqrt(a^H M a  b^H M b)`` with the mass matrix at ``a``'s wavelength (same mesh)."""
        self.solver.assemble(a.material_wavelength)
        return self.solver.overlap(a.raw.u, b.raw.u)

    # ---- matrices ---------------------------------------------------------------------------
    def matrices(self, wavelength: float | None = None, raw: bool = False) -> Matrices:
        """K0, K1, K2, M at a wavelength (materials and PML evaluated there) as scipy CSR."""
        from dolfinx.fem.petsc import assemble_matrix

        _serial(self.solver.mesh.comm)
        wl = self._wl(wavelength)
        s = self.solver
        if raw:
            s.set_wavelength(wl)
            blocks = {}
            for k, f in s._forms.items():
                A = assemble_matrix(f)
                A.assemble()
                blocks[k] = _petsc_to_scipy(A)
                A.destroy()
        else:
            blocks = {k: _petsc_to_scipy(A) for k, A in s.assemble(wl).items()}
        con = np.zeros(blocks["K0"].shape[0], bool) if raw else self.dofs.constrained.copy()
        return Matrices(blocks, "optical", {"wavelength_um": wl, "k0_per_um": 2 * np.pi / wl}, con, raw)

    # ---- other physics on the same mesh -------------------------------------------------------
    def acoustic(self, settings: dict[str, Any] | None = None) -> "AcousticSimulation":
        """Elastic problem on this mesh (solid regions); ``settings`` as ``acoustic_solver``."""
        if self.symmetry:
            raise ValueError("acoustics does not support geometry.symmetry yet")
        if settings is None:
            settings = self.cfg.get("acoustic_solver") or {}
        return AcousticSimulation(self.cfg, self.base_dir, bundle=self.bundle, library=self.solver.lib,
                                  settings=settings)

    def __repr__(self) -> str:
        i = self.info()
        return (f"OpticalSimulation({self.input.get('name', '')!r}, {i['num_cells']} cells, {i['num_dofs']} dofs, "
                f"{i['element']['family']}{i['element']['degree']}, wl={self.wavelength})")


# =============================================================================== acoustics
class AcousticSimulation:
    """A live elastic problem (``physics: acoustic``); ``sim.solver`` is the
    :class:`capivarax.elastic.ElasticModeSolver`.  Void regions (no elastic data) are not meshed:
    ``sim.mesh`` is the solid sub-mesh, ``sim.full_mesh`` the whole cross-section."""

    labels = ("u_x", "u_y", "u_z")

    def __init__(self, src: Any, base_dir: str | None = None, comm=None, bundle=None, library=None,
                 settings: dict[str, Any] | None = None):
        from .elastic import ElasticModeSolver, ElasticSettings
        from .runner import _library, build_elastic_problem

        cfg, self.base_dir = _as_cfg(src, base_dir)
        self.input = self.cfg = cfg
        if settings is None:
            settings = cfg.get("solver") if str(cfg.get("physics", "")).lower() == "acoustic" else cfg.get("acoustic_solver")
            settings = settings or {}
        if bundle is None:
            sub = {**cfg, "solver": settings}
            self.solver = build_elastic_problem(sub, self.base_dir, comm=comm)
        else:
            self.solver = ElasticModeSolver(bundle, library or _library(cfg, self.base_dir), ElasticSettings.from_dict(settings))
        self.num_modes = int(settings.get("num_modes", 8))
        wn = cfg.get("azimuthal_order") if self.solver.cyl is not None else cfg.get("wavenumber", cfg.get("wavenumbers"))
        self.q = _first(wn) if wn is not None else None
        self._mesh = self._full = self._dofs = None
        self._last_target: dict[float, float | None] = {}

    @property
    def bundle(self):
        return self.solver.bundle

    @property
    def V(self):
        return self.solver.V

    @property
    def mesh(self) -> MeshData:
        """The solid triangulation the elastic problem lives on."""
        if self._mesh is None:
            s = self.solver
            self._mesh = MeshData(s.mesh, s.cell_tags, s.solid_regions, self.bundle.edges, s.parent_cells)
        return self._mesh

    @property
    def full_mesh(self) -> MeshData:
        if self._full is None:
            self._full = MeshData.from_bundle(self.bundle)
        return self._full

    @property
    def dofs(self) -> DofInfo:
        if self._dofs is None:
            self._dofs = DofInfo(self.V, self.solver.bcs, self.labels, blocked=True)
        return self._dofs

    def dofs_count(self) -> int:
        return int(self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs)

    def info(self) -> dict[str, Any]:
        s = self.solver
        return {"num_cells_solid": int(s.mesh.topology.index_map(2).size_global), "num_dofs": s.num_dofs(),
                "num_constrained_dofs": s.num_constrained_dofs(), "element": {"family": "Lagrange", "degree": s.settings.degree},
                "solid_regions": [r.name for r in s.solid_regions], "void_regions": [r.name for r in s.void_regions],
                "boundary": dict(s.settings.boundary), "pml": s.pml is not None, "cylindrical": s.cyl is not None,
                "scales": self.scales()}

    def scales(self) -> dict[str, float]:
        s = self.solver
        return {"stiffness_ref_Pa": float(s.c_ref), "density_ref_kg_per_m3": float(s.rho_ref),
                "omega_scale_rad_per_s": float(s.omega_scale)}

    def stiffness(self, region: str) -> np.ndarray:
        """Lab-frame 6x6 Voigt stiffness (Pa) of a solid region."""
        for r in self.solver.solid_regions:
            if r.name == region:
                return self.solver.region_stiffness(r)
        raise KeyError(f"no solid region {region!r}")

    def set_orientation(self, region: str, orientation: Any) -> "AcousticSimulation":
        """Change a region's crystal orientation in place (same mesh)."""
        self.solver.orientation_override[region] = orientation
        self.solver._fill_materials()
        return self

    def set_material(self, region: str, material: str) -> "AcousticSimulation":
        """Change the material of a solid region in place (it must stay solid)."""
        from .elastic import is_solid

        if not is_solid(self.solver.lib[material]):
            raise ValueError(f"{material!r} has no elastic data; changing solid/void needs a new simulation")
        for r in self.solver.solid_regions:
            if r.name == region:
                r.material = material
                self.solver._fill_materials()
                return self
        raise KeyError(f"no solid region {region!r}")

    def _q(self, q: float | None) -> float:
        q = q if q is not None else self.q
        if q is None:
            raise ValueError("give q (axial wavenumber, 1/um; azimuthal order in cylindrical coordinates)")
        return float(q)

    def solve(self, q: float | None = None, num_modes: int | None = None,
              frequency_target_GHz: float | None = None) -> list[AcousticMode]:
        """Modes at axial wavenumber ``q`` (1/um; azimuthal order ``m`` in cylindrical coordinates),
        ordered by frequency."""
        q = self._q(q)
        raw = self.solver.solve_wavenumber(q, int(num_modes or self.num_modes), frequency_target_GHz)
        self._last_target[q] = frequency_target_GHz
        for md in raw:
            md.data["_target"] = frequency_target_GHz
        return [AcousticMode(self, md) for md in raw]

    def _restore(self, md) -> None:
        """Boundary conditions and PML of the mode's q (post-processing after other solves)."""
        s = self.solver
        s.set_order(md.q)
        if s.pml is not None:
            qp = md.q * s.q_scale
            ft = md.data.get("_target")
            ft = ft if ft is not None else s.settings.frequency_target_GHz
            s.set_pml(qp, s._target_omega(qp, ft))
        s.assemble()

    def matrices(self, q: float | None = None, raw: bool = False,
                 frequency_target_GHz: float | None = None) -> Matrices:
        """K0, K1, K2, M as scipy CSR (scaled units, ``Matrices.scales``).  ``q`` matters only for
        the axis conditions (cylindrical) and the PML strength."""
        from dolfinx.fem.petsc import assemble_matrix

        _serial(self.solver.mesh.comm)
        s = self.solver
        q = self._q(q) if (q is not None or self.q is not None) else 0.0
        s.set_order(q)
        if s.pml is not None:
            qp = q * s.q_scale
            ft = frequency_target_GHz if frequency_target_GHz is not None else s.settings.frequency_target_GHz
            s.set_pml(qp, s._target_omega(qp, ft))
        if raw:
            blocks = {}
            for k, f in s._forms.items():
                A = assemble_matrix(f)
                A.assemble()
                blocks[k] = _petsc_to_scipy(A)
                A.destroy()
            con = np.zeros(blocks["K0"].shape[0], bool)
        else:
            blocks = {k: _petsc_to_scipy(A) for k, A in s.assemble().items()}
            self._dofs = None  # axis conditions depend on the order
            con = self.dofs.constrained.copy()
        return Matrices(blocks, "acoustic", {"q": q, "wavenumber_per_um": q * s.q_scale}, con, raw, self.scales())

    def __repr__(self) -> str:
        i = self.info()
        return f"AcousticSimulation({self.input.get('name', '')!r}, {i['num_cells_solid']} solid cells, {i['num_dofs']} dofs)"


# =============================================================================== Brillouin
class BrillouinSimulation:
    """Brillouin gain between optical modes through acoustic modes on the same mesh.

    >>> b = api.brillouin(model)                       # or BrillouinSimulation(opt_sim)
    >>> res = b.run(pump=0, stokes=0, scattering="backward", num_acoustic=30)
    >>> res["couplings"][k]["gain_peak_per_W_per_m"]; b.spectrum(f_GHz, res["couplings"])
    >>> b.modal_spectrum(f_GHz, res)                   # left/right (bi-orthogonal) modal sum
    >>> d = b.driven(f_GHz, res)                       # driven acoustic problem, no modes
    >>> g = b.gain(res, method="auto", compare=True)   # one method (brillouin.method), lines, warnings
    >>> g.plot(path="gain.png"); g.lines_frame(); g.warnings
    >>> b.maps(res["pump"], res["stokes"], res["acoustic"][k])   # FEMField of the integrands

    ``geometry.pml`` acts on the acoustic problem only (leaky elastic modes); loss is set by
    ``brillouin.mechanical_q`` (uniform loss tangent), ``brillouin.viscosity`` (material tensors) or
    the arguments of :meth:`run`.
    """

    def __init__(self, src: Any, base_dir: str | None = None, acoustic_settings: dict[str, Any] | None = None):
        from .brillouin import BrillouinCoupling

        cfg = src.input if isinstance(src, OpticalSimulation) else _as_cfg(src, base_dir)[0]
        geo = cfg.get("geometry") or {}
        for key in ("twist", "symmetry", "coordinates"):
            if geo.get(key):
                raise ValueError(f"Brillouin does not support geometry.{key} yet")
        if (cfg.get("solver") or {}).get("transform"):
            raise ValueError("Brillouin does not support solver.transform")
        if isinstance(src, OpticalSimulation) and not src.solver.transform.is_identity():
            raise ValueError("Brillouin: the optical problem must have no PML (the PML of geometry.pml acts on the "
                             "acoustic problem only); build it with OpticalSimulation(src, pml=False) or pass the model")
        self.optical = src if isinstance(src, OpticalSimulation) else OpticalSimulation(src, base_dir, pml=False)
        self.acoustic = self.optical.acoustic(acoustic_settings)
        self.coupling_solver = BrillouinCoupling(self.optical.solver, self.acoustic.solver)
        b = self.optical.cfg.get("brillouin") or {}
        qm = b.get("mechanical_q", 1000.0)
        self.defaults = {"scattering": str(b.get("scattering", "backward")).lower(), "pump": int(b.get("pump_mode", 0)),
                         "stokes": int(b.get("stokes_mode", 0)), "mechanical_q": None if qm is None else float(qm),
                         "viscosity": bool(b.get("viscosity", False)),
                         "viscosity_frequency_GHz": b.get("viscosity_frequency_GHz"),
                         "num_acoustic": int((self.optical.cfg.get("acoustic_solver") or {}).get("num_modes", 40))}

    def stokes_mode(self, mode: OpticalMode, scattering: str = "backward", how: str = "auto") -> OpticalMode:
        """The Stokes field for a forward mode: itself (forward), its z-mirror image or the solved
        backward mode of the same index (backward)."""
        s = self.optical.solver
        if scattering.startswith("f"):
            return mode
        sym = s.z_mirror_symmetric(mode.wavelength)
        how = ("mirror" if sym else "solve") if how == "auto" else how
        if how == "mirror":
            if not sym:
                raise ValueError("mirror Stokes field needs z-mirror-symmetric media; use how='solve'")
            return OpticalMode(self.optical, s.mirror_mode(mode.raw), mode.material_wavelength, mode.driver)
        bwd = self.optical.solve(mode.wavelength, max(self.optical.num_modes, mode.index + 1), backward=True)
        return bwd[mode.index]

    def wavenumber(self, pump: OpticalMode, stokes: OpticalMode) -> float:
        """Phase-matched acoustic wavenumber ``q = beta_p - beta_s`` (signed beta_s; 1/um)."""
        return float(pump.beta.real - stokes.beta.real)

    def coupling(self, pump: OpticalMode, stokes: OpticalMode, amode: AcousticMode,
                 mechanical_q: float | None = None) -> dict[str, Any]:
        """Overlaps (photoelastic, roto-optic, moving boundary, per component) and the energy-normalised
        gain of one triplet (:meth:`capivarax.brillouin.BrillouinCoupling.coupling`); :meth:`run` adds
        the left/right numbers."""
        self.optical.solver.set_wavelength(pump.material_wavelength)
        amode.properties  # noqa: B018  (sets the family label used in the record)
        qm = mechanical_q if mechanical_q is not None else self.defaults["mechanical_q"]
        return self.coupling_solver.coupling(pump.raw, stokes.raw, amode.raw,
                                             mechanical_q=float("inf") if qm is None else qm)

    _UNSET = object()

    def run(self, wavelength: float | None = None, pump: int | None = None, stokes: int | None = None,
            scattering: str | None = None, num_acoustic: int | None = None, mechanical_q: Any = _UNSET,
            frequency_target_GHz: float | None = None, viscosity: bool | None = None,
            viscosity_frequency_GHz: float | None = None) -> dict[str, Any]:
        """Optical modes, Stokes field, phase-matched acoustic modes and every coupling.

        Loss: ``mechanical_q`` (uniform loss tangent; ``None`` = none), ``viscosity=True`` (material
        viscosity tensors at ``viscosity_frequency_GHz``, default the frequency target) and the
        acoustic PML of the geometry (radiation).

        Returns ``{"optical": [...], "pump", "stokes", "q", "acoustic": [...], "couplings": [...],
        "analysis": {...}}`` (zero-frequency rigid-body modes are skipped): ``couplings`` are the
        records of ``results.json`` including the left/right (bi-orthogonal) gain of every mode,
        ``analysis`` the arrays of :meth:`capivarax.brillouin.BrillouinCoupling.modal_analysis` used
        by :meth:`modal_spectrum`."""
        d = self.defaults
        sc = (scattering or d["scattering"]).lower()
        ip = d["pump"] if pump is None else int(pump)
        is_ = d["stokes"] if stokes is None else int(stokes)
        n = max(self.optical.num_modes, ip + 1, is_ + 1)
        fwd = self.optical.solve(wavelength, n)
        if max(ip, is_) >= len(fwd):
            raise RuntimeError(f"only {len(fwd)} optical modes found")
        p = fwd[ip]
        s = self.stokes_mode(fwd[is_], sc)
        q = self.wavenumber(p, s)
        qm = d["mechanical_q"] if mechanical_q is self._UNSET else mechanical_q
        visc = d["viscosity"] if viscosity is None else bool(viscosity)
        fv = viscosity_frequency_GHz or d["viscosity_frequency_GHz"] or frequency_target_GHz
        self.coupling_solver.set_loss(qm, visc, fv)
        am = self.acoustic.solve(q, int(num_acoustic or d["num_acoustic"]), frequency_target_GHz)
        am = [a for a in am if a.frequency_GHz >= 1e-6 * max(abs(q), 1.0) and a.raw.omega > 0]
        self.optical.solver.set_wavelength(p.material_wavelength)
        self.acoustic.solver.left_vectors([a.raw for a in am])  # cached: group velocities and the analysis reuse them
        for a in am:
            a.properties  # noqa: B018  (family labels of the records)
        cps, an = self.coupling_solver.couplings(p.raw, s.raw, [a.raw for a in am], qm)
        return {"optical": fwd, "pump": p, "stokes": s, "q": q, "acoustic": am, "couplings": cps, "analysis": an}

    @staticmethod
    def spectrum(f_GHz, couplings: list[dict[str, Any]], mechanical_q: float | None = None) -> np.ndarray:
        """Total gain G(f) in 1/(W m): sum of Lorentzians with energy-normalised overlaps (each mode's
        own total Q unless ``mechanical_q`` is given)."""
        from .brillouin import gain_spectrum

        return gain_spectrum(f_GHz, couplings, mechanical_q)

    @staticmethod
    def modal_spectrum(f_GHz, result: dict[str, Any], modes=None) -> np.ndarray:
        """Gain G(f) in 1/(W m) from the left/right modal expansion of :meth:`run` (complex residues:
        leaky and overlapping lines interfere as in the driven problem).  ``modes``: positions in
        ``result["analysis"]`` to keep."""
        from .brillouin import modal_gain_spectrum

        return modal_gain_spectrum(f_GHz, result["analysis"] if "analysis" in result else result, modes)

    def driven_grid(self, result: dict[str, Any], start_GHz: float, stop_GHz: float, points: int = 101, **kw) -> np.ndarray:
        """Frequencies for :meth:`driven`: uniform samples plus clusters around every significant line."""
        return self.coupling_solver.driven_grid(result["analysis"], start_GHz, stop_GHz, points, **kw)

    def driven(self, f_GHz, result: dict[str, Any], fields_at=None) -> dict[str, Any]:
        """Gain from the driven acoustic problem at the frequencies ``f_GHz`` (one sparse LU each):
        ``[(1 - i/Q) K(q) - i Omega V(q) - Omega^2 M] u = f_opt`` with the loss settings and PML of the
        last :meth:`run` (``result``), ``G = 2 omega Im<f_opt, u> / (P_p P_s)``.  Returns
        ``{"frequency_GHz", "gain_per_W_per_m", "fields"}``; ``fields_at`` keeps the displacement at
        those frequencies as :class:`FEMField` objects (``u_x, u_y, u_z`` in um for ``P_p P_s = 1 W^2``)."""
        self.optical.solver.set_wavelength(result["pump"].material_wavelength)
        out = self.coupling_solver.driven_spectrum(result["pump"].raw, result["stokes"].raw, result["q"], f_GHz, fields_at)
        if out["fields"]:
            from .elastic import ElasticMode
            from .femfield import FEMField
            from .runner import fem_displacement

            ws = self.acoustic.solver
            out["fields"] = {f: FEMField(fem_displacement(ws, ElasticMode(-1, result["q"], 2e9 * np.pi * f, 0.0, u)))
                             for f, u in out["fields"].items()}
        return out

    def gain(self, result: dict[str, Any], method: str | None = None, start_GHz: float | None = None,
             stop_GHz: float | None = None, points: int | None = None, driven_points: int | None = None,
             compare: bool | Sequence[str] = False, driven_below_q: float | None = None) -> "GainSpectrum":
        """The gain spectrum of a :meth:`run` with one method, as ``capivarax run`` reports it in
        ``results.json`` (``brillouin.gain_spectrum``).

        ``method``: ``"energy"`` (energy-normalised Lorentzians), ``"modal"`` (left/right sum with complex
        residues), ``"driven"`` (driven acoustic problem, one sparse LU per frequency on
        :meth:`driven_grid`) or ``"auto"`` (:func:`capivarax.brillouin.choose_method`: energy for a
        Hermitian problem, driven if a significant line has ``Q < driven_below_q``, modal otherwise).
        Defaults come from the input's ``brillouin`` block (``method``, ``spectrum``, ``driven``,
        ``driven_below_q``).  The range defaults to 0.95-1.05 x the span of the modes.  ``compare``:
        also compute the other methods (``True`` = all three, or a list) for :meth:`GainSpectrum.plot`.

        Returns a :class:`GainSpectrum`: ``frequency_GHz``, ``gain_per_W_per_m``, ``method``, ``reason``,
        ``lines`` (per mode: complex resonance, ``quality_factor``, ``linewidth_MHz``, peak and
        dispersive gain ``G^`` = the residue in gain units, ``residue_ratio``), ``warnings``
        (overlapping lines, low-Q lines, optical force inside the PML, ...) and ``curves``."""
        from .brillouin import choose_method, gain_diagnostics, gain_lines, gain_warnings

        b = self.optical.cfg.get("brillouin") or {}
        sp = b.get("spectrum") or {}
        dcfg = b.get("driven") if isinstance(b.get("driven"), dict) else {}
        an, cps = result["analysis"], result["couplings"]
        fs = np.asarray(an["frequency_GHz"], float)
        lo = float(start_GHz if start_GHz is not None else sp.get("start_GHz", max(fs.min() * 0.95, 0.0)))
        hi = float(stop_GHz if stop_GHz is not None else sp.get("stop_GHz", fs.max() * 1.05))
        npts = int(points or sp.get("points", 4001))
        low_q = float(driven_below_q if driven_below_q is not None else b.get("driven_below_q", 50.0))
        req = (method or b.get("method", "auto")).lower()
        diag = gain_diagnostics(an, not self.acoustic.solver.nonhermitian, range_GHz=(lo, hi), low_q=low_q)
        used, reason = choose_method(req, diag)
        want = {used}
        if compare:
            want |= {"energy", "modal", "driven"} if compare is True else {str(c).lower() for c in compare}
        f = np.linspace(lo, hi, npts)
        curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if "energy" in want:
            curves["energy"] = (f, self.spectrum(f, cps))
        if "modal" in want:
            curves["modal"] = (f, self.modal_spectrum(f, result))
        if "driven" in want:
            fd = self.driven_grid(result, float(dcfg.get("start_GHz", lo)), float(dcfg.get("stop_GHz", hi)),
                                  int(driven_points or dcfg.get("points", 101)), per_line=int(dcfg.get("per_line", 15)))
            curves["driven"] = (fd, self.driven(fd, result)["gain_per_W_per_m"])
        fsel, Gsel = curves[used]
        warns = gain_warnings(used, diag, an, (lo, hi), check_top=stop_GHz is not None or "stop_GHz" in sp)
        return GainSpectrum(fsel, Gsel, used, req, reason, gain_lines(an, cps), warns, curves, diag)

    def maps(self, pump: OpticalMode, stokes: OpticalMode, amode: AcousticMode):
        """Integrand and permittivity-change maps of one triplet as a :class:`FEMField`
        (``deps_pe_*``, ``f_pe_*``, ``f_ro_*``, ...; same as ``fem_overlap_*.npz``)."""
        from .femfield import FEMField
        from .runner import overlap_maps

        rec = self.coupling(pump, stokes, amode)
        return FEMField(overlap_maps(self.coupling_solver, amode.raw, rec))


class GainSpectrum:
    """A Brillouin gain spectrum with the method that made it (:meth:`BrillouinSimulation.gain`).

    ``frequency_GHz``, ``gain_per_W_per_m`` (1/(W m)), ``method`` (used), ``requested``, ``reason``,
    ``lines`` (one dict per acoustic resonance: ``frequency_GHz``, ``frequency_imag_GHz``,
    ``quality_factor``, ``linewidth_MHz``, ``gain_peak_per_W_per_m`` = ``Re G^``,
    ``gain_dispersive_per_W_per_m`` = ``Im G^``, ``gain_peak_energy_per_W_per_m``, ``residue_ratio``,
    ``fano_asymmetry``), ``warnings`` (strings), ``curves`` ({method: (f, G)}) and ``diagnostics``."""

    def __init__(self, f, G, method, requested, reason, lines, warnings, curves, diagnostics):
        self.frequency_GHz = np.asarray(f, float)
        self.gain_per_W_per_m = np.asarray(G, float)
        self.method, self.requested, self.reason = method, requested, reason
        self.lines, self.warnings, self.curves, self.diagnostics = lines, warnings, curves, diagnostics

    @property
    def peak(self) -> tuple[float, float]:
        """(frequency in GHz, gain in 1/(W m)) of the largest sample."""
        k = int(np.argmax(self.gain_per_W_per_m))
        return float(self.frequency_GHz[k]), float(self.gain_per_W_per_m[k])

    def lines_frame(self):
        """:attr:`lines` as a pandas DataFrame (complex ``residue_ratio`` kept as complex)."""
        import pandas as pd

        return pd.DataFrame(self.lines)

    def to_dict(self) -> dict[str, Any]:
        """The ``brillouin.gain_spectrum`` record of ``results.json`` plus method, lines and warnings."""
        f0, g0 = self.peak
        return {"method": self.method, "requested": self.requested, "reason": self.reason,
                "frequency_GHz": self.frequency_GHz.tolist(), "gain_per_W_per_m": self.gain_per_W_per_m.tolist(),
                "peak_frequency_GHz": f0, "peak_gain_per_W_per_m": g0, "warnings": list(self.warnings),
                "lines": [{k: ([v.real, v.imag] if isinstance(v, complex) else v) for k, v in ln.items()}
                          for ln in self.lines]}

    def plot(self, ax=None, path: str | None = None, log: bool = False, lines: bool = True):
        """Every computed curve (the method used drawn thick) and, with ``lines``, a marker per resonance
        at its peak gain ``Re G^``."""
        from .plotting import plot_gain

        return plot_gain(self, ax=ax, path=path, log=log, lines=lines)

    def __repr__(self) -> str:
        f0, g0 = self.peak
        return (f"GainSpectrum({self.method}, {len(self.frequency_GHz)} points, peak {g0:.4g} 1/(W m) at "
                f"{f0:.5f} GHz, {len(self.warnings)} warning(s))")


# =============================================================================== chi2
class Chi2Simulation:
    """Second-order overlaps (SHG, SFG, DFG, SPDC) between modes of one guide (:mod:`capivarax.chi2`).

    >>> c = api.chi2(model)
    >>> res = c.run("shg", 1.55, num_modes=6)                 # every combination of the modes
    >>> best = res["couplings"][0]                            # sorted by kappa
    >>> best["eta_qpm_percent_per_W_cm2"], best["qpm_period_um"], best["crystal_components"]["d33"]
    >>> b = c.dispersion(0.74, 1.65, points=21, num_modes=6)  # branches linked by field overlap
    >>> t = c.tuning(res, best, b, length_mm=5)               # phase matching against wavelength
    """

    def __init__(self, src: Any, base_dir: str | None = None):
        from .chi2 import Chi2Coupling

        self.optical = src if isinstance(src, OpticalSimulation) else OpticalSimulation(src, base_dir)
        if self.optical.symmetry:
            raise ValueError("chi2 does not support geometry.symmetry yet")
        self.coupler = Chi2Coupling(self.optical.solver)

    def coupling(self, m1: OpticalMode, m2: OpticalMode, m3: OpticalMode, process: str = "shg",
                 qpm: dict[str, Any] | None = None, length_mm: float = 10.0) -> dict[str, Any]:
        """The record of one triplet with ``omega_3 = omega_1 + omega_2`` (keys as in ``results.json``;
        components as complex numbers).  In SHG give the same mode twice for one-mode pumping."""
        w = (m1.wavelength, m2.wavelength, m3.wavelength)
        if abs(1 / w[0] + 1 / w[1] - 1 / w[2]) > 1e-9 / w[2]:
            raise ValueError(f"the wavelengths {w} um do not conserve energy (1/l3 = 1/l1 + 1/l2)")
        c = self.coupler
        T = c.products([c.fields(m1.raw)], [c.fields(m2.raw)], [c.fields(m3.raw)])[:, 0, 0, 0]
        return c.record(T, (m1.raw, m2.raw, m3.raw), w, process, qpm, length_mm)

    def run(self, process: str = "shg", wavelength: float | None = None, signal: float | None = None,
            num_modes: int | None = None, qpm: dict[str, Any] | None = None, length_mm: float = 10.0) -> dict[str, Any]:
        """Modes at the wavelengths of the process and every coupling, strongest first:
        ``{"process", "wavelengths_um", "roles", "modes": (list1, list2, list3), "couplings"}``.
        ``wavelength`` / ``signal`` as in :func:`capivarax.chi2.process_waves`."""
        from .chi2 import ROLES, process_waves

        waves = process_waves(process, self.optical._wl(wavelength), signal)
        at = {w: self.optical.solve(w, num_modes) for w in sorted(set(waves))}
        lists = tuple(at[w] for w in waves)
        recs = self.coupler.couplings([[m.raw for m in l] for l in lists], waves, process, qpm, length_mm)
        recs.sort(key=lambda r: -r["kappa_per_sqrtW_cm"])
        return {"process": process, "wavelengths_um": waves, "roles": ROLES[process], "modes": lists, "couplings": recs}

    def dispersion(self, start_um: float, stop_um: float, points: int = 21, num_modes: int | None = None,
                   verbose: bool = False) -> list[dict[str, list]]:
        """Dispersion tables (n_eff, n_g, beta_2, ...) of every mode branch on a grid uniform in frequency."""
        from .chi2 import _ModeSampler, branch_table, track_branches

        wl = 1 / np.linspace(1 / stop_um, 1 / start_um, int(points))
        sam = _ModeSampler(self.optical.solver, [r["tag"] for r in self.coupler.regions])
        br, _ = track_branches(self.optical.solver, wl, int(num_modes or self.optical.num_modes), self.optical.n_target,
                               sam, verbose=verbose)
        return [branch_table(b) for b in br]

    @staticmethod
    def tuning(result: dict[str, Any], coupling: dict[str, Any], branches: list[dict[str, list]], length_mm: float = 10.0,
               period_um: float | None = None, order: int = 1, duty: float = 0.5, **kw) -> dict[str, Any]:
        """:func:`capivarax.chi2.tuning_curve` of a coupling of :meth:`run` on the tables of
        :meth:`dispersion` (the branch of every wave: nearest n_eff at its wavelength)."""
        from .chi2 import C0, branch_beta, qpm_factor, tuning_curve

        waves, p = result["wavelengths_um"], result["process"]
        tabs = []
        for wl, n in zip(waves, coupling["neff"]):
            w = 2 * np.pi * C0 / (wl * 1e-6)
            d = [abs(float(branch_beta(t)(w)) * C0 / w - n) if len(t["wavelength_um"]) > 1 else np.nan for t in branches]
            if not np.isfinite(d).any() or np.nanmin(d) > 2e-3:
                raise ValueError(f"no branch passes through n_eff = {n:.5f} at {wl:g} um")
            tabs.append(branches[int(np.nanargmin(d))])
        pump, sig = {"shg": (waves[0], None), "sfg": (waves[0], waves[1])}.get(p, (waves[2], waves[0]))
        return tuning_curve(p, tabs, pump, sig, coupling["kappa_per_sqrtW_cm"] * qpm_factor(order, duty), length_mm,
                            period_um, order, **kw)

    def maps(self, m1: OpticalMode, m2: OpticalMode, m3: OpticalMode, process: str = "shg"):
        """Integrands of one triplet as a :class:`FEMField` (``f_d11`` ... crystal axes, ``fl_d11`` ... lab axes)."""
        from .chi2 import integrand_maps, kappa_scale
        from .femfield import FEMField

        rec = self.coupling(m1, m2, m3, process)
        regs = [{"tag": r["tag"], "rotation": r["R"], "d_crystal_pm_per_V": r["d"]} for r in self.coupler.regions]
        scale = kappa_scale(process, (m1.wavelength, m2.wavelength, m3.wavelength), process == "shg" and m1.index == m2.index)
        return FEMField(integrand_maps(m1.field(), m2.field(), m3.field(), regs, scale, complex(*rec["phase"])))


# =============================================================================== constructors
def optical(src: Any, base_dir: str | None = None, comm=None) -> OpticalSimulation:
    """Live optical simulation from a :class:`~capivarax.builder.Model`, an input dict or a YAML path."""
    return OpticalSimulation(src, base_dir, comm)


def acoustic(src: Any, base_dir: str | None = None, comm=None, settings: dict[str, Any] | None = None) -> AcousticSimulation:
    """Live elastic simulation (settings from ``solver`` for ``physics: acoustic``, else ``acoustic_solver``)."""
    return AcousticSimulation(src, base_dir, comm, settings=settings)


def brillouin(src: Any, base_dir: str | None = None, acoustic_settings: dict[str, Any] | None = None) -> BrillouinSimulation:
    """Optics + acoustics on one mesh with the coupling integrals."""
    return BrillouinSimulation(src, base_dir, acoustic_settings)


def chi2(src: Any, base_dir: str | None = None) -> Chi2Simulation:
    """Second-order overlaps (SHG, SFG, DFG, SPDC) between the modes of one guide."""
    return Chi2Simulation(src, base_dir)


def load(src: Any, base_dir: str | None = None):
    """The simulation matching the input's ``physics`` (optical, acoustic, brillouin or chi2)."""
    cfg, bd = _as_cfg(src, base_dir)
    phys = str(cfg.get("physics", "optical")).lower()
    if phys == "acoustic":
        return AcousticSimulation(cfg, bd)
    if phys == "brillouin":
        return BrillouinSimulation(cfg, bd)
    if phys == "chi2":
        return Chi2Simulation(cfg, bd)
    return OpticalSimulation(cfg, bd)


# =============================================================================== sweeps
def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix or "value"] = d
    return out


def _scalar(v: Any) -> bool:
    return isinstance(v, (int, float, complex, np.number, bool, np.bool_)) or (isinstance(v, np.ndarray) and v.ndim == 0)


class SweepResult:
    """Outcome of :func:`sweep`: one record per grid point (parameters + what the function returned).

    ``params`` maps each swept name to its values (grid order), ``records`` is the list of flat
    dicts, ``errors`` the points that raised.  ``res["neff"]`` is a column as a NumPy array (NaN
    where missing), ``res.grid("neff")`` the same reshaped to the parameter grid.
    """

    def __init__(self, params: dict[str, list[Any]], records: list[dict[str, Any]], errors: list[dict[str, Any]],
                 outputs: list[Any], elapsed_s: float):
        self.params = params
        self.records = records
        self.errors = errors
        self.outputs = outputs  #: the raw return value of every point (None for failures)
        self.elapsed_s = elapsed_s

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(v) for v in self.params.values())

    @property
    def columns(self) -> list[str]:
        cols: list[str] = []
        for r in self.records:
            for k in r:
                if k not in cols:
                    cols.append(k)
        return cols

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, name: str) -> np.ndarray:
        vals = [r.get(name, np.nan) for r in self.records]
        if any(isinstance(v, (complex, np.complexfloating)) for v in vals):
            return np.array(vals, dtype=complex)
        try:
            return np.array(vals, dtype=float)
        except (TypeError, ValueError):
            return np.array(vals, dtype=object)

    def grid(self, name: str) -> np.ndarray:
        """Column reshaped to the parameter grid (axes in the order the parameters were given)."""
        return self[name].reshape(self.shape)

    def to_pandas(self):
        import pandas as pd

        return pd.DataFrame(self.records)

    def save(self, path: str) -> str:
        """CSV (``.csv``, scalar columns) or JSON (anything else, every record incl. errors)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if path.endswith(".csv"):
            cols = [c for c in self.columns if all(_scalar(r.get(c, 0)) or isinstance(r.get(c), str) for r in self.records)]
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(cols)
                for r in self.records:
                    w.writerow([r.get(c, "") for c in cols])
        else:
            from .runner import _jsonable

            with open(path, "w", encoding="utf-8") as fh:
                json.dump(_jsonable({"params": self.params, "records": self.records, "errors": self.errors,
                                     "elapsed_s": self.elapsed_s}), fh, indent=1)
        return path

    def plot(self, x: str, y: str | Sequence[str], by: str | None = None, ax=None, path: str | None = None, **kw):
        """Line plot of column(s) ``y`` against ``x``, one line per value of ``by``."""
        from .plotting import plot_sweep

        return plot_sweep(self, x, y, by=by, ax=ax, path=path, **kw)

    def __repr__(self) -> str:
        return (f"SweepResult({' x '.join(f'{k}[{len(v)}]' for k, v in self.params.items())}, "
                f"{len(self.records)} points, {len(self.errors)} errors, columns={self.columns})")


def sweep(fn: Callable[..., Any], *, save: str | None = None, on_error: str = "record", verbose: bool = True,
          **grid: Iterable[Any]) -> SweepResult:
    """Evaluate ``fn(**point)`` over the nested grid of the keyword arguments.

    The first keyword is the outermost loop.  ``fn`` returns a dict (nested dicts are flattened
    to ``"a.b"`` keys), a number (column ``value``) or anything else (kept in ``outputs``).
    ``on_error="record"`` keeps going and lists the failing points in ``errors``; ``"raise"``
    stops.  ``save`` writes the table after every point (``.csv`` or ``.json``), so an interrupted
    sweep keeps what it has.

    Geometry, material, wavelength and mesh are all just arguments of ``fn``; to avoid remeshing
    when only the wavelength changes, put geometry parameters first and cache the simulation::

        @functools.lru_cache(maxsize=1)
        def sim_for(width):
            return build(width).optical()

        res = api.sweep(lambda width, wl: {"neff": sim_for(width).solve(wl)[0].neff.real},
                        width=[0.8, 1.0, 1.2], wl=np.linspace(1.5, 1.6, 5))
    """
    if on_error not in ("record", "raise"):
        raise ValueError("on_error must be 'record' or 'raise'")
    params = {k: list(v) for k, v in grid.items()}
    names = list(params)
    records, errors, outputs = [], [], []
    t0 = time.time()
    total = math.prod(len(v) for v in params.values()) if params else 1
    for i, combo in enumerate(itertools.product(*params.values())):
        point = dict(zip(names, combo))
        rec = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in point.items()}
        ts = time.time()
        try:
            out = fn(**point)
        except Exception as exc:  # noqa: BLE001  (a sweep records failures and carries on)
            if on_error == "raise":
                raise
            errors.append({**rec, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            rec["error"] = f"{type(exc).__name__}: {exc}"
            out = None
        else:
            if isinstance(out, dict):
                rec.update({k: v for k, v in _flatten(out).items() if k not in point})
            elif _scalar(out):
                rec["value"] = out
        rec["time_s"] = time.time() - ts
        records.append(rec)
        outputs.append(out)
        if verbose:
            shown = ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in point.items())
            print(f"[{i + 1}/{total}] {shown}" + (f"  ERROR {rec['error']}" if "error" in rec else ""), flush=True)
        if save:
            SweepResult(params, records, errors, outputs, time.time() - t0).save(save)
    return SweepResult(params, records, errors, outputs, time.time() - t0)


def mesh_convergence(model, factors: Sequence[float], measure: Callable[[OpticalSimulation], Any],
                     physics: str = "optical", verbose: bool = True, save: str | None = None) -> SweepResult:
    """Re-solve ``model`` with every mesh size (global and per region) multiplied by each factor.

    ``measure(sim)`` gets the live simulation and returns a dict of quantities; the result adds
    ``num_dofs``, ``triangles`` and ``h_min`` per point.  Example::

        res = api.mesh_convergence(m, [2, 1.5, 1, 0.7, 0.5],
                                   lambda s: {"neff": s.solve(1.55, 1)[0].neff.real})
        res.plot("num_dofs", "neff")
    """
    def point(factor):
        mm = model.copy().scale_mesh(factor)
        sim = mm.acoustic() if physics == "acoustic" else mm.optical()
        out = measure(sim)
        out = dict(out) if isinstance(out, dict) else {"value": out}
        out.update({"num_dofs": sim.dofs_count(), "triangles": sim.mesh.num_cells,
                    "h_min": float(sim.mesh.cell_sizes().min())})
        return out

    return sweep(point, factor=list(factors), verbose=verbose, save=save)
