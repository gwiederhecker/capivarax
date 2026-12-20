r"""Elastic (acoustic) mode solver for straight waveguides: given the axial wavenumber, find the
eigenfrequencies and displacement fields of the cross-section.

Displacement ``U = u(x, y) exp(i(q z - Omega t))``, ``u = (u_x, u_y, u_z)`` in vector Lagrange
elements (degree ``k``) on the solid part of the cross-section.  With ``d_z -> i q`` the Voigt
(engineering) strain is

.. math::

    S(u) = S_t(u) + i q\, S_z(u),\qquad
    S_t = (\partial_x u_x, \partial_y u_y, 0, \partial_y u_z, \partial_x u_z, \partial_y u_x + \partial_x u_y),\quad
    S_z = (0, 0, u_z, u_y, u_x, 0),

and the weak form of ``-div(C : grad_s U) = rho Omega^2 U`` is

.. math::

    [K_0 + q K_1 + q^2 K_2]\,u = \Omega^2 M u,\qquad
    K_0 = (C S_t u, S_t v),\; K_1 = i(C S_z u, S_t v) - i(C S_t u, S_z v),\;
    K_2 = (C S_z u, S_z v),\; M = (\rho u, v),

``(a, b) = int a . conj(b)``.  The full 6x6 lab-frame stiffness ``C = M_R C_crystal M_R^T``
(Bond matrix of the region's orientation) enters unchanged, so anisotropic and rotated crystals
need no change to the formulation; every block is Hermitian for real symmetric ``C`` and the
fixed-``q`` problem is a generalised Hermitian eigenproblem in ``Omega^2`` (SLEPc EPS,
shift-and-invert).  It is also quadratic in ``q`` at fixed ``Omega`` (for a later fixed-frequency
driver, as in the optical solver).

Solid regions are those whose material has a density and a nonzero stiffness; the rest of the
cross-section (vacuum, air) is left out of the mesh (sub-mesh of the solid cells), so the solid
surface is traction-free (natural boundary condition).  Sides of a rectangular domain that the
solid touches can be clamped (``boundary: {default: free, bottom: fixed}``), and so can any
segment of the solid surface, picked by a point on it (``boundary: {segments: [{at: [x, y],
condition: fixed}]}``, see :mod:`capivarax.boundary`).

Units: lengths and ``q`` in um and 1/um, stiffness in Pa, density in kg/m^3.  Internally ``C`` and
``rho`` are scaled by their largest values; reported frequencies are in GHz (``Omega / 2 pi``),
velocities in m/s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import ufl
from basix.ufl import element
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix
from dolfinx.mesh import create_submesh, exterior_facet_indices, meshtags
from petsc4py import PETSc
from slepc4py import SLEPc

from .boundary import facet_conditions, match_curves, mirror_facets
from .boundary import normalise as normalise_boundary
from .geometry import MeshBundle
from .materials import MaterialLibrary

__all__ = ["ElasticModeSolver", "ElasticMode", "ElasticSettings", "is_solid"]

UM = 1e-6


def is_solid(material) -> bool:
    """A material takes part in the elastic problem if it has a density and a nonzero stiffness."""
    if material.density is None or material.stiffness is None:
        return False
    C = np.asarray(material.stiffness, float)
    return bool(float(material.density) > 0 and np.isfinite(C).all() and np.abs(C).max() > 0)


@dataclass
class ElasticSettings:
    degree: int = 2
    boundary: dict[str, Any] = field(default_factory=lambda: {"default": "free"})
    tol: float = 1e-10
    max_it: int = 500
    ncv: int | None = None
    frequency_target_GHz: float | None = None  # shift; default: just below zero (lowest modes)
    center: tuple[float, float] = (0.0, 0.0)  # axis for azimuthal order / torsional fraction

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "ElasticSettings":
        d = dict(d or {})
        el = d.get("element", {}) or {}
        b = normalise_boundary(d.get("boundary", "free"))
        if el.get("family", "Lagrange") not in ("Lagrange", "P", "CG"):
            raise ValueError("acoustic solver: element.family must be Lagrange")
        ft = d.get("frequency_target_GHz")
        return cls(
            degree=int(el.get("degree", 2)),
            boundary=b,
            tol=float(d.get("tolerance", 1e-10)),
            max_it=int(d.get("max_iterations", 500)),
            ncv=d.get("ncv"),
            frequency_target_GHz=None if ft is None else float(ft),
            center=tuple(map(float, d.get("center", (0.0, 0.0)))),
        )


@dataclass
class ElasticMode:
    index: int
    q: float  # 1/um
    omega: float  # rad/s
    residual: float
    u: fem.Function  # displacement, normalised to int rho~ |u|^2 dA = 1 (scaled density)
    data: dict[str, Any] = field(default_factory=dict)
    omega_imag: float = 0.0  # rad/s; < 0 for a leaky (decaying) mode with a PML

    @property
    def frequency_GHz(self) -> float:
        return self.omega / (2 * np.pi) / 1e9

    @property
    def omega_complex(self) -> complex:
        return complex(self.omega, self.omega_imag)


def _voigt_strains(u, Jinv=None, r=None):
    """(S_t, S_z) as UFL 6-vectors (engineering shear strains, Voigt order xx yy zz yz xz xy).

    ``Jinv`` (2x2 UFL matrix): transverse derivatives in complex-stretched coordinates (PML),
    ``d/dx~_j = sum_k d/dxi_k (J^{-1})_{kj}``.

    ``r`` (cylindrical coordinates; complex-stretched with a radial PML): ``(x, y, z)`` are the
    local ``(r, axis, phi)`` components, ``u ~ exp(i m phi)`` and ``S = S_t + i m S_z`` with the
    physical strains ``e_phiphi = (u_r + i m u_phi)/r``, ``2 e_yphi = d_y u_phi + i m u_y/r``,
    ``2 e_rphi = d_r u_phi - u_phi/r + i m u_r/r``: the hoop terms ``u_r/r`` and ``-u_phi/r`` join
    ``S_t`` and ``S_z`` is divided by ``r``."""
    ux, uy, uz = u[0], u[1], u[2]
    G = ufl.grad(u)  # 3x2, G[i, k] = d u_i / d xi_k
    if Jinv is not None:
        G = G * Jinv
    if r is None:
        St = ufl.as_vector([G[0, 0], G[1, 1], 0 * ux, G[2, 1], G[2, 0], G[0, 1] + G[1, 0]])
        Sz = ufl.as_vector([0 * ux, 0 * ux, uz, uy, ux, 0 * ux])
    else:
        St = ufl.as_vector([G[0, 0], G[1, 1], ux / r, G[2, 1], G[2, 0] - uz / r, G[0, 1] + G[1, 0]])
        Sz = ufl.as_vector([0 * ux, 0 * ux, uz / r, uy / r, ux / r, 0 * ux])
    return St, Sz


class ElasticModeSolver:
    """Assemble and solve the elastic waveguide eigenproblem on the solid part of a tagged mesh."""

    def __init__(self, bundle: MeshBundle, library: MaterialLibrary, settings: ElasticSettings | None = None,
                 orientations: dict[str, Any] | None = None):
        self.bundle = bundle
        self.lib = library
        self.settings = settings or ElasticSettings()
        self.orientation_override = orientations or {}
        self.regions = bundle.geometry.all_regions
        for r in self.regions:
            if r.material not in library:
                raise KeyError(f"region {r.name!r}: material {r.material!r} not in library {library.names()}")
        geo = bundle.geometry
        #: cylindrical coordinates (axisymmetric resonator): the eigen-parameter q is the azimuthal order m
        self.cyl = None
        if geo.cylindrical:
            from .transforms import Cylindrical

            self.cyl = Cylindrical.from_spec(geo.coordinates)
        self.solid_regions = [r for r in self.regions if is_solid(library[r.material])]
        if not self.solid_regions:
            raise ValueError("acoustic solver: no region has a material with density and stiffness "
                             "(materials.acoustic: density, stiffness_voigt)")
        self.void_regions = [r for r in self.regions if r not in self.solid_regions]

        pm = bundle.mesh
        tdim = pm.topology.dim
        ct = bundle.cell_tags
        cells = np.sort(np.concatenate([ct.find(r.tag) for r in self.solid_regions])).astype(np.int32)
        self.full_mesh = pm
        if self.void_regions:
            sub, emap, _, _ = create_submesh(pm, tdim, cells)
            nsub = sub.topology.index_map(tdim).size_local + sub.topology.index_map(tdim).num_ghosts
            parent = emap.sub_topology_to_topology(np.arange(nsub, dtype=np.int32), inverse=False)
            lookup = np.zeros(pm.topology.index_map(tdim).size_local + pm.topology.index_map(tdim).num_ghosts, np.int32)
            lookup[ct.indices] = ct.values
            sub_tags = lookup[parent]
            #: parent-mesh cell of every (local + ghost) sub-mesh cell (optics and acoustics share triangles)
            self.parent_cells = np.asarray(parent, np.int32)
            self.mesh = sub
            self.cell_tags = meshtags(sub, tdim, np.arange(nsub, dtype=np.int32), sub_tags.astype(np.int32))
        else:
            self.mesh = pm
            self.cell_tags = ct
            n_all = pm.topology.index_map(tdim).size_local + pm.topology.index_map(tdim).num_ghosts
            self.parent_cells = np.arange(n_all, dtype=np.int32)
        msh = self.mesh
        s = self.settings
        el = element("Lagrange", msh.basix_cell(), s.degree, shape=(3,), dtype=PETSc.RealType)
        self.V = fem.functionspace(msh, el)
        self.C_fn = fem.Function(fem.functionspace(msh, ("DG", 0, (6, 6))), name="C")
        self.rho_fn = fem.Function(fem.functionspace(msh, ("DG", 0)), name="rho")
        #: viscosity tensor eta (6x6 Voigt, lab frame), scaled: eta * omega_scale / c_ref (dimensionless)
        self.eta_fn = fem.Function(fem.functionspace(msh, ("DG", 0, (6, 6))), name="eta")
        #: complex coefficient ``a`` of the viscous blocks in the eigenproblem, ``[K(q) + a V(q)] u =
        #: lambda M u``; ``a = -i Omega_v / omega_scale`` is the Kelvin-Voigt stiffness ``C - i Omega_v
        #: eta`` at the fixed frequency ``Omega_v`` (0: lossless material; set by set_viscous_frequency)
        self.viscous_coefficient: complex = 0.0
        self._x = ufl.SpatialCoordinate(msh)
        self.pml = bundle.geometry.pml_transform()
        md = None
        if self.pml is not None or self.cyl is not None:
            if self.pml is not None:
                self.pml.setup(msh)
            qd = getattr(self.pml, "quadrature_degree", None)
            md = {"quadrature_degree": int(qd or 2 * s.degree + 2 * (msh.geometry.cmap.degree - 1) + 2)}
        self.dx = ufl.Measure("dx", domain=msh, subdomain_data=self.cell_tags, metadata=md)
        self._fill_materials()
        if self.pml is not None:
            self._check_pml_materials()

        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        C, rho, dx = self.C_fn, self.rho_fn, self.dx
        eta = self.eta_fn
        # cylindrical: real radius (post-processing weight) and radius in the operator (stretched by a PML)
        self.r_weight = 1.0 if self.cyl is None else self.cyl.radius(self._x)
        if self.pml is None:
            r = None if self.cyl is None else self.cyl.radius(self._x)
            Stu, Szu = _voigt_strains(u, r=r)
            Stv, Szv = _voigt_strains(v, r=r)
            w = 1.0 if r is None else r
            self.w_phys = 1.0
        else:
            # Complex stretch: grad~ = grad J^{-1}, dA~ = det J dA.  The sesquilinear forms use the
            # test function's conjugate, so its derivatives carry conj(J^{-1}): the matrices are
            # then the (complex-symmetric-type) discretisation of the stretched operator.
            J = self.pml.jacobian(self._x)
            J2 = ufl.as_matrix(((J[0, 0], J[0, 1]), (J[1, 0], J[1, 1])))
            Ji = ufl.inv(J2)
            rt = None if self.cyl is None else self.cyl.radius(self.pml.map(self._x))  # r~ (complex)
            Stu, Szu = _voigt_strains(u, Ji, rt)
            Stv, Szv = _voigt_strains(v, ufl.conj(Ji), None if rt is None else ufl.conj(rt))
            w = ufl.det(J2) * (1.0 if rt is None else rt)
            self.w_phys = self.pml.physical_weight(self._x)
        forms = {
            "K0": w * ufl.inner(C * Stu, Stv) * dx,
            "K1": w * (1j * ufl.inner(C * Szu, Stv) - 1j * ufl.inner(C * Stu, Szv)) * dx,
            "K2": w * ufl.inner(C * Szu, Szv) * dx,
            "M": w * rho * ufl.inner(u, v) * dx,
        }
        self._forms = {k: fem.form(f) for k, f in forms.items()}
        # viscous blocks: the same forms with eta in the place of C (assembled on demand)
        vforms = {
            "V0": w * ufl.inner(eta * Stu, Stv) * dx,
            "V1": w * (1j * ufl.inner(eta * Szu, Stv) - 1j * ufl.inner(eta * Stu, Szv)) * dx,
            "V2": w * ufl.inner(eta * Szu, Szv) * dx,
        }
        self._vforms = {k: fem.form(f) for k, f in vforms.items()}
        self.bcs = self._make_bcs()
        self.mats: dict[str, PETSc.Mat] = {}
        self.vmats: dict[str, PETSc.Mat] = {}
        self._last_target_GHz: float | None = None

    # ------------------------------------------------------------------ setup
    def region_rotation(self, region) -> np.ndarray:
        spec = self.orientation_override.get(region.name, region.orientation)
        return self.lib[region.material].rotation(spec)

    def region_stiffness(self, region) -> np.ndarray:
        """Lab-frame 6x6 Voigt stiffness (Pa)."""
        m = self.lib[region.material]
        return np.asarray(m.stiffness_lab(region.orientation if region.name not in self.orientation_override
                                          else self.orientation_override[region.name]), float)

    def region_density(self, region) -> float:
        return float(self.lib[region.material].density)

    def region_viscosity(self, region) -> np.ndarray | None:
        """Lab-frame 6x6 Voigt viscosity ``eta`` (Pa s; ``sigma = C : S + eta : dS/dt``), or ``None``
        when the material has none (``materials.acoustic.viscosity_voigt``)."""
        m = self.lib[region.material]
        if m.viscosity is None:
            return None
        from .rotations import rotate_voigt_stiffness

        return np.asarray(rotate_voigt_stiffness(np.asarray(m.viscosity, float), self.region_rotation(region)), float)

    @property
    def q_scale(self) -> float:
        """Physical wavenumber (1/um) per unit eigen-parameter: 1, or 1/R_ref in cylindrical
        coordinates (``q = m``, the azimuthal order; wavenumber at the reference radius ``m / R``)."""
        return 1.0 if self.cyl is None else 1.0 / self.cyl.R

    def _fill_materials(self) -> None:
        self.c_ref = max(float(np.abs(self.region_stiffness(r)).max()) for r in self.solid_regions)
        self.rho_ref = max(self.region_density(r) for r in self.solid_regions)
        ct = self.cell_tags
        Cd, rd = self.C_fn.function_space.dofmap, self.rho_fn.function_space.dofmap
        C_arr = self.C_fn.x.array.reshape(-1, 36)
        r_arr = self.rho_fn.x.array
        C_arr[:] = np.nan
        for r in self.solid_regions:
            cells = ct.find(r.tag)
            if cells.size == 0:
                continue
            C = self.region_stiffness(r)
            if np.abs(C - C.T).max() > 1e-9 * np.abs(C).max():
                raise ValueError(f"region {r.name!r}: stiffness is not symmetric")
            if self.cyl is not None and self.cyl.tensor_frame == "lab":
                from .transforms import axisymmetric_tensor_error

                if axisymmetric_tensor_error(C) > 1e-9:
                    raise ValueError(
                        f"cylindrical coordinates: region {r.name!r} ({r.material}) has a stiffness that is not "
                        "invariant under rotation about the rotation axis z (mesh y) (e.g. cubic Si), so the resonator is "
                        "not axisymmetric in the lab frame. Use an isotropic or hexagonal material with its c-axis "
                        "along the rotation axis (lab y), or geometry.coordinates.tensor_frame: local (crystal axes co-rotating with phi)")
            C_arr[Cd.list[cells, 0]] = (C / self.c_ref).reshape(36)
            r_arr[rd.list[cells, 0]] = self.region_density(r) / self.rho_ref
        if np.isnan(C_arr).any():
            raise RuntimeError("some solid cells have no stiffness")
        self.C_fn.x.scatter_forward()
        self.rho_fn.x.scatter_forward()
        e_arr = self.eta_fn.x.array.reshape(-1, 36)
        e_arr[:] = 0.0
        ed = self.eta_fn.function_space.dofmap
        ws = float(np.sqrt(self.c_ref / self.rho_ref) / UM)
        #: solid regions with / without a viscosity tensor
        self.viscous_regions, self.inviscid_regions = [], []
        for r in self.solid_regions:
            eta = self.region_viscosity(r)
            if eta is None or not np.abs(eta).max() > 0:
                self.inviscid_regions.append(r.name)
                continue
            if np.abs(eta - eta.T).max() > 1e-9 * np.abs(eta).max():
                raise ValueError(f"region {r.name!r}: viscosity is not symmetric")
            self.viscous_regions.append(r.name)
            cells = ct.find(r.tag)
            if cells.size:
                e_arr[ed.list[cells, 0]] = (eta * ws / self.c_ref).reshape(36)
        self.eta_fn.x.scatter_forward()

    # -------------------------------------------------------------- material loss
    def set_viscous_frequency(self, frequency_GHz: float | None, loss_tangent: float = 0.0) -> complex:
        """Put the material viscosity into the eigenproblem at the fixed frequency ``frequency_GHz``:
        ``C -> C - i Omega_v eta`` (``None`` or 0: lossless materials).  With a uniform loss tangent
        ``d`` (``C -> (1 - i d) C``, applied by the caller as ``lambda -> (1 - i d) lambda``) the
        coefficient is divided by ``1 - i d`` so that the modes are those of
        ``(1 - i d) K - i Omega_v V``.  Returns the coefficient of the viscous blocks."""
        if not frequency_GHz:
            self.viscous_coefficient = 0.0
        else:
            self.viscous_coefficient = -1j * (2 * np.pi * float(frequency_GHz) * 1e9 / self.omega_scale) / (1 - 1j * loss_tangent)
        return self.viscous_coefficient

    @property
    def nonhermitian(self) -> bool:
        """The fixed-q eigenproblem is not Hermitian (PML or viscous materials): left and right
        eigenvectors differ and the eigenfrequencies are complex."""
        return self.pml is not None or self.viscous_coefficient != 0

    def assemble_viscous(self) -> dict[str, PETSc.Mat]:
        """Viscous blocks ``V0, V1, V2`` (as ``K0, K1, K2`` with ``eta omega_scale / c_ref`` for ``C``;
        constrained rows and columns zero)."""
        for A in self.vmats.values():
            A.destroy()
        mats = {}
        for k, f in self._vforms.items():
            A = assemble_matrix(f, bcs=self.bcs, diag=0.0)
            A.assemble()
            mats[k] = A
        self.vmats = mats
        return mats

    # -------------------------------------------------------------- PML
    def _cells_in_pml(self) -> np.ndarray:
        """Boolean per local cell: midpoint inside the absorbing layer."""
        from dolfinx.mesh import compute_midpoints

        msh = self.mesh
        tdim = msh.topology.dim
        n = msh.topology.index_map(tdim).size_local
        mid = compute_midpoints(msh, tdim, np.arange(n, dtype=np.int32))
        p = self.pml
        if hasattr(p, "r0"):
            return np.hypot(mid[:, 0] - p.center[0], mid[:, 1] - p.center[1]) > p.r0
        x0, y0, x1, y1 = p.inner
        return (mid[:, 0] < x0) | (mid[:, 0] > x1) | (mid[:, 1] < y0) | (mid[:, 1] > y1)

    def _check_pml_materials(self) -> None:
        """Record the solid regions reaching into the PML (their bulk waves set sigma0)."""
        inside = self._cells_in_pml()
        ct = self.cell_tags
        tags = set(np.unique(ct.values[np.isin(ct.indices, np.flatnonzero(inside))]).tolist())
        tags = set(self.mesh.comm.allreduce(sorted(tags)))  # list concat over ranks
        self.pml_regions = [r for r in self.solid_regions if r.tag in tags]
        if not self.pml_regions:
            raise ValueError("acoustic PML: no solid material in the layer (the domain material must be a solid "
                             "with density and stiffness; a void outer region needs no PML)")

    def bulk_velocities(self, region, direction=(1.0, 0.0, 0.0)) -> np.ndarray:
        """Bulk (Christoffel) phase velocities (m/s, ascending) of a region along ``direction``."""
        C = self.region_stiffness(region)
        nvec = np.asarray(direction, float) / np.linalg.norm(direction)
        from .rotations import _VOIGT

        idx = {pair: I for I, pair in enumerate(_VOIGT)}

        def voigt(i, j):
            return idx[(min(i, j), max(i, j))]

        G = np.zeros((3, 3))
        for i in range(3):
            for k in range(3):
                G[i, k] = sum(C[voigt(i, j), voigt(k, l)] * nvec[j] * nvec[l] for j in range(3) for l in range(3))
        return np.sqrt(np.sort(np.linalg.eigvalsh(G)) / self.region_density(region))

    def pml_transverse_wavenumber(self, q: float, omega_target: float) -> tuple[float, str]:
        """Transverse wavenumber (1/um) of the radiation reaching the layer, for ``sigma0``.

        Leaky elastic modes radiate bulk waves at grazing incidence (as leaky optical modes do): a
        bulk wave of velocity ``v`` has transverse wavenumber ``k_t = sqrt((Omega/v)^2 - q^2)``.  The
        smallest ``k_t`` among the bulk waves (in-plane directions x and y) of the materials in the
        layer that radiate at the target frequency sets ``sigma0`` (floored at ``0.05 Omega/v``); if
        none radiates (guided regime) ``Omega / v_slowest`` is used."""
        spec = self.bundle.geometry.pml or {}
        kt_user = spec.get("k_transverse", "auto")
        if kt_user not in (None, "auto"):
            return float(kt_user), "user"
        ks, kmax = [], 0.0
        for r in self.pml_regions:
            for d in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
                for v in self.bulk_velocities(r, d):
                    k = omega_target / v * UM  # 1/um
                    kmax = max(kmax, k)
                    if k > abs(q):
                        ks.append(max(np.sqrt(k * k - q * q), 0.05 * k))
        if ks:
            return float(min(ks)), "grazing leaky radiation"
        return float(kmax), "guided (no radiating bulk wave at the target)"

    def set_pml(self, q: float, omega_target: float) -> None:
        p = self.pml
        if p is None:
            return
        if p.strength is not None:
            p.sigma0 = p.strength
            p.k_t_used = None
        else:
            kt, why = self.pml_transverse_wavenumber(q, omega_target)
            p.k_t_used, p.k_t_reason = kt, why
            p.sigma0 = (p.order + 1) * np.log(1 / p.reflection) / (2 * kt * p.d)
        p._s0.value = p.sigma0

    def pml_describe(self) -> dict[str, Any]:
        d = self.pml.describe()
        for k in ("n_background", "n_transverse", "n_transverse_used"):
            d.pop(k, None)
        d["k_transverse"] = (self.bundle.geometry.pml or {}).get("k_transverse", "auto")
        d["k_transverse_used_per_um"] = getattr(self.pml, "k_t_used", None)
        d["k_transverse_reason"] = getattr(self.pml, "k_t_reason", None)
        d["regions_in_layer"] = [r.name for r in self.pml_regions]
        return d

    def _target_omega(self, q: float, ft: float | None) -> float:
        if ft is not None:
            return 2 * np.pi * ft * 1e9
        if self.pml is not None and self.pml.strength is None and \
                (self.bundle.geometry.pml or {}).get("k_transverse", "auto") in (None, "auto"):
            raise ValueError("acoustic PML: set solver.frequency_target_GHz (near the leaky modes sought), "
                             "or geometry.pml.k_transverse / strength")
        return 0.0

    @property
    def omega_scale(self) -> float:
        """Omega = sqrt(lambda) * omega_scale (rad/s), lambda the scaled eigenvalue (q in 1/um)."""
        return float(np.sqrt(self.c_ref / self.rho_ref) / UM)

    def shear_velocity_min(self) -> float:
        """Slowest bulk shear velocity estimate (m/s), sqrt(min_i C_ii(4..6)/rho) over solids."""
        return min(float(np.sqrt(np.diag(self.region_stiffness(r))[3:].min() / self.region_density(r)))
                   for r in self.solid_regions)

    def surface_facets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Facets on the surface of the solid (local indices), their end points (F, 2, 2) and gmsh curve tags."""
        from dolfinx.mesh import entities_to_geometry

        msh = self.mesh
        fdim = msh.topology.dim - 1
        msh.topology.create_connectivity(fdim, msh.topology.dim)
        ext = np.asarray(exterior_facet_indices(msh.topology), np.int32)
        geo = entities_to_geometry(msh, fdim, ext, False) if len(ext) else np.zeros((0, 2), np.int32)
        ends = msh.geometry.x[np.asarray(geo)[:, :2], :2] if len(ext) else np.zeros((0, 2, 2))
        x0, y0, x1, y1 = self.bundle.geometry.bounding_box()
        ed = self.bundle.edges or {"xy": np.zeros((0, 2, 2)), "curve": np.zeros(0, np.int32)}
        curve = match_curves(ends, ed["xy"], ed["curve"], 1e-7 * np.hypot(x1 - x0, y1 - y0))
        return ext, ends, curve

    def _make_bcs(self):
        b = self.settings.boundary = normalise_boundary(self.settings.boundary)
        if b.get("segments") and not self.bundle.edges:
            raise ValueError("boundary segments need a mesh built by capivarax.geometry.build_mesh")
        ext, ends, curve = self.surface_facets()
        bbox = self.bundle.geometry.bounding_box()
        fixed = facet_conditions(b, ends, curve, bbox)
        self.clamped_facets = ext[fixed]
        fdim = self.mesh.topology.dim - 1
        bcs = []
        if len(self.clamped_facets):
            dofs = fem.locate_dofs_topological(self.V, fdim, self.clamped_facets)
            zero = fem.Function(self.V)
            zero.x.array[:] = 0.0
            bcs.append(fem.dirichletbc(zero, dofs))
        self.mirror_facets = {}
        for c, mask in mirror_facets(b, ends, fixed, bbox).items():
            if mask.any():
                self.mirror_facets[c] = ext[mask]
                bcs.append(self._component_bc(c, ext[mask]))
        # cylindrical: regularity on the rotation axis (r = 0), set per azimuthal order in set_order()
        self.axis_facets = np.zeros(0, np.int32)
        if self.cyl is not None and len(ends):
            x0, y0, x1, y1 = bbox
            tol = 1e-8 * float(np.hypot(x1 - x0, y1 - y0))
            on_axis = np.all(np.abs(ends[..., 0] - self.cyl.axis) <= tol, axis=1) & ~fixed
            self.axis_facets = ext[on_axis]
        self._base_bcs = bcs
        self._axis_order = None
        return list(bcs)

    def _component_bc(self, c: int, facets):
        fdim = self.mesh.topology.dim - 1
        dofs = fem.locate_dofs_topological(self.V.sub(c), fdim, facets)
        return fem.dirichletbc(PETSc.ScalarType(0), dofs, self.V.sub(c))

    @staticmethod
    def axis_components(m: float) -> tuple[int, ...]:
        """Solver displacement components (u_r, u_z, u_phi) = (0, 1, 2) that vanish on the axis for order ``m``:
        ``m = 0``: ``u_r = u_phi = 0``; ``|m| = 1``: ``u_y = 0`` (``u_r + i m u_phi = 0`` follows weakly
        from the finite hoop strain); ``|m| >= 2``: all."""
        k = abs(int(round(m)))
        return (0, 2) if k == 0 else ((1,) if k == 1 else (0, 1, 2))

    def set_order(self, q: float) -> None:
        """Cylindrical coordinates: apply the axis conditions of azimuthal order ``m = q``."""
        if self.cyl is None or not len(self.axis_facets):
            return
        comps = self.axis_components(q)
        if self._axis_order == comps:
            return
        self.bcs = list(self._base_bcs) + [self._component_bc(c, self.axis_facets) for c in comps]
        self._axis_order = comps

    def num_constrained_dofs(self) -> int:
        bs = self.V.dofmap.index_map_bs
        n = 0
        for bc in self.bcs:
            k = len(bc.dof_indices()[0])
            n += k * bs if bc.function_space == self.V else k
        return int(n)

    def assemble(self, diag: dict[str, float] | None = None) -> dict[str, PETSc.Mat]:
        diag = diag or {"K0": 1.0, "K1": 0.0, "K2": 0.0, "M": 0.0}
        mats = {}
        for k, f in self._forms.items():
            A = assemble_matrix(f, bcs=self.bcs, diag=diag[k])
            A.assemble()
            mats[k] = A
        self.mats = mats
        return mats

    def num_dofs(self) -> int:
        return int(self.V.dofmap.index_map.size_global * self.V.dofmap.index_map_bs)

    # ---------------------------------------------------------------- driver
    def solve_wavenumber(self, q: float, num_modes: int = 8, frequency_target_GHz: float | None = None) -> list[ElasticMode]:
        """Fixed real axial wavenumber ``q`` (1/um): the ``num_modes`` modes nearest the target
        frequency (default: the lowest modes), ordered by frequency."""
        q = float(q)
        qp = q * self.q_scale  # physical wavenumber (1/um); m / R_ref in cylindrical coordinates
        self.set_order(q)
        ft = frequency_target_GHz if frequency_target_GHz is not None else self.settings.frequency_target_GHz
        ws = self.omega_scale
        if ft is None:
            # just below zero: lowest modes; never exactly 0 (rigid-body modes at q = 0)
            L = max(np.ptp(self.mesh.geometry.x[:, 0]), np.ptp(self.mesh.geometry.x[:, 1]))
            om_ref = self.shear_velocity_min() / UM * max(abs(qp), 1.0 / L)
            sigma = -((1e-2 * om_ref / ws) ** 2)
        else:
            sigma = (2 * np.pi * ft * 1e9 / ws) ** 2
        self._last_target_GHz = ft
        if self.pml is not None:
            self.set_pml(qp, self._target_omega(qp, ft))
        lam_ref = (self.shear_velocity_min() / UM * max(abs(qp), 1.0) / ws) ** 2
        big = 1e6 * max(lam_ref, abs(sigma), 1.0)
        A, m = self._operator(q, big)
        eps = SLEPc.EPS().create(self.mesh.comm)
        eps.setOperators(A, m["M"])
        herm = not self.nonhermitian
        eps.setProblemType(SLEPc.EPS.ProblemType.GHEP if herm else SLEPc.EPS.ProblemType.GNHEP)
        eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
        eps.setDimensions(nev=num_modes, ncv=self.settings.ncv or max(2 * num_modes + 10, 24))
        eps.setTolerances(tol=self.settings.tol, max_it=self.settings.max_it)
        eps.setTarget(sigma)
        eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
        st = eps.getST()
        st.setType(SLEPc.ST.Type.SINVERT)
        ksp = st.getKSP()
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")
        eps.setFromOptions()
        eps.solve()
        modes = []
        for i in range(eps.getConverged()):
            u = fem.Function(self.V)
            lam = complex(eps.getEigenpair(i, u.x.petsc_vec))
            u.x.scatter_forward()
            if abs(lam) > 0.5 * big:
                continue  # constrained-row eigenvalue
            if herm:
                lam = lam.real
                om = complex(np.sqrt(max(lam, 0.0)) * ws)
            else:
                om = complex(np.sqrt(lam) * ws)  # principal root: Re > 0; Im < 0 for decaying modes
            res = eps.computeError(i, SLEPc.EPS.ErrorType.RELATIVE)
            md = ElasticMode(i, q, float(om.real), float(res), u, {"eigenvalue_scaled": lam})
            md.omega_imag = float(om.imag)
            modes.append(md)
        eps.destroy()
        A.destroy()
        modes.sort(key=lambda md: abs(md.data["eigenvalue_scaled"] - sigma))
        modes = sorted(modes[:num_modes], key=lambda md: md.omega)
        # Restore the plain blocks (constrained rows: 1 in K0, 0 elsewhere) for post-processing.
        self.assemble()
        for i, md in enumerate(modes):
            md.index = i
            self._normalise(md)
        return modes

    def _operator(self, q: float, big: float):
        m = self.assemble(diag={"K0": big, "K1": 0.0, "K2": 0.0, "M": 1.0})
        A = m["K0"].copy()
        A.axpy(q, m["K1"])
        A.axpy(q * q, m["K2"])
        a = self.viscous_coefficient
        if a != 0:
            v = self.assemble_viscous()
            for c, k in ((1.0, "V0"), (q, "V1"), (q * q, "V2")):
                A.axpy(a * c, v[k])
        return A, m

    def track(self, q_values, num_modes: int = 8) -> list[list[ElasticMode]]:
        return [self.solve_wavenumber(q, num_modes) for q in q_values]

    # ------------------------------------------------------------ post-process
    def _scalar(self, expr) -> complex:
        val = fem.assemble_scalar(fem.form(expr))
        return complex(self.mesh.comm.allreduce(val))

    def _normalise(self, md: ElasticMode) -> None:
        """Scale to int rho~ |u|^2 dA = 1 (rho~ = rho / rho_ref, lengths in um) and fix the phase."""
        n2 = self._scalar(self.w_phys * self.r_weight * self.rho_fn * ufl.inner(md.u, md.u) * self.dx).real
        if n2 > 0:
            md.u.x.array[:] /= np.sqrt(n2)
        arr = md.u.x.array
        imax = int(np.argmax(np.abs(arr)))
        loc = arr[imax]
        from mpi4py import MPI

        gmax = self.mesh.comm.allreduce((abs(loc), self.mesh.comm.rank), op=MPI.MAXLOC)
        ph = self.mesh.comm.bcast(loc / abs(loc) if abs(loc) > 0 else 1.0, root=gmax[1])
        md.u.x.array[:] /= ph
        md.u.x.scatter_forward()

    def _quad(self, A: PETSc.Mat, u: fem.Function) -> complex:
        x = u.x.petsc_vec
        y = x.duplicate()
        A.mult(x, y)
        return complex(y.dot(x))

    def _z_mirror_symmetric(self) -> bool:
        """Every lab stiffness invariant under z -> -z (no coupling of yz/xz to xx/yy/zz/xy strains)."""
        odd, even = [3, 4], [0, 1, 2, 5]
        for r in self.solid_regions:
            C = self.region_stiffness(r)
            if np.abs(C[np.ix_(odd, even)]).max() > 1e-9 * np.abs(C).max():
                return False
            eta = self.region_viscosity(r) if self.viscous_coefficient != 0 else None
            if eta is not None and np.abs(eta[np.ix_(odd, even)]).max() > 1e-9 * np.abs(eta).max():
                return False
        return True

    def left_vectors(self, modes: list[ElasticMode]) -> tuple[list[np.ndarray | None], str]:
        """Left eigenvectors ``y_m`` (``y^T [K(q) + a V(q)] = lambda y^T M``) of a set of modes of one
        ``q``, as dof arrays, and how they were obtained.

        ``K(q)^T = K(-q)`` for a symmetric (possibly complex: PML, viscosity) stiffness, so the left
        eigenvector is the mode of the same eigenvalue travelling the other way (Treyssede and
        Laguerre, J. Acoust. Soc. Am. 133, 3827 (2013), Eq. 26, here at fixed wavenumber):

        * Hermitian problem: ``y = conj(u)``;
        * every medium z-mirror symmetric: ``y = (u_x, u_y, -u_z)``;
        * otherwise: the modes at ``-q`` are solved (one more eigenproblem) and paired by eigenvalue;
          a mode without a partner gets ``None``.

        Inside a degenerate cluster the returned vectors span the left subspace but are not
        bi-orthogonal one to one: use the inverse of the Gram matrix ``y_n^T M u_m`` (as
        :meth:`capivarax.brillouin.BrillouinCoupling.modal_analysis` does)."""
        if not modes:
            return [], "none"
        if all("_left" in md.data for md in modes):  # cached by an earlier call
            return [md.data["_left"] for md in modes], modes[0].data.get("_left_how", "cached")
        out, how = self._left_vectors(modes)
        for md, y in zip(modes, out):
            md.data["_left"] = y
            md.data["_left_how"] = how
        return out, how

    def _left_vectors(self, modes: list[ElasticMode]) -> tuple[list[np.ndarray | None], str]:
        if not self.nonhermitian:
            return [np.conj(md.u.x.array) for md in modes], "conjugate (Hermitian problem)"
        if self._z_mirror_symmetric():
            out = []
            for md in modes:
                y = md.u.x.array.copy()
                y[2::3] *= -1
                out.append(y)
            return out, "z-mirror image (u_x, u_y, -u_z)"
        q = modes[0].q
        lams = np.array([complex(md.data["eigenvalue_scaled"]) for md in modes])
        other = self.solve_wavenumber(-q, len(modes) + 6, self._last_target_GHz)
        lo = np.array([complex(md.data["eigenvalue_scaled"]) for md in other])
        out: list[np.ndarray | None] = [None] * len(modes)
        free = np.ones(len(other), bool)
        scale = max(float(np.abs(lams).max()), 1e-300)
        # greedy one-to-one pairing, closest eigenvalues first
        d = np.abs(lams[:, None] - lo[None, :]) if len(other) else np.zeros((len(modes), 0))
        for flat in np.argsort(d, axis=None):
            i, j = divmod(int(flat), d.shape[1])
            if out[i] is not None or not free[j] or d[i, j] > 1e-6 * scale:
                continue
            out[i] = other[j].u.x.array.copy()
            free[j] = False
        # the -q solve reassembled the blocks for -q's axis order / PML: restore this q
        return out, "modes at -q paired by eigenvalue"

    def _left_vector(self, md: ElasticMode):
        """Left eigenvector ``y`` (``y^T A = lambda y^T M``) of a PML mode.

        ``K(q)^T = K(-q)``; with z-mirror symmetry ``K(-q) = P K(q) P`` (``P u = (u_x, u_y, -u_z)``),
        so ``y = P u``.  Otherwise ``y`` is the right eigenvector at ``-q`` with the same eigenvalue
        (one extra shift-and-invert solve)."""
        if md.data.get("_left") is not None:  # from left_vectors()
            y = md.u.x.petsc_vec.copy()
            y.array[:] = md.data["_left"]
            return y
        if self._z_mirror_symmetric():
            y = md.u.x.petsc_vec.copy()
            y.array[2::3] *= -1
            return y
        lam = complex(md.data["eigenvalue_scaled"])
        big = 1e6 * max(abs(lam), 1.0)
        A, m = self._operator(-md.q, big)
        eps = SLEPc.EPS().create(self.mesh.comm)
        eps.setOperators(A, m["M"])
        eps.setProblemType(SLEPc.EPS.ProblemType.GNHEP)
        eps.setDimensions(nev=1, ncv=24)
        eps.setTolerances(tol=self.settings.tol, max_it=self.settings.max_it)
        eps.setTarget(lam)
        eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
        st = eps.getST()
        st.setType(SLEPc.ST.Type.SINVERT)
        st.getKSP().setType("preonly")
        st.getKSP().getPC().setType("lu")
        st.getKSP().getPC().setFactorSolverType("mumps")
        eps.solve()
        y = md.u.x.petsc_vec.copy()
        best = None
        for i in range(eps.getConverged()):
            v = md.u.x.petsc_vec.copy()
            mu = complex(eps.getEigenpair(i, v))
            if best is None or abs(mu - lam) < best:
                best = abs(mu - lam)
                y = v
        eps.destroy()
        A.destroy()
        self.assemble()
        if best is None or best > 1e-6 * max(abs(lam), 1.0):
            return None
        return y

    def _bilinear(self, A: PETSc.Mat, y, x) -> complex:
        """``y^T A x`` (no conjugation)."""
        ax = x.duplicate()
        A.mult(x, ax)
        return complex(self.mesh.comm.allreduce(np.sum(y.array * ax.array)))

    def dlambda_dq(self, md: ElasticMode) -> complex:
        """d lambda / d q (scaled units) by Hellmann-Feynman (left vector when non-Hermitian)."""
        m = self.mats or self.assemble()
        if not self.nonhermitian:
            num = self._quad(m["K1"], md.u) + 2 * md.q * self._quad(m["K2"], md.u)
            return complex((num / self._quad(m["M"], md.u)).real)
        y = self._left_vector(md)
        if y is None:
            return complex("nan")
        x = md.u.x.petsc_vec
        num = self._bilinear(m["K1"], y, x) + 2 * md.q * self._bilinear(m["K2"], y, x)
        a = self.viscous_coefficient
        if a != 0:
            v = self.vmats or self.assemble_viscous()
            num += a * (self._bilinear(v["V1"], y, x) + 2 * md.q * self._bilinear(v["V2"], y, x))
        return num / self._bilinear(m["M"], y, x)

    def group_velocity(self, md: ElasticMode) -> float:
        """d Omega / d q (m/s) by Hellmann-Feynman: u^H (K1 + 2 q K2) u / (2 Omega u^H M u)
        (Re of the complex derivative for a leaky mode)."""
        if md.omega <= 0:
            return float("nan")
        dlam_dq = self.dlambda_dq(md)
        # Omega^2 = lambda ws^2; q[1/m] = q[1/um] / UM; cylindrical: q = m, wavenumber m / R
        dlam_dq = dlam_dq / self.q_scale
        return float((dlam_dq * self.omega_scale**2 * UM / (2 * md.omega_complex)).real)

    def mode_properties(self, md: ElasticMode) -> dict[str, Any]:
        if self.cyl is not None:
            return self._mode_properties_cyl(md)
        u, dx = md.u, self.dx
        rho = self.rho_fn * self.w_phys  # integrals over the physical region (PML excluded)
        xc, yc = self.settings.center
        X, Y = self._x[0] - xc, self._x[1] - yc
        tot = self._scalar(rho * ufl.inner(u, u) * dx).real
        comp = [self._scalar(rho * ufl.real(u[i] * ufl.conj(u[i])) * dx).real / tot for i in range(3)]
        # cylindrical components about the axis, and their azimuthal derivative
        r = ufl.sqrt(X * X + Y * Y)
        c, s = X / r, Y / r
        ur = c * u[0] + s * u[1]
        ut = -s * u[0] + c * u[1]

        def d_theta(f):
            return X * f.dx(1) - Y * f.dx(0)

        # d/dtheta of cylindrical components: d_theta(u_r) = D(u_r_cart combination) with the basis turning
        dur = c * d_theta(u[0]) + s * d_theta(u[1]) + ut
        dut = -s * d_theta(u[0]) + c * d_theta(u[1]) - ur
        duz = d_theta(u[2])
        az = sum(self._scalar(rho * ufl.real(f * ufl.conj(f)) * dx).real for f in (dur, dut, duz)) / tot
        tors = self._scalar(rho * ufl.real(ut * ufl.conj(ut)) * dx).real / tot
        frac = {}
        for reg in self.solid_regions:
            frac[reg.name] = self._scalar(rho * ufl.inner(u, u) * dx(reg.tag)).real / tot
        f_ghz = md.frequency_GHz
        vp = md.omega / (md.q / UM) if md.q != 0 else float("inf")
        out = {
            "index": md.index,
            "wavenumber_per_um": md.q,
            "frequency_GHz": f_ghz,
            "omega_rad_per_s": md.omega,
            "phase_velocity_m_per_s": vp,
            "group_velocity_m_per_s": self.group_velocity(md),
            "displacement_fraction": {"x": comp[0], "y": comp[1], "z": comp[2]},
            "axial_fraction": comp[2],
            "torsional_fraction": tors,
            "azimuthal_order": float(np.sqrt(max(az, 0.0))),
            "energy_fraction": frac,
            "residual": md.residual,
        }
        if self.nonhermitian:
            alltot = self._scalar(self.rho_fn * ufl.inner(u, u) * dx).real
            if self.pml is not None:
                out["pml_energy_fraction"] = 1 - tot / alltot if alltot else float("nan")
            wi = md.omega_imag
            out["frequency_imag_GHz"] = wi / (2 * np.pi) / 1e9
            out["quality_factor"] = md.omega / (-2 * wi) if wi < 0 else float("inf")
            vg = out["group_velocity_m_per_s"]
            # amplitude decay in space alpha = -Im(Omega)/v_g (1/m); power in dB: 20 log10(e) alpha
            alpha = -wi / vg if np.isfinite(vg) and vg != 0 else float("nan")
            out["attenuation_per_m"] = alpha
            out["loss_dB_per_cm"] = 20 / np.log(10) * alpha / 100
        out["family"] = classify(out)
        md.data.update(out)
        return out


    def _leaky_props(self, md: ElasticMode, out: dict[str, Any], tot: float, weight) -> None:
        alltot = self._scalar(weight * self.rho_fn * ufl.inner(md.u, md.u) * self.dx).real
        out["pml_energy_fraction"] = 1 - tot / alltot if alltot else float("nan")
        wi = md.omega_imag
        out["frequency_imag_GHz"] = wi / (2 * np.pi) / 1e9
        out["quality_factor"] = md.omega / (-2 * wi) if wi < 0 else float("inf")
        vg = out["group_velocity_m_per_s"]
        alpha = -wi / vg if np.isfinite(vg) and vg != 0 else float("nan")
        out["attenuation_per_m"] = alpha
        out["loss_dB_per_cm"] = 20 / np.log(10) * alpha / 100

    def _mode_properties_cyl(self, md: ElasticMode) -> dict[str, Any]:
        """Cylindrical coordinates: ``q`` is the azimuthal order ``m``; components are the cylindrical
        ``(r, phi, z)`` (z = rotation axis = mesh y, :mod:`capivarax.components`); integrals carry the weight ``r``; velocities refer to the reference radius
        (phase ``Omega R / m``, group ``R dOmega/dm``)."""
        u, dx = md.u, self.dx
        wr = self.r_weight
        rho = self.rho_fn * self.w_phys * wr
        tot = self._scalar(rho * ufl.inner(u, u) * dx).real
        comp = [self._scalar(rho * ufl.real(u[i] * ufl.conj(u[i])) * dx).real / tot for i in range(3)]
        frac = {reg.name: self._scalar(rho * ufl.inner(u, u) * dx(reg.tag)).real / tot for reg in self.solid_regions}
        R = self.cyl.R
        m = md.q
        qp = m / R
        out = {
            "index": md.index,
            "azimuthal_order": m,
            "reference_radius_um": R,
            "wavenumber_per_um": qp,
            "frequency_GHz": md.frequency_GHz,
            "omega_rad_per_s": md.omega,
            "phase_velocity_m_per_s": md.omega / (qp / UM) if m != 0 else float("inf"),
            "group_velocity_m_per_s": self.group_velocity(md),
            "displacement_fraction": {"r": comp[0], "phi": comp[2], "z": comp[1]},
            "axial_fraction": comp[1],
            "torsional_fraction": comp[2],
            "energy_fraction": frac,
            "residual": md.residual,
        }
        if self.pml is not None:
            self._leaky_props(md, out, tot, wr)
        out["family"] = ("antiplane" if comp[1] > 0.99 else "inplane" if comp[1] < 0.01 else "mixed") + f" m={m:g}"
        md.data.update(out)
        return out


def classify(props: dict[str, Any]) -> str:
    """Rough family label for a guide with rotational symmetry about ``settings.center``:
    ``T`` (torsional, n=0), ``L`` (longitudinal/radial, n=0), ``F`` (flexural, n=1), ``n2``, ``n3``...
    Meaningless when the cross-section is not circularly symmetric (then just ``mode``)."""
    n = props["azimuthal_order"]
    k = int(round(n))
    if abs(n - k) > 0.05:
        return "mode"
    if k == 0:
        return "T" if props["torsional_fraction"] > 0.5 else "L"
    if k == 1:
        return "F"
    return f"n{k}"
