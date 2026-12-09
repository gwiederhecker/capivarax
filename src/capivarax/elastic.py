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
solid touches can be clamped (``boundary: {default: free, bottom: fixed}``).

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
from dolfinx.mesh import create_submesh, exterior_facet_indices, locate_entities_boundary, meshtags
from petsc4py import PETSc
from slepc4py import SLEPc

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
    boundary: dict[str, str] = field(default_factory=lambda: {"default": "free"})
    tol: float = 1e-10
    max_it: int = 500
    ncv: int | None = None
    frequency_target_GHz: float | None = None  # shift; default: just below zero (lowest modes)
    center: tuple[float, float] = (0.0, 0.0)  # axis for azimuthal order / torsional fraction

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "ElasticSettings":
        d = dict(d or {})
        el = d.get("element", {}) or {}
        b = d.get("boundary", "free")
        if isinstance(b, str):
            b = {"default": b}
        if el.get("family", "Lagrange") not in ("Lagrange", "P", "CG"):
            raise ValueError("acoustic solver: element.family must be Lagrange")
        ft = d.get("frequency_target_GHz")
        return cls(
            degree=int(el.get("degree", 2)),
            boundary={k: str(v).lower() for k, v in b.items()},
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

    @property
    def frequency_GHz(self) -> float:
        return self.omega / (2 * np.pi) / 1e9


def _voigt_strains(u):
    """(S_t, S_z) as UFL 6-vectors (engineering shear strains, Voigt order xx yy zz yz xz xy)."""
    ux, uy, uz = u[0], u[1], u[2]
    St = ufl.as_vector([ux.dx(0), uy.dx(1), 0 * ux, uz.dx(1), uz.dx(0), ux.dx(1) + uy.dx(0)])
    Sz = ufl.as_vector([0 * ux, 0 * ux, uz, uy, ux, 0 * ux])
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
            self.mesh = sub
            self.cell_tags = meshtags(sub, tdim, np.arange(nsub, dtype=np.int32), sub_tags.astype(np.int32))
        else:
            self.mesh = pm
            self.cell_tags = ct
        msh = self.mesh
        s = self.settings
        el = element("Lagrange", msh.basix_cell(), s.degree, shape=(3,), dtype=PETSc.RealType)
        self.V = fem.functionspace(msh, el)
        self.C_fn = fem.Function(fem.functionspace(msh, ("DG", 0, (6, 6))), name="C")
        self.rho_fn = fem.Function(fem.functionspace(msh, ("DG", 0)), name="rho")
        self.dx = ufl.Measure("dx", domain=msh, subdomain_data=self.cell_tags)
        self._x = ufl.SpatialCoordinate(msh)
        self._fill_materials()

        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        Stu, Szu = _voigt_strains(u)
        Stv, Szv = _voigt_strains(v)
        C, rho, dx = self.C_fn, self.rho_fn, self.dx
        forms = {
            "K0": ufl.inner(C * Stu, Stv) * dx,
            "K1": (1j * ufl.inner(C * Szu, Stv) - 1j * ufl.inner(C * Stu, Szv)) * dx,
            "K2": ufl.inner(C * Szu, Szv) * dx,
            "M": rho * ufl.inner(u, v) * dx,
        }
        self._forms = {k: fem.form(f) for k, f in forms.items()}
        self.bcs = self._make_bcs()
        self.mats: dict[str, PETSc.Mat] = {}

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
            C_arr[Cd.list[cells, 0]] = (C / self.c_ref).reshape(36)
            r_arr[rd.list[cells, 0]] = self.region_density(r) / self.rho_ref
        if np.isnan(C_arr).any():
            raise RuntimeError("some solid cells have no stiffness")
        self.C_fn.x.scatter_forward()
        self.rho_fn.x.scatter_forward()

    @property
    def omega_scale(self) -> float:
        """Omega = sqrt(lambda) * omega_scale (rad/s), lambda the scaled eigenvalue (q in 1/um)."""
        return float(np.sqrt(self.c_ref / self.rho_ref) / UM)

    def shear_velocity_min(self) -> float:
        """Slowest bulk shear velocity estimate (m/s), sqrt(min_i C_ii(4..6)/rho) over solids."""
        return min(float(np.sqrt(np.diag(self.region_stiffness(r))[3:].min() / self.region_density(r)))
                   for r in self.solid_regions)

    def _make_bcs(self):
        b = self.settings.boundary
        default = b.get("default", "free")
        sides = {k: v for k, v in b.items() if k != "default"}
        for k, v in b.items():
            if v not in ("free", "fixed"):
                raise ValueError(f"acoustic boundary {k}: {v!r} not supported (free, fixed)")
        msh = self.mesh
        fdim = msh.topology.dim - 1
        msh.topology.create_connectivity(fdim, msh.topology.dim)
        facets = set()
        if default == "fixed":
            # all outer facets of the solid that lie on the domain boundary
            x0, y0, x1, y1 = self.bundle.geometry.bounding_box()
            tol = 1e-8 * max(x1 - x0, y1 - y0)
            ext = exterior_facet_indices(msh.topology)
            on_box = locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], x0, atol=tol) | np.isclose(x[0], x1, atol=tol)
                                              | np.isclose(x[1], y0, atol=tol) | np.isclose(x[1], y1, atol=tol))
            facets |= set(np.intersect1d(ext, on_box).tolist())
        if sides:
            x0, y0, x1, y1 = self.bundle.geometry.bounding_box()
            tol = 1e-8 * max(x1 - x0, y1 - y0)
            locs = {
                "left": lambda x: np.isclose(x[0], x0, atol=tol),
                "right": lambda x: np.isclose(x[0], x1, atol=tol),
                "bottom": lambda x: np.isclose(x[1], y0, atol=tol),
                "top": lambda x: np.isclose(x[1], y1, atol=tol),
            }
            unknown = set(sides) - set(locs)
            if unknown:
                raise ValueError(f"unknown boundary sides {unknown}; use left/right/top/bottom/default")
            for name, kind in sides.items():
                f = set(locate_entities_boundary(msh, fdim, locs[name]).tolist())
                facets = facets | f if kind == "fixed" else facets - f
        if not facets:
            return []
        dofs = fem.locate_dofs_topological(self.V, fdim, np.array(sorted(facets), dtype=np.int32))
        zero = fem.Function(self.V)
        zero.x.array[:] = 0.0
        return [fem.dirichletbc(zero, dofs)]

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
        ft = frequency_target_GHz if frequency_target_GHz is not None else self.settings.frequency_target_GHz
        ws = self.omega_scale
        if ft is None:
            # just below zero: lowest modes; never exactly 0 (rigid-body modes at q = 0)
            L = max(np.ptp(self.mesh.geometry.x[:, 0]), np.ptp(self.mesh.geometry.x[:, 1]))
            om_ref = self.shear_velocity_min() / UM * max(abs(q), 1.0 / L)
            sigma = -((1e-2 * om_ref / ws) ** 2)
        else:
            sigma = (2 * np.pi * ft * 1e9 / ws) ** 2
        lam_ref = (self.shear_velocity_min() / UM * max(abs(q), 1.0) / ws) ** 2
        big = 1e6 * max(lam_ref, abs(sigma), 1.0)
        m = self.assemble(diag={"K0": big, "K1": 0.0, "K2": 0.0, "M": 1.0})
        A = m["K0"].copy()
        A.axpy(q, m["K1"])
        A.axpy(q * q, m["K2"])
        eps = SLEPc.EPS().create(self.mesh.comm)
        eps.setOperators(A, m["M"])
        eps.setProblemType(SLEPc.EPS.ProblemType.GHEP)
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
            lam = eps.getEigenpair(i, u.x.petsc_vec)
            u.x.scatter_forward()
            lam = complex(lam).real
            if lam > 0.5 * big:
                continue  # constrained-row eigenvalue
            om = float(np.sqrt(max(lam, 0.0)) * ws)
            res = eps.computeError(i, SLEPc.EPS.ErrorType.RELATIVE)
            modes.append(ElasticMode(i, q, om, float(res), u, {"eigenvalue_scaled": lam}))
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

    def track(self, q_values, num_modes: int = 8) -> list[list[ElasticMode]]:
        return [self.solve_wavenumber(q, num_modes) for q in q_values]

    # ------------------------------------------------------------ post-process
    def _scalar(self, expr) -> complex:
        val = fem.assemble_scalar(fem.form(expr))
        return complex(self.mesh.comm.allreduce(val))

    def _normalise(self, md: ElasticMode) -> None:
        """Scale to int rho~ |u|^2 dA = 1 (rho~ = rho / rho_ref, lengths in um) and fix the phase."""
        n2 = self._scalar(self.rho_fn * ufl.inner(md.u, md.u) * self.dx).real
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

    def group_velocity(self, md: ElasticMode) -> float:
        """d Omega / d q (m/s) by Hellmann-Feynman: u^H (K1 + 2 q K2) u / (2 Omega u^H M u)."""
        if md.omega <= 0:
            return float("nan")
        m = self.mats or self.assemble()
        num = self._quad(m["K1"], md.u) + 2 * md.q * self._quad(m["K2"], md.u)
        den = self._quad(m["M"], md.u)
        dlam_dq = (num / den).real  # scaled lambda per (1/um)
        # Omega^2 = lambda ws^2; q[1/m] = q[1/um] / UM
        return float(dlam_dq * self.omega_scale**2 * UM / (2 * md.omega))

    def mode_properties(self, md: ElasticMode) -> dict[str, Any]:
        u, dx, rho = md.u, self.dx, self.rho_fn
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
        out["family"] = classify(out)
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
