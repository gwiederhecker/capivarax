"""Optical mode solver for straight waveguides (mixed Nedelec x Lagrange, complex PETSc/SLEPc).

Two drivers share one set of assembled blocks (see :mod:`capivarax.forms`):

* :meth:`OpticalModeSolver.solve_wavelength`: fixed ``k0``, quadratic
  eigenproblem in ``beta`` (SLEPc PEP, TOAR, shift-and-invert about
  ``beta_target = k0 * n_target``).  Materials are evaluated at that
  wavelength, so material dispersion is exact.  Works for lossy media.
* :meth:`OpticalModeSolver.solve_beta`: fixed real ``beta``, generalised
  eigenproblem in ``k0^2`` (SLEPc EPS, Krylov-Schur, shift-and-invert);
  Hermitian (GHEP) for lossless media.  Materials are frozen at
  ``material_wavelength``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix
from dolfinx.mesh import exterior_facet_indices, locate_entities_boundary
from petsc4py import PETSc
from slepc4py import SLEPc

from .forms import build_forms, curl_parts, field_vector
from .geometry import MeshBundle
from .materials import MaterialLibrary
from .transforms import (Composite, CoordinateTransform, Helicoidal, Identity, axisymmetric_tensor_error,
                         cylindrical_part)

__all__ = ["OpticalModeSolver", "Mode", "SolverSettings"]

if not np.issubdtype(PETSc.ScalarType, np.complexfloating):  # pragma: no cover
    raise ImportError("capivarax needs a complex PETSc/SLEPc build (petsc=*=complex*)")


@dataclass
class SolverSettings:
    element_family: str = "N1curl"  # N1curl (first kind) or N2curl (second kind)
    degree: int = 2
    boundary: dict[str, str] = field(default_factory=lambda: {"default": "pec"})
    tol: float = 1e-10
    max_it: int = 500
    ncv: int | None = None
    #: keep only modes carrying at least ``min_power_fraction`` of their power in ``region``
    select_region: str | None = None
    select_min_fraction: float = 0.5
    select_candidates: int | None = None  # eigenpairs computed per solve when selecting (default 4 x num_modes, >= 16)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SolverSettings":
        d = dict(d or {})
        el = d.get("element", {}) or {}
        b = d.get("boundary", "pec")
        if isinstance(b, str):
            b = {"default": b}
        return cls(
            element_family=el.get("family", "N1curl"),
            degree=int(el.get("degree", 2)),
            boundary={k: str(v).lower() for k, v in b.items()},
            tol=float(d.get("tolerance", 1e-10)),
            max_it=int(d.get("max_iterations", 500)),
            ncv=d.get("ncv"),
            select_region=(d.get("select") or {}).get("region"),
            select_min_fraction=float((d.get("select") or {}).get("min_power_fraction", 0.5)),
            select_candidates=(d.get("select") or {}).get("candidates"),
        )


@dataclass
class Mode:
    index: int
    wavelength: float  # um
    k0: float  # 1/um
    beta: complex  # 1/um
    residual: float
    u: fem.Function  # mixed (e_t, e_z), normalised to unit power
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def neff(self) -> complex:
        return self.beta / self.k0


class OpticalModeSolver:
    """Assemble and solve the waveguide eigenproblem on a tagged mesh."""

    def __init__(
        self,
        bundle: MeshBundle,
        library: MaterialLibrary,
        settings: SolverSettings | None = None,
        transform: CoordinateTransform | None = None,
        orientations: dict[str, Any] | None = None,
    ):
        self.bundle = bundle
        self.mesh = bundle.mesh
        self.lib = library
        self.settings = settings or SolverSettings()
        self.transform = transform or Identity()
        self.regions = bundle.geometry.all_regions
        self.orientation_override = orientations or {}
        #: axisymmetric resonator (geometry.coordinates: cylindrical): beta = m / R_ref
        self.cyl = cylindrical_part(self.transform)
        if self.cyl is not None and self.transform.twist_rate:
            raise ValueError("cylindrical coordinates cannot be combined with a twist")
        for r in self.regions:
            if r.material not in library:
                raise KeyError(f"region {r.name!r}: material {r.material!r} not in library {library.names()}")

        msh = self.mesh
        cell = msh.basix_cell()
        s = self.settings
        lag_deg = s.degree if s.element_family == "N1curl" else s.degree + 1
        Ne = element(s.element_family, cell, s.degree, dtype=PETSc.RealType)
        La = element("Lagrange", cell, lag_deg, dtype=PETSc.RealType)
        self.V = fem.functionspace(msh, mixed_element([Ne, La]))
        self.T = fem.functionspace(msh, ("DG", 0, (3, 3)))
        self.eps_fn = fem.Function(self.T, name="eps")
        self.mu_fn = fem.Function(self.T, name="mu")
        md = {}
        qd = getattr(self.transform, "quadrature_degree", None)
        if not self.transform.is_identity():
            # Rational (inverse-Jacobian) coefficients would make UFL's degree estimate explode.
            md = {"quadrature_degree": int(qd or 2 * s.degree + 2 * (msh.geometry.cmap.degree - 1) + 2)}
        self.dx = ufl.Measure("dx", domain=msh, subdomain_data=bundle.cell_tags, metadata=md)
        x = ufl.SpatialCoordinate(msh)
        self._x = x
        self.transform.setup(msh)
        self.w_phys = self.transform.physical_weight(x)  # 0 inside a PML: power integrals skip it
        eps_t, mu_t = self.transform.apply(self.eps_fn, self.mu_fn, x)
        self.eps_expr, self.nu_expr = eps_t, ufl.inv(mu_t)
        f = build_forms(self.V, self.eps_expr, self.nu_expr, self.dx)
        self._forms = {k: fem.form(getattr(f, k)) for k in ("K0", "K1", "K2", "M")}
        self.bcs = self._make_bcs()
        self._wl_assembled: float | None = None
        self.mats: dict[str, PETSc.Mat] = {}

    # ------------------------------------------------------------------ setup
    def region_rotation(self, region) -> np.ndarray:
        spec = self.orientation_override.get(region.name, region.orientation)
        return self.lib[region.material].rotation(spec)

    def region_eps(self, region, wl: float) -> np.ndarray:
        m = self.lib[region.material]
        R = self.region_rotation(region)
        return R @ m.eps_crystal(wl) @ R.T

    def region_mu(self, region) -> np.ndarray:
        m = self.lib[region.material]
        R = self.region_rotation(region)
        return R @ m.mu_r @ R.T

    def set_wavelength(self, wl: float) -> None:
        """Fill the per-cell tensors for vacuum wavelength ``wl`` (um)."""
        dom = self.bundle.geometry.domain
        n_dom = float(np.sqrt(self.region_eps(dom, wl)[0, 0].real)) if dom.material in self.lib else None
        self.transform.set_wavelength(wl, n_domain=n_dom, n_target=getattr(self, "_n_target_hint", None))
        ct = self.bundle.cell_tags
        dm = self.T.dofmap
        e_arr = self.eps_fn.x.array.reshape(-1, 9)
        m_arr = self.mu_fn.x.array.reshape(-1, 9)
        e_arr[:] = np.nan
        for r in self.regions:
            cells = ct.find(r.tag)
            if cells.size == 0:
                continue
            dofs = dm.list[cells, 0]
            e_arr[dofs] = self.region_eps(r, wl).reshape(9)
            m_arr[dofs] = self.region_mu(r).reshape(9)
        if np.isnan(e_arr).any():
            raise RuntimeError("some cells have no material (untagged cells)")
        if self.transform.twist_rate != 0.0:
            self.check_isotropic(wl)
        if self.cyl is not None and self.cyl.tensor_frame == "lab":
            self.check_axisymmetric(wl)
        self.eps_fn.x.scatter_forward()
        self.mu_fn.x.scatter_forward()

    def check_isotropic(self, wl: float, tol: float = 1e-12) -> None:
        """Twisted guides are restricted to isotropic media for now: raise otherwise.

        (A medium whose crystal axes co-rotate with the twist would also be helically invariant,
        but a fixed-frame anisotropic crystal is not; neither is supported yet.)
        """
        for r in self.regions:
            for label, T in (("permittivity", self.region_eps(r, wl)), ("permeability", self.region_mu(r))):
                T = np.asarray(T)
                ref = T[0, 0]
                off = np.abs(T - ref * np.eye(3)).max()
                if off > tol * max(abs(ref), 1.0):
                    raise ValueError(
                        f"twisted guide: region {r.name!r} ({r.material}) has an anisotropic {label}; "
                        "twist is supported for isotropic materials only")

    def check_axisymmetric(self, wl: float, tol: float = 1e-9) -> None:
        """Cylindrical coordinates with lab-frame tensors: every tensor must be invariant under
        rotations about the axis (y), otherwise the structure is not a body of revolution."""
        for r in self.regions:
            for label, T in (("permittivity", self.region_eps(r, wl)), ("permeability", self.region_mu(r))):
                if axisymmetric_tensor_error(T) > tol:
                    raise ValueError(
                        f"cylindrical coordinates: region {r.name!r} ({r.material}) has a {label} that is not "
                        "invariant under rotation about the rotation axis z (mesh y), so the resonator is not "
                        "axisymmetric in the lab frame. Orient the crystal with its optic axis along the rotation "
                        "axis (lab y, e.g. z-cut), or set "
                        "geometry.coordinates.tensor_frame: local (crystal axes co-rotating with phi)")

    def neff_cap_factor(self) -> float:
        """Largest physical n_eff / n_max: 1 for a straight guide; r_max / R_ref in cylindrical
        coordinates (n_eff is referred to the reference radius)."""
        if self.cyl is None:
            return 1.0
        x1 = self.bundle.geometry.bounding_box()[2]
        return max(1.0, (x1 - self.cyl.axis) / self.cyl.R)

    def max_index(self, wl: float) -> float:
        return max(self.lib[r.material].max_index(wl) for r in self.regions)

    def _boundary_facets(self) -> np.ndarray:
        msh = self.mesh
        fdim = msh.topology.dim - 1
        msh.topology.create_connectivity(fdim, msh.topology.dim)
        b = self.settings.boundary
        default = b.get("default", "pec")
        sides = {k: v for k, v in b.items() if k != "default"}
        all_facets = exterior_facet_indices(msh.topology)
        if not sides:
            return all_facets if default == "pec" else np.zeros(0, np.int32)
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
        side_facets = {k: locate_entities_boundary(msh, fdim, f) for k, f in locs.items()}
        pec = set(all_facets.tolist()) if default == "pec" else set()
        for name, kind in sides.items():
            if kind == "pec":
                pec |= set(side_facets[name].tolist())
            elif kind == "pmc":
                pec -= set(side_facets[name].tolist())
            else:
                raise ValueError(f"boundary type {kind!r} not supported (pec, pmc)")
        # A facet shared by two sides (corner) keeps PEC if any side says PEC.
        for name, kind in sides.items():
            if kind == "pec":
                pec |= set(side_facets[name].tolist())
        return np.array(sorted(pec), dtype=np.int32)

    def _make_bcs(self):
        facets = self._boundary_facets()
        fdim = self.mesh.topology.dim - 1
        dofs = fem.locate_dofs_topological(self.V, fdim, facets)
        zero = fem.Function(self.V)
        zero.x.array[:] = 0.0
        return [fem.dirichletbc(zero, dofs)]

    def assemble(self, wl: float, diag: dict[str, float] | None = None) -> dict[str, PETSc.Mat]:
        """Assemble K0, K1, K2, M at wavelength ``wl``.

        ``diag`` gives the value placed on constrained (PEC) rows of each block.
        """
        diag = diag or {"K0": 1.0, "K1": 0.0, "K2": 0.0, "M": 0.0}
        self.set_wavelength(wl)
        mats = {}
        for k, f in self._forms.items():
            A = assemble_matrix(f, bcs=self.bcs, diag=diag[k])
            A.assemble()
            mats[k] = A
        self.mats = mats
        self._wl_assembled = wl
        return mats

    # ---------------------------------------------------------------- drivers
    def _linear_solver_setup(self, st: SLEPc.ST) -> None:
        st.setType(SLEPc.ST.Type.SINVERT)
        ksp = st.getKSP()
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")

    def _nev(self, num_modes: int) -> int:
        if self.settings.select_region is None:
            return num_modes
        return int(self.settings.select_candidates or max(4 * num_modes, 16))

    def solve_wavelength(self, wl: float, num_modes: int = 4, n_target: float | None = None,
                         backward: bool = False) -> list[Mode]:
        """Fixed wavelength (um): quadratic eigenproblem in beta.

        ``backward=True``: the modes propagating towards -z (``Re beta < 0``, shift at
        ``-k0 n_target``), ordered by decreasing ``|Re n_eff|`` as the forward ones."""
        k0 = 2 * np.pi / wl
        sgn = -1.0 if backward else 1.0
        nev = self._nev(num_modes)
        # Default shift just above the largest material index: never exactly on a
        # (TEM-like) eigenvalue, and nearest to the most confined modes.
        n_target = n_target if n_target is not None else self.max_index(wl) * (1 + 1e-3)
        self._n_target_hint = float(np.real(n_target))
        m = self.assemble(wl)
        A0 = m["K0"].copy()
        A0.axpy(-(k0**2), m["M"])  # M has 0 on constrained rows, K0 has 1
        pep = SLEPc.PEP().create(self.mesh.comm)
        pep.setOperators([A0, m["K1"], m["K2"]])
        pep.setProblemType(SLEPc.PEP.ProblemType.GENERAL)
        pep.setType(SLEPc.PEP.Type.TOAR)
        pep.setDimensions(nev=nev, ncv=self.settings.ncv or max(2 * nev + 10, 24))
        pep.setTolerances(tol=self.settings.tol, max_it=self.settings.max_it)
        pep.setTarget(sgn * k0 * n_target)
        self._last_target = sgn * k0 * n_target
        pep.setWhichEigenpairs(SLEPc.PEP.Which.TARGET_MAGNITUDE)
        pep.setScale(SLEPc.PEP.Scale.SCALAR)
        self._linear_solver_setup(pep.getST())
        pep.setFromOptions()
        pep.solve()
        modes = []
        for i in range(pep.getConverged()):
            u = fem.Function(self.V)
            beta = pep.getEigenpair(i, u.x.petsc_vec)
            u.x.scatter_forward()
            res = pep.computeError(i, SLEPc.PEP.ErrorType.BACKWARD)
            modes.append(Mode(i, wl, k0, complex(beta), float(res), u))
        pep.destroy()
        A0.destroy()
        return self._finalise(modes, wl, num_modes, sgn)

    def solve_beta(self, beta: float, material_wavelength: float, num_modes: int = 4, n_target: float | None = None) -> list[Mode]:
        """Fixed real propagation constant ``beta`` (1/um): eigenproblem in k0^2."""
        n_target = n_target if n_target is not None else self.max_index(material_wavelength) * (1 + 1e-3)
        k0_t = beta / n_target
        nev = self._nev(num_modes)
        self._n_target_hint = float(np.real(n_target))
        big = 1e6 * k0_t**2  # constrained rows -> eigenvalue far from the target
        m = self.assemble(material_wavelength, diag={"K0": big, "K1": 0.0, "K2": 0.0, "M": 1.0})
        A = m["K0"].copy()
        A.axpy(beta, m["K1"])
        A.axpy(beta**2, m["K2"])
        hermitian = self._is_hermitian(A) and self._is_hermitian(m["M"])
        eps = SLEPc.EPS().create(self.mesh.comm)
        eps.setOperators(A, m["M"])
        eps.setProblemType(SLEPc.EPS.ProblemType.GHEP if hermitian else SLEPc.EPS.ProblemType.GNHEP)
        eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
        eps.setDimensions(nev=nev, ncv=self.settings.ncv or max(2 * nev + 10, 24))
        eps.setTolerances(tol=self.settings.tol, max_it=self.settings.max_it)
        eps.setTarget(k0_t**2)
        eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
        self._linear_solver_setup(eps.getST())
        eps.setFromOptions()
        eps.solve()
        modes = []
        for i in range(eps.getConverged()):
            u = fem.Function(self.V)
            lam = eps.getEigenpair(i, u.x.petsc_vec)
            u.x.scatter_forward()
            k0 = complex(np.sqrt(lam))
            res = eps.computeError(i, SLEPc.EPS.ErrorType.RELATIVE)
            modes.append(Mode(i, 2 * np.pi / k0.real, k0.real, complex(beta), float(res), u, {"k0_complex": k0}))
        eps.destroy()
        A.destroy()
        # Re-assemble with PEP diagonal convention for post-processing.
        self.assemble(material_wavelength)
        out = []
        for md in modes:
            kc = md.data["k0_complex"]
            # (k0 ~ 0: discrete gradient fields, the kernel of the curl-curl operator)
            if not np.isfinite(kc) or kc.real <= 1e-2 * k0_t or kc.real > 1e2 * k0_t:
                continue
            out.append(md)
        # Fixed-beta: lower k0 (higher n_eff) first
        out.sort(key=lambda md: md.k0)
        for md in out:
            self._normalise(md)
        out = self._select(out)[:num_modes]
        for i, md in enumerate(out):
            md.index = i
        return out

    @staticmethod
    def _is_hermitian(A: PETSc.Mat, tol: float = 1e-12) -> bool:
        B = A.duplicate(copy=True)
        B.hermitianTranspose()
        B.axpy(-1.0, A)
        return B.norm() <= tol * max(A.norm(), 1.0)

    def _finalise(self, modes: list[Mode], wl: float, num_modes: int, sgn: float = 1.0) -> list[Mode]:
        nmax = self.max_index(wl)
        k0 = 2 * np.pi / wl
        cap = nmax * self.neff_cap_factor() * (1 + 1e-6)
        keep = [md for md in modes if sgn * md.beta.real > 0 and sgn * md.beta.real / k0 <= cap]
        # Keep the modes nearest the shift (SLEPc may converge more than requested; with a PML
        # these extra ones are often layer modes of higher Re(n_eff)), then order by Re(n_eff).
        tgt = getattr(self, "_last_target", None)
        if tgt is not None:
            keep.sort(key=lambda md: abs(md.beta - tgt))
            keep = keep[:num_modes]
        keep.sort(key=lambda md: -sgn * md.beta.real)
        if self.settings.select_region is None:
            keep = keep[:num_modes]
        for md in keep:
            self._normalise(md)
        keep = self._select(keep)[:num_modes]
        for i, md in enumerate(keep):
            md.index = i
        return keep

    def _select(self, modes: list[Mode]) -> list[Mode]:
        """Apply ``solver.select``: drop modes with too little power in the selected region."""
        name = self.settings.select_region
        if name is None:
            return modes
        regs = [r for r in self.regions if r.name == name]
        if not regs:
            raise ValueError(f"solver.select.region {name!r} is not a region ({[r.name for r in self.regions]})")
        tag = regs[0].tag
        out = []
        for md in modes:
            E, H = self.fields(md.u, md.beta, md.k0)
            Sz = 0.5 * self.w_phys * ufl.real(E[0] * ufl.conj(H[1]) - E[1] * ufl.conj(H[0]))
            tot = self._scalar(Sz * self.dx).real
            frac = self._scalar(Sz * self.dx(tag)).real / tot if tot else 0.0
            md.data["selected_power_fraction"] = frac
            if frac >= self.settings.select_min_fraction:
                out.append(md)
        return out

    def overlap(self, u_ref: fem.Function, u: fem.Function) -> float:
        """|u_ref^H M u| / sqrt(u_ref^H M u_ref  u^H M u) with the current mass matrix (same mesh)."""
        M = self.mats["M"]
        a, b = u_ref.x.petsc_vec, u.x.petsc_vec
        tmp = b.duplicate()
        M.mult(b, tmp)
        ab = tmp.dot(a)
        M.mult(b, tmp)
        bb = tmp.dot(b)
        M.mult(a, tmp)
        aa = tmp.dot(a)
        return float(abs(ab) / np.sqrt(abs(aa) * abs(bb)))

    def z_mirror_symmetric(self, wl: float, tol: float = 1e-12) -> bool:
        """Every region's eps and mu invariant under z -> -z (no xz / yz entries), no twist or transform."""
        if not self.transform.is_identity():
            return False
        for r in self.regions:
            for T in (self.region_eps(r, wl), self.region_mu(r)):
                T = np.asarray(T)
                if np.abs(T[:2, 2]).max() > tol * np.abs(T).max() or np.abs(T[2, :2]).max() > tol * np.abs(T).max():
                    return False
        return True

    def mirror_mode(self, md: Mode) -> Mode:
        """The z-mirror image of a mode: ``(e_t, e_z) -> (e_t, -e_z)``, ``beta -> -beta`` (the mode
        travelling the other way with the same transverse field; exact when the media are z-mirror
        symmetric, :meth:`z_mirror_symmetric`).  Keeps the polarisation of a degenerate pair."""
        u = fem.Function(self.V)
        u.x.array[:] = md.u.x.array
        _, zmap = self.V.sub(1).collapse()
        u.x.array[np.asarray(zmap)] *= -1
        u.x.scatter_forward()
        out = Mode(md.index, md.wavelength, md.k0, -md.beta, md.residual, u, {"mirrored_from": md.index})
        return out

    def track(self, wavelengths, start_mode: int = 0, num_modes: int = 6, n_target: float | None = None,
              props: bool = True, verbose: bool = False) -> list[Mode]:
        """Follow one mode across a wavelength list by maximum field overlap with the previous point.

        The first wavelength picks mode ``start_mode`` (ordered by decreasing n_eff); later points
        pick the candidate with the largest M-weighted overlap.  The mesh is fixed, so dof vectors
        are directly comparable.  ``md.data['overlap']`` records the overlap (close to 1 for a
        clean track; a drop flags a crossing or anticrossing).
        """
        out: list[Mode] = []
        prev: Mode | None = None
        for wl in wavelengths:
            cands = self.solve_wavelength(float(wl), num_modes, n_target)
            if not cands:
                raise RuntimeError(f"no modes found at {wl} um")
            if prev is None:
                if start_mode >= len(cands):
                    raise RuntimeError(f"only {len(cands)} modes at {wl} um; cannot start from mode {start_mode}")
                pick, ov = cands[start_mode], 1.0
            else:
                ovs = [self.overlap(prev.u, c.u) for c in cands]
                k = int(np.argmax(ovs))
                pick, ov = cands[k], ovs[k]
            pick.data["overlap"] = ov
            if props:
                self.mode_properties(pick, group_index=True)
            if verbose:
                print(f"  {wl:.5f} um  neff={pick.neff.real:.8f}  overlap={ov:.4f}")
            out.append(pick)
            prev = pick
        return out

    # ------------------------------------------------------------ post-process
    def fields(self, u: fem.Function, beta: complex, k0: float, physical: bool = False):
        """UFL expressions for E and Z0*H of a mode (``Z0 H = mu^-1 curl E / (i k0)``).

        By default the components are the computational (covariant) ones; with a coordinate
        transform the power flux through the cross-section is ``0.5 Re int (E~ x H~*)_z`` in
        these components.  ``physical=True`` returns the lab-frame Cartesian components at
        ``z = 0`` (``J^{-T} E~``), used for intensities, effective area, Kerr coefficient and
        angular momentum.  Without a transform both are the same.
        """
        et, ez = ufl.split(u)
        E = field_vector(et, ez)
        P, Q = curl_parts(et, ez)
        H = self.nu_expr * (P + 1j * beta * Q) / (1j * k0)
        if physical and not self.transform.is_identity():
            E = self.transform.physical(E, self._x)
            H = self.transform.physical(H, self._x)
        return E, H

    def _scalar(self, expr) -> complex:
        val = fem.assemble_scalar(fem.form(expr))
        return complex(self.mesh.comm.allreduce(val))

    def _normalise(self, md: Mode) -> None:
        """Scale to unit power flux 0.5 Re int (E x Z0 H*)_z dA = 1 and fix the phase."""
        E, H = self.fields(md.u, md.beta, md.k0)
        Sz = 0.5 * (E[0] * ufl.conj(H[1]) - E[1] * ufl.conj(H[0]))
        p = self._scalar(self.w_phys * Sz * self.dx)
        if abs(p) > 0:
            md.u.x.array[:] /= np.sqrt(abs(p.real)) if p.real != 0 else np.sqrt(abs(p))
        # Phase: make the largest-magnitude dof real positive.
        arr = md.u.x.array
        imax = int(np.argmax(np.abs(arr)))
        loc = arr[imax]
        gmax = self.mesh.comm.allreduce((abs(loc), self.mesh.comm.rank), op=__import__("mpi4py").MPI.MAXLOC)
        ph = self.mesh.comm.bcast(loc / abs(loc) if abs(loc) > 0 else 1.0, root=gmax[1])
        md.u.x.array[:] /= ph
        md.u.x.scatter_forward()
        md.data["power_raw"] = p

    def mode_properties(self, md: Mode, group_index: bool = True) -> dict[str, Any]:
        """Scalar mode data for structured output."""
        Ec, Hc = self.fields(md.u, md.beta, md.k0)
        dx = self.dx
        w = self.w_phys  # integrals over the physical region only (PML excluded)
        Sz = 0.5 * w * ufl.real(Ec[0] * ufl.conj(Hc[1]) - Ec[1] * ufl.conj(Hc[0]))
        P_tot = self._scalar(Sz * dx).real
        E, _ = self.fields(md.u, md.beta, md.k0, physical=True)
        Ex2 = self._scalar(w * ufl.real(E[0] * ufl.conj(E[0])) * dx).real
        Ey2 = self._scalar(w * ufl.real(E[1] * ufl.conj(E[1])) * dx).real
        Ez2 = self._scalar(w * ufl.real(E[2] * ufl.conj(E[2])) * dx).real
        E2 = w * ufl.real(ufl.inner(E, E))
        aeff = (self._scalar(E2 * dx).real ** 2) / self._scalar(E2 * E2 * dx).real
        frac = {}
        for r in self.regions:
            frac[r.name] = self._scalar(Sz * dx(r.tag)).real / P_tot if P_tot else float("nan")
        neff = md.beta / md.k0
        out = {
            "index": md.index,
            "wavelength_um": md.wavelength,
            "k0_per_um": md.k0,
            "beta_per_um": [md.beta.real, md.beta.imag],
            "neff": [neff.real, neff.imag],
            "loss_dB_per_cm": float(20 * np.log10(np.e) * md.beta.imag * 1e4),
            "te_fraction": Ex2 / (Ex2 + Ey2) if (Ex2 + Ey2) > 0 else float("nan"),
            "longitudinal_fraction": Ez2 / (Ex2 + Ey2 + Ez2),
            "power_fraction": frac,
            "effective_area_um2": float(aeff),
            "residual": md.residual,
        }
        if self.transform.pml_part() is not None:
            E2all = ufl.real(ufl.inner(E, E))
            tot = self._scalar(E2all * dx).real
            out["pml_energy_fraction"] = 1 - self._scalar(w * E2all * dx).real / tot if tot else float("nan")
        if self.cyl is None:
            out.update(self.polarisation_data(md, E))
        if group_index:
            out["group_index"] = self.group_index(md)
        if self.cyl is not None:
            out.update(self.resonator_data(md, out.get("group_index")))
        if any(self.lib[r.material].n2 is not None for r in self.regions):
            out.update(self.nonlinear_gamma(md))
        md.data.update(out)
        return out

    def resonator_data(self, md: Mode, ng: float | None = None) -> dict[str, Any]:
        """Cylindrical coordinates: azimuthal order ``m = beta R_ref`` and resonator figures.

        At fixed wavelength ``m`` is in general not an integer (a resonance needs an integer
        ``m``); with a PML ``Im m > 0`` is the radiation loss per radian.  With the group index at
        ``R_ref`` (``n_g = dbeta/dk0``): free spectral range ``c / (2 pi R n_g)`` and radiation
        quality factor ``Q = k0 n_g R / (2 Im m)`` (temporal decay of the resonance at integer m)."""
        R = self.cyl.R
        m = md.beta * R
        out: dict[str, Any] = {"azimuthal_order": [m.real, m.imag], "reference_radius_um": R,
                               "nearest_integer_order": int(round(m.real))}
        if ng is not None and np.isfinite(ng) and ng > 0:
            c = 299792458.0
            out["fsr_GHz"] = c / (2 * np.pi * R * 1e-6 * ng) / 1e9
            if self.transform.pml_part() is not None:  # radiation Q (closed resonators: Im m is round-off)
                out["quality_factor"] = float(md.k0 * ng * R / (2 * m.imag)) if m.imag > 0 else float("inf")
        return out

    def polarisation_data(self, md: Mode, E=None) -> dict[str, Any]:
        """Spin and total angular momentum of a mode (lab-frame fields at z = 0).

        ``circular_polarisation`` = int 2 Im(E_x* E_y) / int (|E_x|^2 + |E_y|^2) in [-1, 1]: +1 for
        ``E ~ x + i y`` (field rotating from +x to +y in time, spin along +z with
        ``exp(-i omega t)``), 0 for linear polarisation.

        ``angular_momentum_jz`` = <E| -i d_phi + S_z |E> / <E|E> about the twist axis (the origin
        without twist), with ``(S_z E) = (-i E_y, i E_x, 0)``.  For a guide with continuous rotational
        symmetry it is the integer total angular momentum ``j`` of the mode (HE11: +-1, TE01/TM01: 0,
        HE21/EH11: +-2).  With twist rate ``alpha`` the solver's ``beta`` (twisted frame) is related to
        the lab-frame propagation constant by ``beta_lab = beta - j alpha`` (exact under rotational
        symmetry); ``beta_lab_estimate_per_um`` uses the rounded ``j`` and is reported only with twist.
        """
        if E is None:
            E, _ = self.fields(md.u, md.beta, md.k0, physical=True)
        xc, yc = self.transform.center if isinstance(self.transform, Helicoidal) else (0.0, 0.0)
        if isinstance(self.transform, Composite):
            for p in self.transform.parts:
                if isinstance(p, Helicoidal):
                    xc, yc = p.center
        X, Y = self._x[0] - xc, self._x[1] - yc
        dx = self.dx
        w = self.w_phys  # physical region only (PML excluded)
        Et2 = self._scalar(w * ufl.real(E[0] * ufl.conj(E[0]) + E[1] * ufl.conj(E[1])) * dx).real
        E2 = self._scalar(w * ufl.real(ufl.inner(E, E)) * dx).real
        spin = self._scalar(w * 2 * ufl.imag(ufl.conj(E[0]) * E[1]) * dx).real
        # orbital: sum_c conj(E_c) (-i)(x d_y - y d_x) E_c
        orb = 0
        for c in range(3):
            orb += ufl.conj(E[c]) * (-1j) * (X * E[c].dx(1) - Y * E[c].dx(0))
        Lz = self._scalar(w * orb * dx).real
        out: dict[str, Any] = {
            "circular_polarisation": spin / Et2 if Et2 > 0 else float("nan"),
            "angular_momentum_jz": (Lz + spin) / E2 if E2 > 0 else float("nan"),
        }
        a = self.transform.twist_rate
        if a:
            jz = out["angular_momentum_jz"]
            j = round(jz) if np.isfinite(jz) else 0
            out["twist_rate_rad_per_um"] = a
            if np.isfinite(jz) and abs(jz - j) <= 0.25:
                out["beta_lab_estimate_per_um"] = md.beta.real - j * a
                out["neff_lab_estimate"] = (md.beta.real - j * a) / md.k0
            else:  # not an angular-momentum eigenstate: no single lab-frame wavenumber
                out["beta_lab_estimate_per_um"] = float("nan")
                out["neff_lab_estimate"] = float("nan")
        return out

    # ------------------------------------------------------------ nonlinear
    def _kerr_weight(self, wl: float) -> fem.Function:
        """Per-cell n2 * n^2 (m^2/W), n^2 = mean of the real diagonal of eps_lab."""
        W = fem.functionspace(self.mesh, ("DG", 0))
        w = fem.Function(W)
        ct = self.bundle.cell_tags
        for r in self.regions:
            cells = ct.find(r.tag)
            if cells.size == 0:
                continue
            mat = self.lib[r.material]
            n_sq = float(np.trace(self.region_eps(r, wl)).real / 3)
            w.x.array[W.dofmap.list[cells, 0]] = mat.n2_at(wl) * n_sq
        w.x.scatter_forward()
        return w

    def nonlinear_gamma(self, md: Mode) -> dict[str, float]:
        """Full-vectorial Kerr coefficient (Afshar and Monro, Opt. Express 17, 2298 (2009)):

        gamma = k0 (eps0/mu0) int n^2 n2 (2|e|^4 + |e.e|^2)/3 dA / |int Re(e x h*).z dA|^2.

        With this solver's normalisation (0.5 Re int e x Z0 h* = 1) the impedances cancel and
        gamma = k0 int n^2 n2 (2|E|^4 + |E.E|^2)/3 dA / 4.  Returned in 1/(W m).  In the scalar,
        weakly guiding limit it reduces to k0 n2 / A_eff.
        """
        E, _ = self.fields(md.u, md.beta, md.k0, physical=True)
        EE = ufl.inner(E, E)  # |E|^2 (real)
        Ed = E[0] * E[0] + E[1] * E[1] + E[2] * E[2]  # E.E (complex, no conjugate)
        integrand = (2 * EE * EE + Ed * ufl.conj(Ed)) / 3
        w = self._kerr_weight(md.wavelength)
        I = self._scalar(self.w_phys * w * ufl.real(integrand) * self.dx).real  # (m^2/W) / um^2
        gamma = md.k0 * 1e6 * I * 1e12 / 4.0
        return {"gamma_per_W_per_m": gamma}

    def kerr_overlap_integrals(self, mds: list[Mode], quartets, chi3_wavelength: float,
                               reference: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Four-mode Kerr overlaps ``K_{mu nu eta rho} = 1/4 int n^2 n2 F dA`` (1/W), unit-power fields.

        ``F = [(e_mu*.e_nu)(e_eta.e_rho*) + (e_mu*.e_eta)(e_nu.e_rho*) + (e_mu*.e_rho*)(e_nu.e_eta)] / 3``
        (isotropic chi(3), Kleinman), the coupling of ``a_nu a_eta a_rho*`` into ``a_mu``.  ``n^2 n2``
        (= 3 chi(3) / (4 eps0 c)) is evaluated once, at ``chi3_wavelength``, so chi(3) is frequency
        independent.  The diagonal is ``K_iiii = gamma_i / k0_i`` (:meth:`nonlinear_gamma`).

        Phase gauge: each mode is multiplied by a unit phase that makes ``int e_i . e_ref* dA`` real
        positive (``ref = mds[reference]``), a smooth gauge along one mode family; FWM-type ``K``
        are complex in general and only meaningful in a consistent gauge.  Returns ``(K, phases)``.
        """
        Es = [self.fields(md.u, md.beta, md.k0, physical=True)[0] for md in mds]
        dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        cj = lambda a: ufl.as_vector([ufl.conj(a[i]) for i in range(3)])
        Eref = Es[reference]
        phases = np.ones(len(mds), complex)
        for i, E in enumerate(Es):
            p = self._scalar(self.w_phys * dot(E, cj(Eref)) * self.dx)
            if abs(p) > 0:
                phases[i] = np.conj(p) / abs(p)
        w = self._kerr_weight(chi3_wavelength)
        K = np.zeros(len(quartets), complex)
        for q, (m, n, e, r) in enumerate(quartets):
            a, b, c, d = cj(Es[m]), Es[n], Es[e], cj(Es[r])
            F = (dot(a, b) * dot(c, d) + dot(a, c) * dot(b, d) + dot(a, d) * dot(b, c)) / 3
            ph = np.conj(phases[m]) * phases[n] * phases[e] * np.conj(phases[r])
            K[q] = ph * self._scalar(self.w_phys * w * F * self.dx) * 1e12 / 4.0
        return K, phases

    def _left_vector(self, u: PETSc.Vec) -> PETSc.Vec:
        """Vector ``y`` such that ``y^H T(beta) = 0`` (as used by PETSc ``dot``).

        Lossless media: ``y = u`` (T Hermitian).  With a PML (complex symmetric tensors, no
        transverse-longitudinal coupling) ``T(beta)^T = T(-beta)`` and ``S T(beta) S = T(-beta)``
        with ``S`` flipping the sign of ``e_z``, so the left eigenvector is ``conj(S u)``.
        """
        # PML alone, or PML inside cylindrical coordinates (diagonal J: no added t-z coupling)
        plain_pml = self.transform.name == "pml" or (
            self.cyl is not None and isinstance(self.transform, Composite) and len(self.transform.parts) == 2
            and self.transform.pml_part() is not None)
        if not plain_pml or self._has_tz_coupling():
            return u
        if not hasattr(self, "_ez_dofs"):
            _, self._ez_dofs = self.V.sub(1).collapse()
        y = u.copy()
        arr = y.getArray()
        arr[np.asarray(self._ez_dofs)[np.asarray(self._ez_dofs) < arr.size]] *= -1
        y.setArray(np.conj(arr))
        return y

    def _has_tz_coupling(self) -> bool:
        wl = self._wl_assembled or 1.55
        for r in self.regions:
            for T in (self.region_eps(r, wl), self.region_mu(r)):
                if np.abs(T[:2, 2]).max() > 1e-12 * np.abs(T).max() or np.abs(T[2, :2]).max() > 1e-12 * np.abs(T).max():
                    return True
        return False

    def group_index(self, md: Mode, rel_step: float = 1e-4) -> float:
        """n_g = 1 / (dk0/dbeta) from the Hellmann-Feynman relation, including material dispersion.

        ``u^H [ (K1 + 2 beta K2) dbeta - (2 k0 M + k0^2 dM/dk0) dk0 ] u = 0``.
        Exact for lossless media; for lossy media the real part is reported.
        """
        return self.group_indices([md], rel_step)[0]

    def group_indices(self, modes: list[Mode], rel_step: float = 1e-4) -> list[float]:
        """:meth:`group_index` of several modes of the same wavelength with one set of assemblies."""
        if not modes:
            return []
        wl, k0 = modes[0].wavelength, modes[0].k0
        if any(md.wavelength != wl for md in modes):
            raise ValueError("group_indices: all modes must have the same wavelength")
        tmp = modes[0].u.x.petsc_vec.duplicate()
        m = self.assemble(wl)
        vecs = [(md.u.x.petsc_vec, self._left_vector(md.u.x.petsc_vec)) for md in modes]

        def quad(A):
            out = []
            for u, left in vecs:
                A.mult(u, tmp)
                out.append(tmp.dot(left))  # left^H A u  (PETSc dot conjugates the 2nd arg: y^H x)
            return np.array(out)

        beta = np.array([md.beta for md in modes])
        num_b = quad(m["K1"]) + 2 * beta * quad(m["K2"])
        M0 = quad(m["M"])
        dk = rel_step * k0
        Mp = quad(self.assemble(2 * np.pi / (k0 + dk))["M"])
        Mm = quad(self.assemble(2 * np.pi / (k0 - dk))["M"])
        dM = (Mp - Mm) / (2 * dk)
        self.assemble(wl)
        num_k = 2 * k0 * M0 + k0**2 * dM
        return [float(v) for v in (num_k / num_b).real]
