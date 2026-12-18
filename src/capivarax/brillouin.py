r"""Brillouin (stimulated, SBS) gain of a straight waveguide from its optical and elastic modes.

Optics and acoustics are solved on the **same triangulation**: the elastic solver uses the solid
cells of the optical mesh (:class:`capivarax.elastic.ElasticModeSolver` keeps the parent cell of
every sub-mesh cell), and the displacement is carried cell by cell onto the optical mesh as a
discontinuous field of the same degree (exact copy).  Every overlap integral below is assembled
by quadrature on those common triangles; nothing is resampled.

Conventions (as in the solvers): fields ``~ exp(i(k z - omega t))``.  Pump ``E_p e^{i(beta_p z -
omega_p t)}``, Stokes ``E_s e^{i(beta_s z - omega_s t)}`` with ``omega_s = omega_p - Omega`` and
the acoustic wave ``u e^{i(q z - Omega t)}``.  Phase matching: ``q = beta_p - beta_s`` with signed
``beta_s``: forward scattering (Stokes along +z) ``q = beta_p - |beta_s|``, backward (Stokes along
-z, the backward-propagating Stokes field is used) ``q = beta_p + |beta_s|``.  Both optical modes
are taken at the pump wavelength (``Omega << omega``).

Coupling (Wolff et al., Phys. Rev. A 92, 013836 (2015), Eqs. 33 and 41, in the anisotropic form)::

    Q = Q_PE + Q_RO + Q_MB                                    [J/m]
    Q_PE = eps0 int E_s^* . dEps_pe[u^*] . E_p dA,   dEps_pe = -eps_r (p : S) eps_r
    Q_RO = eps0 int E_s^* . dEps_ro[u^*] . E_p dA,   dEps_ro = W eps_r - eps_r W
    Q_MB = eps0 oint (u^* . n) F_s^* . [tau(eps_1) - tau(eps_2)] . F_p dl

* ``S`` and ``W`` are the symmetric strain and the rotation (antisymmetric part of grad u) of the
  conjugate acoustic field ``u^*(x, y) e^{-iqz}`` (so ``d/dz -> -i q``): the Stokes polarisation
  is driven by ``dEps[U^*] E_p`` with ``U = u e^{i(qz - Omega t)}``.
* ``eps_r`` is the full lab-frame relative permittivity and ``p`` the full lab-frame photoelastic
  tensor (``Delta(eps^-1)_ij = p_ijkl S_kl``, ``p_ijkl = p_IJ`` in Voigt form, rotated as a
  4th-rank tensor).  ``-eps_r (p:S) eps_r`` is the exact first-order change of ``eps`` for a change
  of the impermeability; for an isotropic medium it is the familiar ``-n^4 p:S``.
* ``Q_RO`` is the roto-optic (Nelson-Lax) term: a local rotation ``W`` turns an anisotropic
  permittivity, ``eps -> (1 + W) eps (1 + W)^T``.  It vanishes for optically isotropic media.
* ``Q_MB`` (moving boundary) uses the anisotropic interface formula of Kottke, Farjadpour and
  Johnson, Phys. Rev. E 77, 036611 (2008): with the continuous field components ``F = (D_n,
  E_t, E_z)`` (``D_n`` in units of ``eps0``), ``tau(eps)`` has ``tau_nn = -1/eps_nn``,
  ``tau_na = eps_na/eps_nn``, ``tau_an = eps_an/eps_nn``, ``tau_ab = eps_ab - eps_an eps_nb /
  eps_nn`` (``a, b`` tangential).  ``n`` points from medium 1 to medium 2.  For isotropic media
  this is the usual ``(eps_1 - eps_2) E_par^* E_par - (1/eps_1 - 1/eps_2) D_n^* D_n``.

Gain (Wolff Eq. 91, rewritten as in Wiederhecker, Dainese and Mayer Alegre, APL Photonics 4,
071101 (2019), Eq. 9 and Appendix A)::

    G(Omega) = Q_m 2 omega / (m_eff Omega_m^2) |int f dA|^2  L(Omega)          [1/(W m)]
             = 4 omega Q_m |Q|^2 / (P_p P_s E_m)  L(Omega),
    L = (gamma/2)^2 / ((gamma/2)^2 + (Omega - Omega_m)^2),  gamma = Omega_m / Q_m,

with ``P = 2 Re int E x H^* . z dA`` and ``E_m = 2 Omega^2 int rho |u|^2 dA`` (Wolff's "+ c.c."
field normalisation; the gain is independent of it), the effective linear mass density
``m_eff = int rho |u|^2 dA / max|u|^2`` and the normalised integrands
``f = q_SBS / (max|u| sqrt(P_p P_s))`` (N/(W m^3) for volume terms, N/(W m^2) for line terms).
In the bulk plane-wave limit this gives ``g_B / A`` with the textbook backward gain ``g_B =
omega^2 n^7 p12^2 / (c^3 rho V Gamma)`` (checked in ``tests/test_brillouin.py``).

Every per-component number is reported: the photoelastic and roto-optic integrals split by
``(i, j)`` (``E_s,i^* dEps_ij E_p,j``), the moving-boundary integral split by ``(a, b)`` in the
local interface frame ``(n, t, z)``.  They are normalised as ``int f dA`` above (N/(W m)), so
they compare directly between modes and geometries and add up to the total coupling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.mesh import meshtags

from .elastic import ElasticMode, ElasticModeSolver
from .solver import Mode, OpticalModeSolver

__all__ = ["BrillouinCoupling", "phase_matching_wavenumber", "lorentzian", "gain_spectrum",
           "photoelastic_lab", "COMPONENTS", "MB_COMPONENTS"]

EPS0 = 8.8541878128e-12
Z0 = 376.730313668
C0 = 299792458.0
UM = 1e-6
AXES = "xyz"
COMPONENTS = [a + b for a in AXES for b in AXES]
MB_AXES = "ntz"  # interface frame: normal (medium 1 -> 2), in-plane tangent t = z x n, axis z
MB_COMPONENTS = [a + b for a in MB_AXES for b in MB_AXES]

_VOIGT = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}


def photoelastic_lab(p_voigt: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Lab-frame 4th-rank photoelastic tensor ``p_ijkl`` (3, 3, 3, 3) from the crystal-frame Voigt
    matrix (``Delta(eps^-1)_I = p_IJ S_J`` with engineering shear strains, i.e. ``p_ijkl = p_IJ``)
    and the rotation ``R`` (columns: crystal axes in lab coordinates)."""
    p = np.asarray(p_voigt, float)
    P = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    P[i, j, k, l] = p[_VOIGT[i, j], _VOIGT[k, l]]
    R = np.asarray(R, float)
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, P)


def phase_matching_wavenumber(beta_pump: float, beta_stokes: float, scattering: str) -> float:
    """Acoustic wavenumber ``q = beta_p -/+ |beta_s|`` (forward / backward; 1/um)."""
    sc = scattering.lower()
    if sc.startswith("f"):
        return float(abs(beta_pump) - abs(beta_stokes))
    if sc.startswith("b"):
        return float(abs(beta_pump) + abs(beta_stokes))
    raise ValueError(f"scattering must be 'forward' or 'backward', not {scattering!r}")


def lorentzian(f_GHz, f0_GHz: float, Q_m: float) -> np.ndarray:
    """Normalised (peak 1) Lorentzian of energy linewidth ``f0 / Q_m``."""
    hw = 0.5 * f0_GHz / Q_m
    d = np.asarray(f_GHz, float) - f0_GHz
    return hw * hw / (hw * hw + d * d)


def gain_spectrum(f_GHz, couplings: list[dict[str, Any]], Q_m: float | dict | None = None) -> np.ndarray:
    """Total gain ``G(f)`` (1/(W m)): sum over acoustic modes of ``G_m L_m(f)``.  ``Q_m`` overrides
    each record's ``mechanical_q``."""
    f = np.asarray(f_GHz, float)
    G = np.zeros_like(f)
    for c in couplings:
        q = c["mechanical_q"] if Q_m is None else float(Q_m)
        G += c["gain_over_Qm_per_W_per_m"] * q * lorentzian(f, c["frequency_GHz"], q)
    return G


@dataclass
class _Mats:
    eps: fem.Function     # DG0 (3,3) relative permittivity (lab frame)
    p: fem.Function       # DG0 (9,9) photoelastic tensor, rows ij, columns kl
    solid: fem.Function   # DG0 indicator of the elastic (solid) cells
    regions_without_p: list[str] = field(default_factory=list)


class BrillouinCoupling:
    """Overlap integrals and gain between optical modes of ``optical`` and elastic modes of
    ``elastic`` (both built on the same :class:`capivarax.geometry.MeshBundle`)."""

    def __init__(self, optical: OpticalModeSolver, elastic: ElasticModeSolver, quadrature_degree: int | None = None):
        if elastic.full_mesh is not optical.mesh:
            raise ValueError("Brillouin coupling: the optical and elastic solvers must share one mesh "
                             "(build the ElasticModeSolver from the optical solver's bundle)")
        if not optical.transform.is_identity() or optical.cyl is not None:
            raise ValueError("Brillouin coupling supports straight Cartesian waveguides without PML, twist or "
                             "coordinate transform for now")
        if elastic.pml is not None or elastic.cyl is not None:
            raise ValueError("Brillouin coupling: the acoustic problem must have no PML and Cartesian coordinates")
        self.opt, self.ela = optical, elastic
        msh = optical.mesh
        self.mesh = msh
        tdim = msh.topology.dim
        ka = elastic.settings.degree
        ko = optical.settings.degree
        gdeg = msh.geometry.cmap.degree
        self.qdeg = int(quadrature_degree or (2 * ko + ka + 2 * (gdeg - 1) + 1))
        # displacement carried onto the optical mesh (DG of the elastic degree: exact copy, zero in voids)
        self.U = fem.functionspace(msh, ("DG", ka, (3,)))
        self.u = fem.Function(self.U, name="u_on_optical_mesh")
        n_sub = elastic.mesh.topology.index_map(tdim).size_local
        self._sub_cells = np.arange(n_sub, dtype=np.int32)
        self._par_cells = elastic.parent_cells[:n_sub]
        # pump / Stokes fields (copies, so that the compiled forms are reused for every mode)
        self.up = fem.Function(optical.V, name="pump")
        self.us = fem.Function(optical.V, name="stokes")
        self.q = fem.Constant(msh, np.complex128(0.0))
        self._wl = None
        self._mats: _Mats | None = None
        self._forms = None

    # ------------------------------------------------------------------ materials
    def _fill(self, wl: float) -> _Mats:
        o, msh = self.opt, self.mesh
        T = fem.functionspace(msh, ("DG", 0, (3, 3)))
        P = fem.functionspace(msh, ("DG", 0, (9, 9)))
        S = fem.functionspace(msh, ("DG", 0))
        eps, p, solid = fem.Function(T, name="eps_r"), fem.Function(P, name="p"), fem.Function(S, name="solid")
        ct = o.bundle.cell_tags
        solid_tags = {r.tag for r in self.ela.solid_regions}
        missing = []
        for r in o.regions:
            cells = ct.find(r.tag)
            if cells.size == 0:
                continue
            e = np.asarray(o.region_eps(r, wl), complex)
            eps.x.array.reshape(-1, 9)[T.dofmap.list[cells, 0]] = e.reshape(9)
            if r.tag in solid_tags:
                solid.x.array[S.dofmap.list[cells, 0]] = 1.0
                m = o.lib[r.material]
                if m.photoelastic is None:
                    missing.append(r.name)
                    continue
                pl = photoelastic_lab(m.photoelastic, self.ela.region_rotation(r))
                p.x.array.reshape(-1, 81)[P.dofmap.list[cells, 0]] = pl.reshape(9, 9).reshape(81)
        for f in (eps, p, solid):
            f.x.scatter_forward()
        return _Mats(eps, p, solid, missing)

    def _interface_tags(self, mats: _Mats):
        """Interior facets between cells of different permittivity with a solid on at least one side."""
        msh = self.mesh
        tdim = msh.topology.dim
        fdim = tdim - 1
        msh.topology.create_connectivity(fdim, tdim)
        f2c = msh.topology.connectivity(fdim, tdim)
        nf = msh.topology.index_map(fdim).size_local
        E = mats.eps.x.array.reshape(-1, 9)
        Td = mats.eps.function_space.dofmap.list[:, 0]
        Sd = mats.solid.function_space.dofmap.list[:, 0]
        sol = mats.solid.x.array.real
        off = np.asarray(f2c.offsets)
        arr = np.asarray(f2c.array)
        two = np.flatnonzero(np.diff(off)[:nf] == 2)
        c0, c1 = arr[off[two]], arr[off[two] + 1]
        diff = np.abs(E[Td[c0]] - E[Td[c1]]).max(axis=1) > 1e-12 * np.abs(E).max()
        anysolid = (sol[Sd[c0]] > 0.5) | (sol[Sd[c1]] > 0.5)
        facets = two[diff & anysolid].astype(np.int32)
        return meshtags(msh, fdim, facets, np.ones(len(facets), np.int32)), len(facets)

    # ------------------------------------------------------------------ forms
    def _build_forms(self, wl: float):
        mats = self._mats = self._fill(wl)
        self._wl = wl
        ftags, self.num_interface_facets = self._interface_tags(mats)
        msh = self.mesh
        md = {"quadrature_degree": self.qdeg}
        dx = ufl.Measure("dx", domain=msh, metadata=md)
        dS = ufl.Measure("dS", domain=msh, subdomain_data=ftags, metadata=md)
        eps, P, sol = mats.eps, mats.p, mats.solid
        etp, ezp = ufl.split(self.up)
        ets, ezs = ufl.split(self.us)
        Ep = ufl.as_vector((etp[0], etp[1], ezp))
        Es = ufl.as_vector((ets[0], ets[1], ezs))
        w = ufl.conj(self.u)  # u^*, with d/dz -> -i q
        q = self.q
        G = ufl.as_matrix([[w[i].dx(0), w[i].dx(1), -1j * q * w[i]] for i in range(3)])  # G_ij = d_j w_i
        Sm = 0.5 * (G + G.T)
        Wm = 0.5 * (G - G.T)
        Svec = ufl.as_vector([Sm[k, l] for k in range(3) for l in range(3)])
        deta = P * Svec
        Deta = ufl.as_matrix([[deta[3 * i + j] for j in range(3)] for i in range(3)])
        d_pe = -eps * Deta * eps
        d_ro = Wm * eps - eps * Wm
        f = {}
        for i in range(3):
            for j in range(3):
                f[f"pe_{AXES[i]}{AXES[j]}"] = ufl.conj(Es[i]) * d_pe[i, j] * Ep[j] * dx
                f[f"ro_{AXES[i]}{AXES[j]}"] = ufl.conj(Es[i]) * d_ro[i, j] * Ep[j] * dx
        # moving boundary on interior interface facets
        nn = ufl.FacetNormal(msh)("+")
        n3 = ufl.as_vector((nn[0], nn[1], 0))
        t3 = ufl.as_vector((-nn[1], nn[0], 0))
        z3 = ufl.as_vector((0, 0, 1))
        B = ufl.as_matrix([[n3[k] for k in range(3)], [t3[k] for k in range(3)], [z3[k] for k in range(3)]])

        def tau(e):
            el = B * e * B.T
            enn = el[0, 0]
            rows = []
            for a in range(3):
                row = []
                for b in range(3):
                    if a == 0 and b == 0:
                        row.append(-1 / enn)
                    elif a == 0:
                        row.append(el[0, b] / enn)
                    elif b == 0:
                        row.append(el[a, 0] / enn)
                    else:
                        row.append(el[a, b] - el[a, 0] * el[0, b] / enn)
                rows.append(row)
            return ufl.as_matrix(rows)

        dtau = tau(eps("+")) - tau(eps("-"))

        def cont(E):
            """Continuous components (d_n, E_t, E_z) averaged over the two sides."""
            dn = 0.5 * (ufl.dot(n3, eps("+") * E("+")) + ufl.dot(n3, eps("-") * E("-")))
            Ea = 0.5 * (E("+") + E("-"))
            return ufl.as_vector((dn, ufl.dot(t3, Ea), Ea[2]))

        Fp, Fs = cont(Ep), cont(Es)
        # displacement on the interface from the solid side(s) (zero in a void cell)
        s_p, s_m = sol("+"), sol("-")
        uf = (s_p * w("+") + s_m * w("-")) / (s_p + s_m)
        un = ufl.dot(uf, n3)
        self._mb_integrands = {}
        for a in range(3):
            for b in range(3):
                key = f"mb_{MB_AXES[a]}{MB_AXES[b]}"
                self._mb_integrands[key] = un * ufl.conj(Fs[a]) * dtau[a, b] * Fp[b]
                f[key] = self._mb_integrands[key] * dS(1)
        self._forms = {k: fem.form(v) for k, v in f.items()}
        self._dS = dS
        self._mb_cell_forms = None
        return self._forms

    # ------------------------------------------------------------------ helpers
    def _scalar(self, form) -> complex:
        return complex(self.mesh.comm.allreduce(fem.assemble_scalar(form)))

    def set_displacement(self, md: ElasticMode) -> None:
        self.u.x.array[:] = 0.0
        self.u.interpolate(md.u, cells0=self._sub_cells, cells1=self._par_cells)
        self.u.x.scatter_forward()

    def _power_wolff(self, md: Mode) -> float:
        """``2 Re int E x H^* . z dA`` in W for the solver's field units (E in V/m, lengths in um)."""
        E, H = self.opt.fields(md.u, md.beta, md.k0)
        Sz = E[0] * ufl.conj(H[1]) - E[1] * ufl.conj(H[0])
        p_raw = self._scalar(fem.form(Sz * self.opt.dx)).real  # int E x (Z0 H)^* dA_um
        return 2 * p_raw * 1e-12 / Z0

    def _max_u(self, md: ElasticMode) -> float:
        a = md.u.x.array.reshape(-1, 3)
        loc = float(np.sqrt((np.abs(a) ** 2).sum(axis=1)).max()) if a.size else 0.0
        from mpi4py import MPI

        return float(self.mesh.comm.allreduce(loc, op=MPI.MAX))

    def _rho_u2(self, md: ElasticMode) -> float:
        """``int rho |u|^2 dA`` in kg/m * (u units)^2 (u numbers in m, lengths um)."""
        e = self.ela
        v = e._scalar(e.rho_fn * ufl.inner(md.u, md.u) * e.dx).real
        return v * e.rho_ref * 1e-12

    # ------------------------------------------------------------------ main entry
    def coupling(self, pump: Mode, stokes: Mode, md: ElasticMode, mechanical_q: float = 1000.0,
                 fix_phase: bool = True) -> dict[str, Any]:
        """Overlap integrals, their components and the gain for one triplet (pump, Stokes, acoustic).

        ``stokes`` must already be the field travelling in the Stokes direction (for backward SBS,
        a backward mode: ``Re beta_s < 0``)."""
        wl = pump.wavelength
        if self._forms is None or self._wl != wl:
            self._build_forms(wl)
        q = float(md.q)
        q_pm = float(np.real(pump.beta) - np.real(stokes.beta))
        if abs(q - q_pm) > 1e-6 * max(abs(q_pm), 1.0):
            raise ValueError(f"acoustic wavenumber {q} 1/um does not phase-match beta_p - beta_s = {q_pm} 1/um")
        self.up.x.array[:] = pump.u.x.array
        self.us.x.array[:] = stokes.u.x.array
        self.up.x.scatter_forward()
        self.us.x.scatter_forward()
        self.q.value = np.complex128(q)
        self.set_displacement(md)
        I = {k: self._scalar(f) for k, f in self._forms.items()}  # um^2 * (V/m)^2 (field units)
        self.last_integrals = I
        # SI: Q = eps0 * 1e-12 * I  (u numbers read as um -> m; dA, dl in um)
        Pp = abs(self._power_wolff(pump))
        Ps = abs(self._power_wolff(stokes))
        umax = self._max_u(md) * UM  # m
        rho_u2 = self._rho_u2(md) * UM**2  # kg/m * m^2
        Om = md.omega
        omega = 2 * np.pi * C0 / (wl * UM)
        m_eff = rho_u2 / umax**2 if umax > 0 else float("nan")
        norm = EPS0 * 1e-12 / (umax * np.sqrt(Pp * Ps))  # I -> int f dA in N/(W m)
        Q_si = {k: EPS0 * 1e-12 * v for k, v in I.items()}
        F = {k: norm * v for k, v in I.items()}
        pe = sum(F[f"pe_{c}"] for c in COMPONENTS)
        ro = sum(F[f"ro_{c}"] for c in COMPONENTS)
        mb = sum(F[f"mb_{c}"] for c in MB_COMPONENTS)
        tot = pe + ro + mb
        # phase convention: the acoustic mode's phase is free; make the moving-boundary integral real
        # positive (or the volume one when there is no significant boundary term)
        ph = 1.0 + 0j
        if fix_phase:
            ref = mb if abs(mb) > 1e-3 * abs(pe + ro) else pe + ro
            if abs(ref) > 0:
                ph = np.conj(ref) / abs(ref)
        Fr = {k: v * ph for k, v in F.items()}
        Qtot = sum(Q_si.values())
        G_over_Q = 2 * omega / (m_eff * Om**2) * abs(tot) ** 2 if Om > 0 else float("nan")
        G_wolff = 4 * omega * abs(Qtot) ** 2 / (Pp * Ps * 2 * Om**2 * rho_u2) if Om > 0 else float("nan")

        def c2(z):
            return [float(np.real(z)), float(np.imag(z))]

        out = {
            "acoustic_mode": md.index,
            "frequency_GHz": md.frequency_GHz,
            "wavenumber_per_um": q,
            "family": md.data.get("family"),
            "effective_mass_kg_per_m": m_eff,
            "max_displacement_note": "max |u| over the displacement nodes (Lagrange dofs)",
            "mechanical_q": float(mechanical_q),
            "linewidth_MHz": md.frequency_GHz * 1e3 / float(mechanical_q),
            "overlap_N_per_W_per_m": {
                "photoelastic": c2(pe * ph), "roto_optic": c2(ro * ph), "moving_boundary": c2(mb * ph),
                "total": c2(tot * ph),
            },
            "photoelastic_components_N_per_W_per_m": {c: c2(Fr[f"pe_{c}"]) for c in COMPONENTS},
            "roto_optic_components_N_per_W_per_m": {c: c2(Fr[f"ro_{c}"]) for c in COMPONENTS},
            "moving_boundary_components_N_per_W_per_m": {c: c2(Fr[f"mb_{c}"]) for c in MB_COMPONENTS},
            "Q_SBS_J_per_m": c2(Qtot * ph),
            "gain_over_Qm_per_W_per_m": float(G_over_Q),
            "gain_peak_per_W_per_m": float(G_over_Q * mechanical_q),
            "gain_check_wolff_over_Qm": float(G_wolff),
            "phase": c2(ph),
            "power_pump_W": Pp, "power_stokes_W": Ps,
        }
        if self._mats.regions_without_p:
            out["regions_without_photoelastic_data"] = list(self._mats.regions_without_p)
        self._last = {"norm": norm * ph, "phase": ph, "umax_um": umax / UM}
        return out

    # ------------------------------------------------------------------ integrand maps
    def integrand_expressions(self) -> dict[str, Any]:
        """UFL expressions (3-vectors, rows of the 3x3 tensors) of the last :meth:`coupling` call,
        normalised as the reported components: ``dEps_pe``/``dEps_ro`` (relative permittivity change
        per um of peak displacement, 1/um) and ``f_pe``/``f_ro`` (``E_s,i^* dEps_ij E_p,j`` in
        N/(W m um^2): integrating over the cross-section in um^2 gives N/(W m))."""
        if self._forms is None:
            raise RuntimeError("call coupling() first")
        eps, P = self._mats.eps, self._mats.p
        etp, ezp = ufl.split(self.up)
        ets, ezs = ufl.split(self.us)
        Ep = ufl.as_vector((etp[0], etp[1], ezp))
        Es = ufl.as_vector((ets[0], ets[1], ezs))
        w = ufl.conj(self.u)
        q = self.q
        G = ufl.as_matrix([[w[i].dx(0), w[i].dx(1), -1j * q * w[i]] for i in range(3)])
        Sm, Wm = 0.5 * (G + G.T), 0.5 * (G - G.T)
        deta = P * ufl.as_vector([Sm[k, l] for k in range(3) for l in range(3)])
        Deta = ufl.as_matrix([[deta[3 * i + j] for j in range(3)] for i in range(3)])
        d_pe, d_ro = -eps * Deta * eps, Wm * eps - eps * Wm
        nrm = self._last["norm"]  # I is integrated over um^2, so this is per um^2
        inv_umax = 1.0 / self._last["umax_um"] if self._last["umax_um"] > 0 else 0.0
        out = {}
        for name, d in (("deps_pe_", d_pe), ("deps_ro_", d_ro)):
            for i in range(3):
                out[f"{name}{AXES[i]}"] = ufl.as_vector([d[i, j] * inv_umax * self._last["phase"] for j in range(3)])
        for name, d in (("f_pe_", d_pe), ("f_ro_", d_ro)):
            for i in range(3):
                out[f"{name}{AXES[i]}"] = ufl.as_vector([nrm * ufl.conj(Es[i]) * d[i, j] * Ep[j] for j in range(3)])
        return out

    def boundary_cell_contributions(self) -> dict[str, np.ndarray]:
        """Moving-boundary integral of every interface facet of the last :meth:`coupling` call,
        booked to the cell on the facet's '+' side: ``mb_cell`` (cell indices), ``mb_cell_xy``
        (cell midpoints, um) and ``mb_<ab>`` (complex, N/(W m), normalised and phased as the
        reported components, so they add up to them)."""
        from dolfinx.fem.petsc import assemble_vector
        from dolfinx.mesh import compute_midpoints

        D0 = fem.functionspace(self.mesh, ("DG", 0))
        if self._mb_cell_forms is None:
            v = ufl.TestFunction(D0)
            self._mb_cell_forms = {k: fem.form(e * ufl.conj(v("+")) * self._dS(1))
                                   for k, e in self._mb_integrands.items()}
        vals = {}
        for k, f in self._mb_cell_forms.items():
            b = assemble_vector(f)
            b.ghostUpdate(addv=__import__("petsc4py").PETSc.InsertMode.ADD, mode=__import__("petsc4py").PETSc.ScatterMode.REVERSE)
            vals[k] = b.array.copy() * self._last["norm"]
            b.destroy()
        n = self.mesh.topology.index_map(self.mesh.topology.dim).size_local
        dofs = D0.dofmap.list[:n, 0]
        mag = sum(np.abs(v[dofs]) for v in vals.values())
        cells = np.flatnonzero(mag > 0).astype(np.int32)
        out = {"mb_cell": cells,
               "mb_cell_xy": compute_midpoints(self.mesh, self.mesh.topology.dim, cells)[:, :2]}
        for k, v in vals.items():
            out[k] = v[dofs[cells]]
        return out
