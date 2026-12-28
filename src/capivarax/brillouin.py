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

Acoustic loss (:meth:`BrillouinCoupling.set_loss`): a uniform loss tangent ``1/Q_m``, the materials'
viscosity tensors (``C - i Omega eta``) and, with ``geometry.pml``, radiation (the PML acts on the
acoustic problem only).  With viscosity or a PML the elastic operator is not Hermitian and the
energy-normalised formula above is only an estimate.  Two exact routes are provided (``docs/brillouin.md``):

* :meth:`BrillouinCoupling.modal_analysis`: left/right (bi-orthogonal) expansion, ``G(Omega) = (2 omega /
  (P_p P_s)) Im sum_m R_m / (Omega_m^2 - Omega^2)`` with the complex residue ``R_m = conj(a_m) a~_m / (y_m^T
  M u_m)``, ``y_m`` the left eigenvector (the mode at ``-q``; Treyssede and Laguerre, J. Acoust. Soc.
  Am. 133, 3827 (2013), Eqs. 26-29 at fixed wavenumber) and no conjugate in the norm;
* :meth:`BrillouinCoupling.driven_spectrum`: the driven problem ``[K(q) - Omega^2 M] u = f_opt`` solved at
  every frequency, ``G = 2 omega Im<f_opt, u> / (P_p P_s)`` (no modes at all: the reference).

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

__all__ = ["BrillouinCoupling", "phase_matching_wavenumber", "lorentzian", "gain_spectrum", "modal_gain_spectrum",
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
    """Total gain ``G(f)`` (1/(W m)): sum over acoustic modes of ``G_m L_m(f)`` (energy-normalised
    overlaps and Lorentzian lines; :func:`modal_gain_spectrum` is the left/right form for lossy and
    leaky modes).  ``Q_m`` overrides each record's ``mechanical_q``."""
    f = np.asarray(f_GHz, float)
    G = np.zeros_like(f)
    for c in couplings:
        q = c["mechanical_q"] if Q_m is None else float(Q_m)
        if q is None or not np.isfinite(q):
            continue  # lossless mode: no line
        G += c["gain_over_Qm_per_W_per_m"] * q * lorentzian(f, c["frequency_GHz"], q)
    return G


def modal_gain_spectrum(f_GHz, analysis: dict[str, Any], modes=None) -> np.ndarray:
    """Gain ``G(f)`` (1/(W m)) from a left/right modal analysis
    (:meth:`BrillouinCoupling.modal_analysis`): ``prefactor * Im sum_m R_m / (lambda_m(nu) - nu^2)``
    with complex residues, so overlapping and leaky lines interfere as in the driven problem.
    ``modes``: positions (in the analysis arrays) of the modes to keep (default all)."""
    f = np.atleast_1d(np.asarray(f_GHz, float))
    nu = 2 * np.pi * f * 1e9 / analysis["omega_scale"]
    lam, g, R = (np.asarray(analysis[k]) for k in ("lambda", "g", "residue"))
    if modes is not None:
        lam, g, R = lam[list(modes)], g[list(modes)], R[list(modes)]
    den = lam[None, :] - 1j * (nu[:, None] - analysis["nu_v"]) * g[None, :] - (nu * nu)[:, None]
    return analysis["prefactor"] * np.imag((R[None, :] / den).sum(axis=1))


#: gain methods of ``brillouin.method`` (``auto`` picks one of the other three, :func:`choose_method`)
GAIN_METHODS = ("auto", "energy", "modal", "driven")
#: labels used in results, plots and the UI
GAIN_METHOD_LABELS = {"energy": "energy-normalised Lorentzians", "modal": "left/right modal sum",
                      "driven": "driven problem"}


def gain_lines(analysis: dict[str, Any], couplings: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One record per resonance of a left/right analysis (:meth:`BrillouinCoupling.modal_analysis`):
    ``acoustic_mode``, ``frequency_GHz`` (real part of the complex resonance), ``frequency_imag_GHz``,
    ``linewidth_MHz`` (FWHM ``gamma/2 pi``), ``quality_factor`` (``Re Omega / gamma``), ``gain_peak_per_W_per_m``
    (``Re G^``), ``gain_dispersive_per_W_per_m`` (``Im G^``: the residue in gain units is ``G^``, so that
    ``G_m(Omega) = Im[G^ (gamma/2) / (Omega_m - Omega - i gamma/2)]``), ``fano_asymmetry`` and, from the
    matching ``couplings`` record, ``gain_peak_energy_per_W_per_m`` (energy-normalised peak),
    ``residue_ratio`` (complex, 1 for a Hermitian problem) and ``family``."""
    by_mode = {c["acoustic_mode"]: c for c in (couplings or [])}
    out = []
    for k, idx in enumerate(analysis["index"]):
        gh = complex(analysis["gain_complex_per_W_per_m"][k])
        ok = np.isfinite(gh.real)
        c = by_mode.get(idx, {})
        rr = c.get("residue_ratio")
        qf = float(analysis["quality_factor"][k])
        out.append({
            "acoustic_mode": int(idx), "family": c.get("family"),
            "frequency_GHz": float(analysis["frequency_GHz"][k]),
            "frequency_imag_GHz": float(analysis["frequency_imag_GHz"][k]),
            "linewidth_MHz": float(analysis["linewidth_MHz"][k]),
            "quality_factor": qf if np.isfinite(qf) else None,
            "gain_peak_per_W_per_m": gh.real if ok else None,
            "gain_dispersive_per_W_per_m": gh.imag if ok else None,
            "fano_asymmetry": gh.imag / gh.real if ok and gh.real != 0 else None,
            "gain_peak_energy_per_W_per_m": c.get("gain_peak_per_W_per_m"),
            "residue_ratio": complex(*rr) if rr else None,
        })
    return out


def gain_diagnostics(analysis: dict[str, Any], hermitian: bool, *, range_GHz: tuple[float, float] | None = None,
                     significant: float = 1e-2, low_q: float = 50.0, pml_force: float = 1e-4,
                     gram: float = 0.1) -> dict[str, Any]:
    """What decides the gain method, from a left/right analysis.  ``range_GHz``: only lines whose
    resonance (within one linewidth) falls in the spectrum range count as significant.

    * ``significant``: positions of the lines with ``|G^| >= significant`` x the strongest;
    * ``overlapping``: pairs of significant lines closer than their mean linewidth
      (``|f_1 - f_2| < (FWHM_1 + FWHM_2)/2``): ``(k1, k2, separation / mean linewidth)``; only for a
      non-Hermitian problem (with one loss tangent the Lorentzians add exactly) and not for degenerate
      pairs (separation below 10% of the linewidth: numerically split degenerate modes);
    * ``low_q``: significant lines with a quality factor below ``low_q`` (strongly leaky or lossy);
    * ``unpaired_significant``: modes without a left vector, missing from the modal sum;
    * ``force_fraction_in_pml``: share of ``|b|^2`` inside the acoustic PML;
    * ``gram_offdiagonal_max``: largest normalised off-diagonal ``y_n^T M u_m`` (near-degenerate modes).
    """
    gh = np.abs(np.nan_to_num(np.asarray(analysis["gain_complex_per_W_per_m"], complex)))
    f = np.asarray(analysis["frequency_GHz"], float)
    lw = np.asarray(analysis["linewidth_MHz"], float) * 1e-3
    if range_GHz is not None:
        gh = np.where((f + lw >= range_GHz[0]) & (f - lw <= range_GHz[1]), gh, 0.0)
    sig = [int(k) for k in np.flatnonzero(gh >= significant * gh.max())] if gh.size and gh.max() > 0 else []
    qf = np.asarray(analysis["quality_factor"], float)
    over = []
    srt = sorted(sig, key=lambda k: f[k])
    for a, b in zip(srt, srt[1:]):
        mean = 0.5 * (lw[a] + lw[b])
        r = abs(f[b] - f[a]) / mean if mean > 0 else np.inf
        # a Hermitian problem (one loss tangent) adds Lorentzians exactly; degenerate pairs (r ~ 0, e.g.
        # the two flexural modes of a rod) are one line handled by the Gram inverse
        if not hermitian and 0.1 < r < 1.0:
            over.append((a, b, float(r)))
    return {
        "hermitian": bool(hermitian), "significant": sig, "overlapping": over,
        "low_q": [k for k in sig if np.isfinite(qf[k]) and qf[k] < low_q], "low_q_threshold": float(low_q),
        "unpaired_significant": list(analysis.get("unpaired") or []),
        "force_fraction_in_pml": float(analysis.get("force_fraction_in_pml") or 0.0),
        "pml_force_threshold": float(pml_force),
        "gram_offdiagonal_max": float(analysis.get("gram_offdiagonal_max") or 0.0), "gram_threshold": float(gram),
    }


def choose_method(requested: str, diagnostics: dict[str, Any]) -> tuple[str, str]:
    """The gain method to use and why. ``auto``: ``energy`` for a Hermitian elastic problem (uniform
    loss tangent, no viscosity, no PML: the Lorentzians are exact and equal the left/right sum),
    ``driven`` when a significant line has ``Q`` below the threshold or modes have no left vector
    (strongly leaky bands, where the modal sum converges slowly), ``modal`` otherwise (lossy or leaky
    lines, PML present)."""
    req = str(requested or "auto").lower()
    if req not in GAIN_METHODS:
        raise ValueError(f"brillouin.method must be one of {', '.join(GAIN_METHODS)}, not {requested!r}")
    if req != "auto":
        return req, "requested"
    d = diagnostics
    if d["hermitian"]:
        return "energy", ("Hermitian elastic problem (uniform loss tangent, no viscosity, no PML): the "
                          "energy-normalised Lorentzians are exact")
    if d["low_q"]:
        return "driven", (f"{len(d['low_q'])} significant line(s) with Q < {d['low_q_threshold']:g} (strongly "
                          "leaky or lossy band): the modal sum converges slowly there")
    if d["unpaired_significant"]:
        return "driven", "modes without a left eigenvector are missing from the modal sum"
    return "modal", "lossy or leaky modes (viscosity or PML): left/right modal sum with complex residues"


def gain_warnings(method: str, diagnostics: dict[str, Any], analysis: dict[str, Any],
                  range_GHz: tuple[float, float] | None = None, check_top: bool = True) -> list[str]:
    """Plain-text warnings about the gain spectrum computed with ``method`` (empty when nothing is off).
    ``range_GHz`` with ``check_top`` (a range the user asked for) is checked against the modes solved
    (warning when it goes beyond the highest mode by more than the mean spacing of the modes)."""
    d = diagnostics
    f = np.asarray(analysis["frequency_GHz"], float)
    qf = np.asarray(analysis["quality_factor"], float)
    idx = analysis["index"]
    out = []
    spacing = (f.max() - f.min()) / (f.size - 1) if f.size > 1 else 0.05 * (f.max() if f.size else 0.0)
    if check_top and range_GHz is not None and f.size and range_GHz[1] > f.max() + spacing:
        out.append(f"The spectrum goes up to {range_GHz[1]:.4g} GHz but the highest acoustic mode solved is at "
                   f"{f.max():.4g} GHz: lines above it are missing from the energy-normalised and modal spectra "
                   "(the driven problem has them). Solve more acoustic modes (acoustic_solver.num_modes) or "
                   "narrow the range.")
    if d["force_fraction_in_pml"] > d["pml_force_threshold"]:
        out.append(f"{100 * d['force_fraction_in_pml']:.2g}% of the optical force lies inside the acoustic PML: the "
                   "optical modes have not decayed before the layer (the optical problem has no PML). Enlarge the "
                   "domain or move the PML away from the core.")
    if d["overlapping"]:
        pairs = ", ".join(f"modes {idx[a]}/{idx[b]} at {f[a]:.4f}/{f[b]:.4f} GHz (separation "
                          f"{r:.2f} x mean linewidth)" for a, b, r in d["overlapping"][:4])
        more = f" and {len(d['overlapping']) - 4} more" if len(d["overlapping"]) > 4 else ""
        tail = (" Energy-normalised Lorentzians add intensities and miss their interference: use modal or driven."
                if method == "energy" else " Lines interfere: the left/right sum and the driven problem include it.")
        out.append(f"Overlapping lines: {pairs}{more}.{tail}")
    if method == "energy" and not d["hermitian"]:
        out.append("Energy-normalised gain of a non-Hermitian problem (viscosity or PML): int rho |u|^2 of a leaky "
                   "mode grows with the domain, so the peak depends on where the PML starts. Use modal or driven.")
    if method in ("energy", "modal") and d["low_q"]:
        lst = ", ".join(f"mode {idx[k]} ({f[k]:.3f} GHz, Q {qf[k]:.3g})" for k in d["low_q"][:4])
        out.append(f"Strongly leaky or lossy lines (Q < {d['low_q_threshold']:g}): {lst}. A modal sum converges "
                   "slowly there (PML continuum); check with the driven problem.")
    if method in ("energy", "modal") and d["unpaired_significant"]:
        out.append(f"Modes {d['unpaired_significant']} have no left eigenvector and are left out of the modal sum.")
    if d["gram_offdiagonal_max"] > d["gram_threshold"]:
        out.append(f"Near-degenerate modes (largest normalised y_n^T M u_m off the diagonal "
                   f"{d['gram_offdiagonal_max']:.2g}): handled with the Gram inverse, but individual residues are "
                   "ill-conditioned; only their sum is meaningful.")
    return out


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
        if elastic.cyl is not None:
            raise ValueError("Brillouin coupling: the acoustic problem must be in Cartesian coordinates")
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
        self._force_form = None
        self._dg2cg = None
        self.force_fraction_in_pml = 0.0
        #: uniform loss tangent 1/Q_m (``C -> (1 - i/Q_m) C``) and material viscosity (see set_loss)
        self.loss_tangent = 0.0
        self.viscosity = False
        self.viscosity_frequency_GHz: float | None = None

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
        self._dx, self._dS = dx, dS
        vol, mb = self._integrands(ufl.conj(self.u))  # u^*, with d/dz -> -i q
        f = {k: e * dx for k, e in vol.items()}
        self._mb_integrands = mb
        for k, e in mb.items():
            f[k] = e * dS(1)
        self._forms = {k: fem.form(v) for k, v in f.items()}
        self._mb_cell_forms = None
        self._force_form = None
        return self._forms

    def _integrands(self, w):
        """Integrands of the coupling ``Q[w]`` (linear in ``w``, the conjugate displacement, with
        ``d/dz -> -i q``): volume terms ``pe_<ij>``, ``ro_<ij>`` and interface terms ``mb_<ab>``."""
        mats = self._mats
        msh = self.mesh
        eps, P, sol = mats.eps, mats.p, mats.solid
        etp, ezp = ufl.split(self.up)
        ets, ezs = ufl.split(self.us)
        Ep = ufl.as_vector((etp[0], etp[1], ezp))
        Es = ufl.as_vector((ets[0], ets[1], ezs))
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
                f[f"pe_{AXES[i]}{AXES[j]}"] = ufl.conj(Es[i]) * d_pe[i, j] * Ep[j]
                f[f"ro_{AXES[i]}{AXES[j]}"] = ufl.conj(Es[i]) * d_ro[i, j] * Ep[j]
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
        mb = {}
        for a in range(3):
            for b in range(3):
                mb[f"mb_{MB_AXES[a]}{MB_AXES[b]}"] = un * ufl.conj(Fs[a]) * dtau[a, b] * Fp[b]
        return f, mb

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
        v = e._scalar(e.w_phys * e.rho_fn * ufl.inner(md.u, md.u) * e.dx).real  # physical region (PML excluded)
        return v * e.rho_ref * 1e-12

    # ------------------------------------------------------------------ main entry
    def coupling(self, pump: Mode, stokes: Mode, md: ElasticMode, mechanical_q: float = 1000.0,
                 fix_phase: bool = True) -> dict[str, Any]:
        """Overlap integrals, their components and the gain for one triplet (pump, Stokes, acoustic).

        ``stokes`` must already be the field travelling in the Stokes direction (for backward SBS,
        a backward mode: ``Re beta_s < 0``)."""
        wl = pump.wavelength
        q = float(md.q)
        self._set_optical(pump, stokes, q)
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
            "mechanical_q": float(mechanical_q) if np.isfinite(mechanical_q) else None,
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
            "gain_peak_per_W_per_m": float(G_over_Q * mechanical_q) if np.isfinite(mechanical_q) else None,
            "gain_check_wolff_over_Qm": float(G_wolff),
            "phase": c2(ph),
            "power_pump_W": Pp, "power_stokes_W": Ps,
        }
        if self._mats.regions_without_p:
            out["regions_without_photoelastic_data"] = list(self._mats.regions_without_p)
        self._last = {"norm": norm * ph, "phase": ph, "umax_um": umax / UM}
        return out


    # ------------------------------------------------------------------ loss, force, driven response
    def _set_optical(self, pump: Mode, stokes: Mode, q: float) -> None:
        wl = pump.wavelength
        if self._forms is None or self._wl != wl:
            self._build_forms(wl)
        q_pm = float(np.real(pump.beta) - np.real(stokes.beta))
        if abs(q - q_pm) > 1e-6 * max(abs(q_pm), 1.0):
            raise ValueError(f"acoustic wavenumber {q} 1/um does not phase-match beta_p - beta_s = {q_pm} 1/um")
        self.up.x.array[:] = pump.u.x.array
        self.us.x.array[:] = stokes.u.x.array
        self.up.x.scatter_forward()
        self.us.x.scatter_forward()
        self.q.value = np.complex128(q)

    def set_loss(self, mechanical_q: float | None = None, viscosity: bool = False,
                 viscosity_frequency_GHz: float | None = None) -> None:
        """Material loss of the acoustic problem; call it **before** solving the acoustic modes.

        * ``mechanical_q``: uniform loss tangent, ``C -> (1 - i/Q_m) C`` in every solid.  The modes do
          not change and every eigenvalue becomes ``(1 - i/Q_m) Omega_m^2`` (linewidth ``Omega_m/Q_m``),
          so it is applied analytically.  ``None``: no uniform loss.
        * ``viscosity``: the materials' viscosity tensors, ``C -> C - i Omega eta`` (Kelvin-Voigt).  The
          driven problem uses the drive frequency; the modal eigenproblem uses the fixed
          ``viscosity_frequency_GHz`` (default ``acoustic_solver.frequency_target_GHz``) and the
          modal spectrum corrects each eigenvalue to first order in ``Omega - Omega_v``.

        A PML adds the radiation loss by itself."""
        self.loss_tangent = 0.0 if not mechanical_q or not np.isfinite(mechanical_q) else 1.0 / float(mechanical_q)
        self.viscosity = bool(viscosity)
        fv = None
        if self.viscosity:
            if not self.ela.viscous_regions:
                raise ValueError("brillouin.viscosity: no solid material has a viscosity tensor "
                                 "(materials.acoustic.viscosity_voigt)")
            fv = viscosity_frequency_GHz or self.ela.settings.frequency_target_GHz
            if not fv:
                raise ValueError("brillouin.viscosity needs brillouin.viscosity_frequency_GHz or "
                                 "acoustic_solver.frequency_target_GHz (where the modes evaluate Omega eta)")
        self.viscosity_frequency_GHz = None if fv is None else float(fv)
        self.ela.set_viscous_frequency(self.viscosity_frequency_GHz, self.loss_tangent)

    def _cell_dof_map(self):
        """Per shared triangle: nodes of the DG displacement space on the optical mesh and the matching
        nodes of the elastic (continuous) space, paired by position."""
        if self._dg2cg is None:
            e = self.ela
            dg = self.U.dofmap.list[self._par_cells]
            cg = e.V.dofmap.list[self._sub_cells]
            xu = self.U.tabulate_dof_coordinates()[:, :2]
            xv = e.V.tabulate_dof_coordinates()[:, :2]
            d = np.linalg.norm(xu[dg][:, :, None, :] - xv[cg][:, None, :, :], axis=3)  # (cells, dg node, cg node)
            perm = d.argmin(axis=2)
            h = float(np.ptp(xv[:, 0]) + np.ptp(xv[:, 1]))
            if dg.size and np.take_along_axis(d, perm[:, :, None], axis=2).max() > 1e-9 * max(h, 1.0):
                raise RuntimeError("Brillouin: optical and elastic nodes of a shared triangle do not coincide")
            self._dg2cg = (dg.ravel(), np.take_along_axis(cg, perm, axis=1).ravel())
        return self._dg2cg

    def _constrained(self) -> np.ndarray:
        one = np.ones(self.ela.V.dofmap.index_map.size_local * 3, dtype=np.complex128)
        for bc in self.ela.bcs:
            bc.set(one, None, 0.0)
        return one == 0

    def force_vector(self, pump: Mode, stokes: Mode, q: float) -> np.ndarray:
        """Optical force on the elastic degrees of freedom: ``b_i = Q[phi_i]``, the coupling integral
        (photoelastic + roto-optic + moving boundary) with the basis function ``phi_i`` in the place of
        ``u^*``, in the units of the raw overlap integrals (``Q = eps0 1e-12 conj(u) . b`` J/m for a
        displacement in um).  The coupling of a mode is ``conj(u_m) . b`` and the driven displacement
        solves ``[K(q) - Omega^2 M] u = (eps0 / c_ref) b`` in the solver's scaled units (serial)."""
        from dolfinx.fem.petsc import assemble_vector
        from petsc4py import PETSc

        self._set_optical(pump, stokes, float(q))
        if self._force_form is None:
            v = ufl.TestFunction(self.U)
            vol, mb = self._integrands(ufl.conj(v))
            L = sum(vol.values()) * self._dx + sum(mb.values()) * self._dS(1)
            self._force_form = fem.form(L)
        bv = assemble_vector(self._force_form)
        bv.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        bdg = bv.array.copy().reshape(-1, 3)
        bv.destroy()
        dg, cg = self._cell_dof_map()
        b = np.zeros((self.ela.V.dofmap.index_map.size_local, 3), dtype=np.complex128)
        np.add.at(b, cg, bdg[dg])
        b = b.ravel()
        b[self._constrained()] = 0.0
        self.force_fraction_in_pml = self._force_in_pml(b)
        return b

    def _force_in_pml(self, b: np.ndarray) -> float:
        """Share of ``|b|^2`` on nodes inside the acoustic PML (0 without one).  The optical force is
        not transformed in the layer, so the optical modes must have decayed before reaching it."""
        p = self.ela.pml
        tot = float(np.sum(np.abs(b) ** 2))
        if p is None or tot == 0:
            return 0.0
        x = self.ela.V.tabulate_dof_coordinates()[:, :2]
        if hasattr(p, "r0"):
            inside = np.hypot(x[:, 0] - p.center[0], x[:, 1] - p.center[1]) > p.r0
        else:
            x0, y0, x1, y1 = p.inner
            inside = (x[:, 0] < x0) | (x[:, 0] > x1) | (x[:, 1] < y0) | (x[:, 1] > y1)
        frac = float(np.sum(np.abs(b.reshape(-1, 3)[inside]) ** 2) / tot)
        if frac > 1e-4:
            import warnings

            warnings.warn(f"Brillouin: {100 * frac:.2g}% of the optical force (|b|^2) lies inside the acoustic PML; "
                          "enlarge the domain so that the optical modes decay before the layer", stacklevel=3)
        return frac

    def _operators(self, q: float):
        """scipy CSR ``K(q) = K0 + q K1 + q^2 K2``, ``M`` and the viscous ``V(q)`` (or ``None``) of the
        elastic problem in scaled units (constrained rows: 1 on the diagonal of K, 0 elsewhere)."""
        import scipy.sparse as sp

        def csr(A):
            ia, ja, a = A.getValuesCSR()
            return sp.csr_matrix((np.array(a, dtype=np.complex128), np.array(ja), np.array(ia)), shape=A.getSize())

        e = self.ela
        m = e.assemble()
        K = csr(m["K0"]) + q * csr(m["K1"]) + q * q * csr(m["K2"])
        M = csr(m["M"])
        V = None
        if self.viscosity:
            v = e.assemble_viscous()
            V = csr(v["V0"]) + q * csr(v["V1"]) + q * q * csr(v["V2"])
        return K, M, V

    def _prefactor(self, pump: Mode, stokes: Mode) -> float:
        """``G = prefactor * Im(conj(b) . d)`` with ``d`` the scaled driven displacement for the force
        ``b`` (``[K - nu^2 M] d = b``): ``2 omega eps0^2 1e-12 / (c_ref P_p P_s)``."""
        omega = 2 * np.pi * C0 / (pump.wavelength * UM)
        Pp = abs(self._power_wolff(pump))
        Ps = abs(self._power_wolff(stokes))
        return float(2 * omega * EPS0**2 * 1e-12 / (self.ela.c_ref * Pp * Ps))

    def modal_analysis(self, pump: Mode, stokes: Mode, modes: list[ElasticMode]) -> dict[str, Any]:
        """Left/right (bi-orthogonal) modal expansion of the driven acoustic response and of the gain.

        With loss (PML, viscosity) the fixed-q operator ``A(q) = K(q) + a V(q)`` is complex symmetric
        up to ``A(q)^T = A(-q)``: the left eigenvector ``y_m`` of a mode is the mode travelling the
        other way, not ``conj(u_m)`` (:meth:`capivarax.elastic.ElasticModeSolver.left_vectors`).  The
        displacement driven by the optical force ``b`` at frequency ``nu`` (scaled) is

            d = sum_m u_m (y_m^T b) / [N_m (lambda_m - nu^2)],     N_m = y_m^T M u_m   (no conjugate),

        and the gain ``G(Omega) = prefactor * Im sum_m R_m / (lambda_m(nu) - nu^2)`` with the complex
        residue ``R_m = conj(a_m) a~_m / N_m``, ``a_m = conj(u_m) . b`` (the usual overlap) and ``a~_m =
        y_m . b``.  Degenerate modes are handled with the inverse of the Gram matrix ``y_n^T M u_m``.
        For a Hermitian problem ``y = conj(u)``, ``R_m = |a_m|^2 / int rho |u|^2`` and the result is the
        usual energy-normalised gain.

        Loss: ``lambda_m = (1 - i/Q_m) mu_m`` (uniform loss tangent), and with viscosity ``lambda_m(nu) =
        lambda_m - i (nu - nu_v) g_m``, ``g_m = y_m^T V u_m / N_m`` (first order around the
        frequency ``nu_v`` of the eigenproblem).

        Returns arrays over the modes kept (positive frequency, with a left partner): ``index``,
        ``lambda`` (scaled, complex), ``g``, ``residue``, ``overlap`` (a), ``overlap_left`` (a~),
        ``frequency_GHz`` / ``frequency_imag_GHz`` (complex resonance), ``linewidth_MHz``,
        ``quality_factor``, ``gain_complex_per_W_per_m`` (``G^``: near resonance ``G_m(Omega) =
        Im[G^ (gamma/2) / (Omega_m - Omega - i gamma/2)]``, so ``Re G^`` is the peak gain of the mode
        and ``Im G^`` its dispersive (Fano) part), and scalars ``prefactor``, ``omega_scale``, ``nu_v``,
        ``left_vectors``, ``gram_offdiagonal_max``, ``unpaired`` (modes left out)."""
        e = self.ela
        modes = [md for md in modes if md.omega > 0 and np.isfinite(md.omega)]
        if not modes:
            raise ValueError("modal_analysis: no acoustic mode of positive frequency")
        q = float(modes[0].q)
        b = self.force_vector(pump, stokes, q)
        pref = self._prefactor(pump, stokes)
        ys, how = e.left_vectors(modes)
        K, M, V = self._operators(q)
        unpaired = [md.index for md, y in zip(modes, ys) if y is None]
        pairs = [(md, y) for md, y in zip(modes, ys) if y is not None]
        if not pairs:
            raise RuntimeError("modal_analysis: no left eigenvector found")
        X = np.array([md.u.x.array for md, _ in pairs])            # (n, N) right vectors
        Y = np.array([y for _, y in pairs])                         # (n, N) left vectors
        gram = Y @ (M @ X.T)                                        # [n, m] = y_n^T M u_m
        dg = np.sqrt(np.abs(np.diag(gram)))
        dg[dg == 0] = 1.0
        off = np.abs(gram) / np.outer(dg, dg)
        np.fill_diagonal(off, 0.0)
        ginv = np.linalg.inv(gram)
        a = X.conj() @ b
        at = Y @ b
        R = np.conj(a) * (ginv @ at)
        mu = np.array([complex(md.data["eigenvalue_scaled"]) for md, _ in pairs])
        lam = (1 - 1j * self.loss_tangent) * mu
        ws = e.omega_scale
        nu_v = 0.0
        g = np.zeros(len(pairs), complex)
        if self.viscosity and V is not None:
            nu_v = 2 * np.pi * self.viscosity_frequency_GHz * 1e9 / ws
            g = np.einsum("mn,nm->m", ginv, Y @ (V @ X.T))
        # complex resonance: nu^2 = lambda - i (nu - nu_v) g
        nu = np.sqrt(lam)
        for _ in range(4):
            nu = np.sqrt(lam - 1j * (nu - nu_v) * g)
        gam = -2 * nu.imag
        with np.errstate(divide="ignore", invalid="ignore"):
            ghat = np.where(gam > 0, pref * R / ((nu + 0.5j * g) * gam), np.nan + 0j)
            qf = np.where(gam > 0, nu.real / gam, np.inf)
        return {
            "index": [md.index for md, _ in pairs], "wavenumber_per_um": q,
            "lambda": lam, "g": g, "nu_v": float(nu_v), "residue": R, "overlap": a, "overlap_left": at,
            "prefactor": pref, "omega_scale": ws,
            "frequency_GHz": nu.real * ws / (2e9 * np.pi), "frequency_imag_GHz": nu.imag * ws / (2e9 * np.pi),
            "linewidth_MHz": gam * ws / (2e6 * np.pi), "quality_factor": qf,
            "gain_complex_per_W_per_m": ghat,
            "left_vectors": how, "gram_offdiagonal_max": float(off.max()) if off.size else 0.0,
            "unpaired": unpaired, "force_fraction_in_pml": self.force_fraction_in_pml,
        }

    def couplings(self, pump: Mode, stokes: Mode, modes: list[ElasticMode], mechanical_q: float | None = None,
                  ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Records of every acoustic mode of positive frequency (:meth:`coupling`) with the left/right
        analysis added, and the analysis itself (:meth:`modal_analysis`).

        Each record keeps the energy-normalised numbers (``gain_over_Qm_per_W_per_m``,
        ``gain_peak_per_W_per_m``; the Lorentzian uses the mode's total Q: the given uniform
        ``mechanical_q`` for a Hermitian problem, ``Re Omega_m / (-2 Im Omega_m)`` of the complex
        resonance otherwise) and gains ``mechanical_q_total``, ``frequency_imag_GHz``,
        ``gain_biorthogonal_per_W_per_m`` (complex ``G^``), ``gain_peak_biorthogonal_per_W_per_m``
        (``Re G^``), ``fano_asymmetry`` (``Im G^ / Re G^``) and ``residue_ratio`` (complex residue over
        the energy-normalised ``|a|^2 / int rho |u|^2``; 1 for a Hermitian problem)."""
        if mechanical_q is None and self.loss_tangent > 0:
            mechanical_q = 1.0 / self.loss_tangent
        modes = [md for md in modes if md.omega > 0 and np.isfinite(md.omega)]
        an = self.modal_analysis(pump, stokes, modes)
        pos = {i: k for k, i in enumerate(an["index"])}
        herm = not self.ela.nonhermitian
        out = []
        for md in modes:
            k = pos.get(md.index)
            if herm:
                qm = float(mechanical_q) if mechanical_q else float("inf")
            else:
                qm = float(an["quality_factor"][k]) if k is not None else float("nan")
            c = self.coupling(pump, stokes, md, mechanical_q=qm)
            if k is not None:
                gh = complex(an["gain_complex_per_W_per_m"][k])
                n_e = self._rho_u2(md) / (self.ela.rho_ref * 1e-12)  # int rho~ |u|^2 over the physical region (um^2)
                a2 = abs(an["overlap"][k]) ** 2
                c.update({
                    "mechanical_q_total": float(an["quality_factor"][k]) if np.isfinite(an["quality_factor"][k]) else None,
                    "frequency_imag_GHz": float(an["frequency_imag_GHz"][k]),
                    "linewidth_MHz": float(an["linewidth_MHz"][k]),
                    "gain_biorthogonal_per_W_per_m": [gh.real, gh.imag] if np.isfinite(gh.real) else None,
                    "gain_peak_biorthogonal_per_W_per_m": gh.real if np.isfinite(gh.real) else None,
                    "fano_asymmetry": gh.imag / gh.real if np.isfinite(gh.real) and gh.real != 0 else None,
                    "residue_ratio": ([(an["residue"][k] * n_e / a2).real, (an["residue"][k] * n_e / a2).imag]
                                      if a2 > 0 else None),
                })
            out.append(c)
        return out, an

    def driven_grid(self, analysis: dict[str, Any], start_GHz: float, stop_GHz: float, points: int = 101,
                    per_line: int = 15, widths: float = 4.0, min_relative_gain: float = 1e-3) -> np.ndarray:
        """Frequencies (GHz) for the driven problem: ``points`` uniform samples plus ``per_line``
        samples within ``+- widths`` linewidths of every resonance whose peak gain is at least
        ``min_relative_gain`` of the strongest (each sample costs one sparse LU)."""
        f = [np.linspace(start_GHz, stop_GHz, max(int(points), 2))]
        gh = np.abs(np.nan_to_num(np.asarray(analysis["gain_complex_per_W_per_m"])))
        if gh.size and gh.max() > 0:
            for k in np.flatnonzero(gh >= min_relative_gain * gh.max()):
                f0, hw = analysis["frequency_GHz"][k], 0.5e-3 * analysis["linewidth_MHz"][k]
                t = np.tan(np.linspace(-1, 1, per_line) * np.arctan(widths))  # denser at the centre
                f.append(f0 + hw * t)
        f = np.unique(np.concatenate(f))
        return f[(f >= start_GHz) & (f <= stop_GHz)]

    def driven_spectrum(self, pump: Mode, stokes: Mode, q: float, f_GHz, fields_at=None) -> dict[str, Any]:
        """Gain from the **driven** acoustic problem, without modes: at every frequency solve

            [(1 - i/Q_m) K(q) - i Omega V(q) - Omega^2 M] u = f_opt

        (PML included in ``K`` and ``M``; ``f_opt`` = :meth:`force_vector`) and take ``G(Omega) = 2
        omega Im<f_opt, u> / (P_p P_s)``, the acoustic power absorbed per unit pump and Stokes power.
        No normalisation of modes, no truncation of the modal sum; one sparse LU per frequency
        (serial).  The PML profile is the one of the last acoustic solve (``solve_wavenumber``).

        Returns ``{"frequency_GHz", "gain_per_W_per_m", "fields": {f: Function}}``; ``fields_at``
        (frequencies in GHz, nearest grid points) keeps the driven displacement (um per sqrt(W W) of
        pump x Stokes power in the Wolff normalisation, i.e. for unit ``P_p P_s`` product)."""
        from petsc4py import PETSc

        e = self.ela
        q = float(q)
        f = np.atleast_1d(np.asarray(f_GHz, float))
        b = self.force_vector(pump, stokes, q)
        pref = self._prefactor(pump, stokes)
        m = e.assemble()
        A0 = m["K0"].copy()
        A0.axpy(q, m["K1"])
        A0.axpy(q * q, m["K2"])
        A0.scale(1 - 1j * self.loss_tangent)
        Vq = None
        if self.viscosity:
            v = e.assemble_viscous()
            Vq = v["V0"].copy()
            Vq.axpy(q, v["V1"])
            Vq.axpy(q * q, v["V2"])
        ws = e.omega_scale
        rhs = A0.createVecRight()
        sol = A0.createVecRight()
        rhs.array[:] = b
        keep = set()
        if fields_at is not None:
            keep = {int(np.argmin(np.abs(f - x))) for x in np.atleast_1d(fields_at)}
        G = np.zeros(len(f))
        fields = {}
        Pp, Ps = abs(self._power_wolff(pump)), abs(self._power_wolff(stokes))
        for i, fi in enumerate(f):
            nu = 2 * np.pi * fi * 1e9 / ws
            A = A0.copy()
            A.axpy(-nu * nu, m["M"])
            if Vq is not None:
                A.axpy(-1j * nu, Vq)
            ksp = PETSc.KSP().create(self.mesh.comm)
            ksp.setOperators(A)
            ksp.setType("preonly")
            ksp.getPC().setType("lu")
            ksp.getPC().setFactorSolverType("mumps")
            ksp.solve(rhs, sol)
            G[i] = pref * float(np.imag(np.vdot(b, sol.array)))
            if i in keep:
                u = fem.Function(e.V, name="u_driven")
                # displacement (um) for P_p P_s = 1 W^2 (Wolff normalisation): d = (eps0 / c_ref) x / sqrt(P_p P_s)
                u.x.array[:] = sol.array * EPS0 / e.c_ref / np.sqrt(Pp * Ps)
                u.x.scatter_forward()
                fields[float(fi)] = u
            ksp.destroy()
            A.destroy()
        A0.destroy()
        if Vq is not None:
            Vq.destroy()
        rhs.destroy()
        sol.destroy()
        return {"frequency_GHz": f, "gain_per_W_per_m": G, "fields": fields}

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
