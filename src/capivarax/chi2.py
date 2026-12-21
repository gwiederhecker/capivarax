r"""Second-order (chi2) coupling of guided modes: SHG, SFG, DFG and SPDC.

Three waves with ``omega_3 = omega_1 + omega_2`` on one mesh, fields ``~ exp(i(beta z - omega t))``,
``E(t) = Re[E e^{-i omega t}]``, ``P_i = 2 eps0 d_ijk E_j E_k`` (``d = chi2 / 2``, pm/V).  With every mode
normalised to unit power (amplitudes ``A_j`` in sqrt(W)) the coupled equations are

    dA_3/dz = i omega_3 Gamma   A_1 A_2   exp(-i Dbeta z),      Dbeta = beta_3 - beta_1 - beta_2
    dA_1/dz = i omega_1 Gamma^* A_3 A_2^* exp(+i Dbeta z),      (and 1 <-> 2)
    Gamma = sqrt(Z0) / (2 c) * I,    I = int E_3,i^* d_ijk E_1,j E_2,k dA

(``E`` in the solver's normalisation, 0.5 Re int (E x Z0 H^*)_z dA = 1; one amplitude instead of two in SHG
from a single mode halves the source: ``dA_SH/dz = i (omega_SH / 2) Gamma A^2``).  One number describes
every process; ``kappa`` (1/(sqrt(W) cm)) is defined so that the phase-matched, undepleted result is

    SHG, SFG, DFG   P_generated = kappa^2 P_a P_b L^2     kappa = omega_g |Gamma| (x 1/2 for one-mode SHG)
    SPDC            parametric gain g = kappa sqrt(P_p)   kappa = sqrt(omega_s omega_i) |Gamma|
                    pairs / (s Hz) = kappa^2 P_p L^2 sinc^2(Dbeta L / 2)

``kappa`` is split into the contributions of the contracted (Voigt) components ``d_iJ``, in crystal axes
(the tabulated constants, fields projected on X, Y, Z) or in lab axes (the rotated tensor), per region.
The contributions add up to ``kappa``.  Theory and references: ``docs/chi2.md``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

__all__ = ["PROCESSES", "ROLES", "D_LABELS", "Chi2Coupling", "d_full", "d_contracted", "d_lab", "process_waves",
           "track_branches", "branch_beta", "tuning_curve", "integrand_maps", "qpm_factor", "qpm_numbers", "run_chi2"]

C0 = 299_792_458.0
Z0 = 376.730313668
#: contracted index J -> (j, k)
VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
D_LABELS = [f"d{i}{j}" for i in range(1, 4) for j in range(1, 7)]
PROCESSES = ("shg", "sfg", "dfg", "spdc")
#: names of waves 1, 2, 3 (omega_3 = omega_1 + omega_2)
ROLES = {"shg": ("fundamental", "fundamental_b", "second_harmonic"), "sfg": ("pump", "signal", "sum"),
         "dfg": ("signal", "idler", "pump"), "spdc": ("signal", "idler", "pump")}


# ---------------------------------------------------------------------------------------- tensors
def d_full(d: np.ndarray) -> np.ndarray:
    """``d_ijk`` (3, 3, 3), symmetric in jk, from the contracted 3x6 matrix."""
    D = np.zeros((3, 3, 3))
    for J, (j, k) in enumerate(VOIGT):
        D[:, j, k] = D[:, k, j] = np.asarray(d, float)[:, J]
    return D


def d_contracted(D: np.ndarray) -> np.ndarray:
    """Contracted 3x6 matrix of a ``d_ijk`` symmetric in jk."""
    return np.stack([np.asarray(D)[:, j, k] for j, k in VOIGT], axis=1)


def d_lab(d: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Contracted tensor in lab axes; columns of ``R`` are the crystal axes in lab coordinates."""
    return d_contracted(np.einsum("ia,jb,kc,abc->ijk", R, R, R, d_full(d)))


def contract_fields(T: np.ndarray) -> np.ndarray:
    """(..., 3, 3, 3) products ``E3_i^* E1_j E2_k`` -> (..., 3, 6): the shear slots hold ``jk + kj``."""
    T = np.asarray(T)
    return np.stack([T[..., j, k] if j == k else T[..., j, k] + T[..., k, j] for j, k in VOIGT], axis=-1)


# ---------------------------------------------------------------------------------------- waves
def process_waves(process: str, wavelength: float, signal: float | None = None) -> tuple[float, float, float]:
    """Vacuum wavelengths (um) of waves 1, 2, 3.  ``wavelength``: the fundamental (SHG), the first input
    (SFG) or the high-frequency pump (DFG, SPDC); ``signal``: the second input (SFG) or the signal
    (DFG; SPDC, default degenerate ``2 x wavelength``)."""
    p = str(process).lower()
    wl = float(wavelength)
    if p == "shg":
        return wl, wl, wl / 2
    if p == "sfg":
        if signal is None:
            raise ValueError("chi2.signal_wavelength_um is needed for SFG (the second input wave)")
        return wl, float(signal), 1.0 / (1.0 / wl + 1.0 / float(signal))
    if p in ("dfg", "spdc"):
        if signal is None:
            if p == "dfg":
                raise ValueError("chi2.signal_wavelength_um is needed for DFG")
            signal = 2 * wl
        if float(signal) <= wl:
            raise ValueError(f"{p.upper()}: the signal wavelength ({signal} um) must be longer than the pump's ({wl} um)")
        return float(signal), 1.0 / (1.0 / wl - 1.0 / float(signal)), wl
    raise ValueError(f"chi2.process must be one of {PROCESSES}, not {process!r}")


def kappa_scale(process: str, waves, one_mode: bool = False) -> float:
    """``kappa = scale * |I|`` in 1/(sqrt(W) cm) for ``I`` in pm/V/um."""
    w1, w2, w3 = (2 * np.pi * C0 / (l * 1e-6) for l in waves)
    w = {"shg": w3 / 2 if one_mode else w3, "sfg": w3, "dfg": w2, "spdc": np.sqrt(w1 * w2)}[process]
    return w * np.sqrt(Z0) / (2 * C0) * 1e-12 * 1e6 * 1e-2


def qpm_factor(order: int = 1, duty: float = 0.5) -> float:
    """Reduction of ``kappa`` by the ``order``-th Fourier harmonic of a +-1 poling pattern."""
    return abs(2 / (np.pi * order) * np.sin(np.pi * order * duty))


def qpm_numbers(kappa: float, delta_beta: float, qpm: dict[str, Any] | None = None, length_mm: float = 10.0) -> dict[str, float]:
    """Poled-guide figures of a coupling: period that matches ``delta_beta`` (1/um), ``kappa`` with the
    grating factor, mismatch left by ``qpm["period_um"]`` and conversion over ``length_mm``."""
    q = {"order": 1, "duty": 0.5, "period_um": None, **{k: v for k, v in (qpm or {}).items() if v is not None}}
    db = abs(delta_beta)
    kq = kappa * qpm_factor(q["order"], q["duty"])
    residual = 0.0 if q["period_um"] is None else db - 2 * np.pi * q["order"] / q["period_um"]
    x = residual * float(length_mm) * 1e3 / 2
    return {"kappa_qpm_per_sqrtW_cm": kq, "eta_qpm_percent_per_W_cm2": 100 * kq**2,
            "qpm_period_um": 2 * np.pi * q["order"] / db if db else float("inf"),
            "coherence_length_um": np.pi / db if db else float("inf"), "residual_mismatch_per_um": residual,
            "conversion_percent_per_W": 100 * (kq * float(length_mm) / 10) ** 2 * float(np.sinc(x / np.pi) ** 2)}


# ---------------------------------------------------------------------------------------- overlaps
class Chi2Coupling:
    """Overlap integrals between modes of an :class:`capivarax.solver.OpticalModeSolver`.

    The fields are evaluated at the quadrature points of the cells with a chi2 tensor; the 27 products
    ``int E3_i^* E1_j E2_k dA`` per region then give every ``d_iJ`` contribution in any frame."""

    def __init__(self, solver, quadrature_degree: int | None = None):
        import basix
        import ufl
        from dolfinx import fem

        tr = solver.transform
        if solver.cyl is not None or tr.twist_rate or not (tr.is_identity() or tr.name == "pml"):
            raise ValueError("chi2 overlaps support straight Cartesian guides (optionally with geometry.pml): no twist, "
                             "cylindrical coordinates or solver.transform yet")
        self.solver = solver
        msh = self.mesh = solver.mesh
        s = solver.settings
        k = s.degree if s.element_family == "N1curl" else s.degree + 1
        self.qdeg = int(quadrature_degree or 3 * k + 2 * (msh.geometry.cmap.degree - 1))
        n = msh.topology.index_map(msh.topology.dim).size_local
        ct = solver.bundle.cell_tags
        self.regions: list[dict[str, Any]] = []
        cells, at = [], 0
        for r in solver.regions:
            d = solver.lib[r.material].d_voigt
            if d is None or not np.any(d):
                continue
            c = ct.find(r.tag)
            c = np.asarray(c[c < n], np.int32)
            R = solver.region_rotation(r)
            self.regions.append({"name": r.name, "tag": int(r.tag), "material": r.material, "R": R,
                                 "d": np.asarray(d, float), "d_lab": d_lab(d, R), "slice": slice(at, at + c.size)})
            cells.append(c)
            at += c.size
        if not self.regions:
            raise ValueError("no region has a second-order tensor: give the material nonlinear.d_pm_per_V "
                             "(built in for LiNbO3 and KTP)")
        self.cells = np.concatenate(cells)
        X, w = basix.make_quadrature(basix.CellType.triangle, self.qdeg)
        self._nq = len(w)
        self._u = fem.Function(solver.V)
        E, _ = solver.fields(self._u, 1.0, 1.0, physical=True)
        self._E = fem.Expression(E, X)
        J = fem.Expression(abs(ufl.JacobianDeterminant(msh)) * solver.w_phys, X)
        self.weights = (np.real(self._eval(J)).reshape(-1, self._nq) * w[None, :]).ravel()

    def _eval(self, expr) -> np.ndarray:
        if self.cells.size == 0:
            return np.zeros((0, self._nq))
        return np.asarray(expr.eval(self.mesh, self.cells))

    def fields(self, md) -> np.ndarray:
        """E of a mode at the quadrature points of the nonlinear cells, shape (3, points)."""
        self._u.x.array[:] = md.u.x.array
        return self._eval(self._E).reshape(-1, 3).T

    def products(self, E1, E2, E3) -> np.ndarray:
        """``int E3_i^* E1_j E2_k dA`` (um^2) for lists of sampled fields: (regions, n1, n2, n3, 3, 3, 3)."""
        E1, E2, E3 = (np.asarray(E).reshape(-1, 3, len(self.weights)) for E in (E1, E2, E3))
        n1, n2, n3 = len(E1), len(E2), len(E3)
        out = np.zeros((len(self.regions), n1, n2, n3, 3, 3, 3), complex)
        for r, reg in enumerate(self.regions):
            sl = reg["slice"]
            sl = slice(sl.start * self._nq, sl.stop * self._nq)
            B = E2[:, :, sl].reshape(3 * n2, -1)
            F = (np.conj(E3[:, :, sl]) * self.weights[sl]).reshape(3 * n3, -1).T
            for a in range(n1):
                for j in range(3):
                    T = (E1[a, j, sl][None, :] * B) @ F  # (n2 k, n3 i)
                    out[r, a, :, :, :, j, :] = T.reshape(n2, 3, n3, 3).transpose(0, 2, 3, 1)
        return self.mesh.comm.allreduce(out)

    def record(self, T: np.ndarray, modes, waves, process: str, qpm: dict[str, Any] | None = None,
               length_mm: float = 10.0) -> dict[str, Any]:
        """The numbers of one triplet from its products ``T`` (regions, 3, 3, 3); ``modes`` = (1, 2, 3)."""
        m1, m2, m3 = modes
        one = process == "shg" and m1.index == m2.index
        scale = kappa_scale(process, waves, one)
        crystal = np.zeros((len(self.regions), 3, 6), complex)
        lab, bare = np.zeros_like(crystal), np.zeros_like(crystal)
        for r, reg in enumerate(self.regions):
            R = reg["R"]  # crystal components of a lab vector: R^T v
            bare[r] = contract_fields(np.einsum("ia,jb,kc,ijk->abc", R, R, R, T[r]))
            crystal[r] = reg["d"] * bare[r]
            lab[r] = reg["d_lab"] * contract_fields(T[r])
        I = crystal.sum()
        big = np.abs(crystal).sum()
        ref = I if abs(I) > 1e-9 * big else crystal.ravel()[int(np.argmax(np.abs(crystal)))]
        phase = np.conj(ref) / abs(ref) if abs(ref) > 0 else 1.0
        kap = scale * abs(I)
        n = [m.neff.real for m in modes]
        db = float(m3.beta.real - m1.beta.real - m2.beta.real)
        dmax = max(float(np.abs(reg["d"]).max()) for reg in self.regions)

        def comps(a):
            return {lb: complex(v) for lb, v in zip(D_LABELS, (phase * scale * a).ravel())}

        return {
            "modes": [m1.index, m2.index, m3.index],
            "neff": n,
            "kappa_per_sqrtW_cm": kap,
            "eta_percent_per_W_cm2": 100 * kap**2,
            "delta_beta_per_um": db,
            **qpm_numbers(kap, db, qpm, length_mm),
            "group_velocity_mismatch_fs_per_mm": [
                (m3.data["group_index"] - m.data["group_index"]) / C0 * 1e12 if "group_index" in m3.data
                and "group_index" in m.data else None for m in (m1, m2)],
            "effective_area_um2": 8 * dmax**2 / (n[0] * n[1] * n[2] * abs(I) ** 2) if abs(I) > 0 else float("inf"),
            "effective_area_reference_d_pm_per_V": dmax,
            "overlap_pm_per_V_per_um": float(abs(I)),
            "cancellation": float(abs(I) / big) if big else 0.0,
            "crystal_components": comps(crystal.sum(axis=0)),
            "lab_components": comps(lab.sum(axis=0)),
            "region_components": {reg["name"]: comps(crystal[r]) for r, reg in enumerate(self.regions)}
            if len(self.regions) > 1 else None,
            "field_overlaps_per_um": {lb: complex(v) for lb, v in zip(D_LABELS, (phase * bare.sum(axis=0)).ravel())},
            "phase": [float(np.real(phase)), float(np.imag(phase))],
        }

    def couplings(self, waves_modes, waves, process: str, qpm=None, length_mm: float = 10.0,
                  triplets=None) -> list[dict[str, Any]]:
        """Records of every combination of the modes of waves 1, 2, 3 (or of the index triplets given)."""
        M1, M2, M3 = waves_modes
        cache: dict[int, np.ndarray] = {}

        def F(md):
            if id(md) not in cache:
                cache[id(md)] = self.fields(md)
            return cache[id(md)]

        if triplets is not None:
            out = []
            for a, b, c in triplets:
                T = self.products([F(M1[a])], [F(M2[b])], [F(M3[c])])[:, 0, 0, 0]
                out.append(self.record(T, (M1[a], M2[b], M3[c]), waves, process, qpm, length_mm))
            return out
        T = self.products([F(m) for m in M1], [F(m) for m in M2], [F(m) for m in M3])
        same = process == "shg"  # both fundamentals from one list: a <= b
        return [self.record(T[:, a, b, c], (M1[a], M2[b], M3[c]), waves, process, qpm, length_mm)
                for a in range(len(M1)) for b in range(a if same else 0, len(M2)) for c in range(len(M3))]


# ---------------------------------------------------------------------------------------- integrand maps
def _lattice(k: int) -> np.ndarray:
    """Equispaced nodes of degree ``k`` on the reference triangle, vertices first."""
    v = [(0, 0), (k, 0), (0, k)]
    return np.array(v + [(i, j) for j in range(k + 1) for i in range(k + 1 - j) if (i, j) not in v], float) / k


def integrand_maps(E1, E2, E3, regions, scale: float, phase: complex = 1.0, degree: int = 4) -> dict[str, np.ndarray]:
    """Integrand of ``kappa`` per ``d_iJ`` as ``capivarax-fem/1`` arrays (NumPy only).

    ``E1, E2, E3``: :class:`capivarax.femfield.FEMField` of the modes (same mesh); ``regions``: dicts with
    ``tag``, ``rotation`` (crystal axes in lab, columns) and ``d_crystal_pm_per_V`` (3x6).  Components
    ``f_d11`` ... ``f_d36`` (crystal axes) and ``fl_d11`` ... (lab axes), 1/(sqrt(W) cm um^2): integrated over the
    cross-section they give the reported contributions (up to the interpolation at ``degree``)."""
    ref = _lattice(int(degree))
    nc, nn = len(E1.cells), len(ref)
    cells = np.repeat(np.arange(nc), nn)
    xi, eta = np.tile(ref[:, 0], nc), np.tile(ref[:, 1], nc)
    X, Y, _, _ = E1._map(cells, xi, eta)
    E = []
    for f in (E1, E2, E3):
        if f.cells.shape != E1.cells.shape:
            raise ValueError("integrand maps need the three modes on the same mesh")
        v = f.eval_ref(["Ex", "Ey", "Ez"], cells, xi, eta)
        E.append(np.stack([v["Ex"], v["Ey"], v["Ez"]]))
    crystal, lab = np.zeros((3, 6, nc * nn), complex), np.zeros((3, 6, nc * nn), complex)
    tag = np.repeat(E1.cell_tag, nn)
    for reg in regions:
        on = np.flatnonzero(tag == int(reg["tag"]))
        R, d = np.asarray(reg["rotation"], float), np.asarray(reg["d_crystal_pm_per_V"], float)
        for out, rot, dd in ((crystal, R.T, d), (lab, np.eye(3), d_lab(d, R))):
            a, b, c = (rot @ F[:, on] for F in E)
            for J, (j, k) in enumerate(VOIGT):
                S = a[j] * b[k] + (a[k] * b[j] if j != k else 0)
                for i in range(3):
                    if dd[i, J]:
                        out[i, J, on] = phase * scale * dd[i, J] * np.conj(c[i]) * S
    names = [f"{p}_d{i}" for p in ("f", "fl") for i in (1, 2, 3)]
    arrs = {f"{p}_d{i + 1}{J + 1}": A[i, J] for p, A in (("f", crystal), ("fl", lab)) for i in range(3) for J in range(6)}
    keep = {k: E1.data[k] for k in ("mesh_nodes", "mesh_cells", "mesh_degree", "region_names", "region_tags") if k in E1.data}
    return {"format": np.str_("capivarax-fem/1"), "kind": np.str_("chi2"), "fields": np.array(names, dtype=str),
            "component_labels": np.array(list("123456"), dtype=str), "degree": np.int32(degree),
            "continuous": np.bool_(False), "ref_points": ref, "x": X, "y": Y,
            "cells": np.arange(nc * nn, dtype=np.int32).reshape(nc, nn), "cell_tag": np.asarray(E1.cell_tag),
            "meta": np.str_(json.dumps({"kind": "chi2 overlap integrands", "units": "1/(sqrt(W) cm um^2)",
                                        "components": "f_dIJ: crystal axes; fl_dIJ: lab axes"})),
            **keep, **arrs}


# ---------------------------------------------------------------------------------------- broadband dispersion
class _ModeSampler:
    """Cheap scalars of many modes (forms compiled once): polarisation, power fractions, effective area."""

    def __init__(self, solver, nonlinear_tags=(), frame: float = 0.1):
        import basix
        import ufl
        from dolfinx import fem

        self.s = solver
        msh = solver.mesh
        n = msh.topology.index_map(msh.topology.dim).size_local
        self.cells = np.arange(n, dtype=np.int32)
        X, w = basix.make_quadrature(basix.CellType.triangle, 2 * solver.settings.degree + 2)
        self.nq = len(w)
        self.u = fem.Function(solver.V)
        self.b, self.k = fem.Constant(msh, np.complex128(1)), fem.Constant(msh, np.complex128(1))
        E, H = solver.fields(self.u, self.b, self.k, physical=True)
        self.E, self.H = fem.Expression(E, X), fem.Expression(H, X)
        ev = lambda e: np.real(np.asarray(fem.Expression(e, X).eval(msh, self.cells)))  # noqa: E731
        self.w = (ev(abs(ufl.JacobianDeterminant(msh)) * solver.w_phys).reshape(n, -1) * w).ravel()
        x = ev(ufl.SpatialCoordinate(msh)).reshape(n * self.nq, -1)
        x0, y0, x1, y1 = solver.bundle.geometry.bounding_box()
        fx, fy = frame * (x1 - x0), frame * (y1 - y0)
        self.edge = (x[:, 0] < x0 + fx) | (x[:, 0] > x1 - fx) | (x[:, 1] < y0 + fy) | (x[:, 1] > y1 - fy)
        tags = np.zeros(n, int)
        ct = solver.bundle.cell_tags
        ok = ct.indices < n
        tags[ct.indices[ok]] = ct.values[ok]
        self.nl = np.repeat(np.isin(tags, list(nonlinear_tags)), self.nq)

    def __call__(self, md) -> dict[str, float]:
        self.u.x.array[:] = md.u.x.array
        self.b.value, self.k.value = md.beta, md.k0
        E = np.asarray(self.E.eval(self.s.mesh, self.cells)).reshape(-1, 3)
        H = np.asarray(self.H.eval(self.s.mesh, self.cells)).reshape(-1, 3)
        e2 = np.abs(E) ** 2
        S = 0.5 * np.real(E[:, 0] * np.conj(H[:, 1]) - E[:, 1] * np.conj(H[:, 0])) * self.w
        I = e2.sum(1)
        v = np.array([self.w @ e2[:, 0], self.w @ e2[:, 1], self.w @ I, self.w @ I**2, S.sum(), S[self.edge].sum(),
                      S[self.nl].sum()])
        v = self.s.mesh.comm.allreduce(v)
        return {"te_fraction": float(v[0] / (v[0] + v[1])), "effective_area_um2": float(v[2] ** 2 / v[3]),
                "edge_power_fraction": float(v[5] / v[4]), "nonlinear_power_fraction": float(v[6] / v[4])}


def _solve(solver, sampler, wl, num_modes, n_target=None):
    modes = solver.solve_wavelength(wl, num_modes, n_target)
    ng = solver.group_indices(modes)  # leaves the operators assembled at wl
    for md, g in zip(modes, ng):
        md.data.update(sampler(md))
        md.data["group_index"] = g
    return modes


def track_branches(solver, wavelengths, num_modes: int, n_target=None, sampler=None, on_mode=None,
                   min_overlap: float = 0.5, memory: int = 2, verbose: bool = False):
    """Solve ``num_modes`` modes at every wavelength and link them into branches by field overlap.

    Every step matches the modes to the last field of the known branches (seen at most ``memory`` steps
    ago) with the assignment of largest total overlap; a mode that overlaps no branch by ``min_overlap``
    starts a new one.  Returns ``(branches, {wavelength: modes})``; a branch is a list of modes in order of
    increasing wavelength.  ``on_mode(md)`` is called once per solved mode."""
    from scipy.optimize import linear_sum_assignment

    sampler = sampler or _ModeSampler(solver)
    branches: list[list] = []
    last: list[int] = []
    at: dict[float, list] = {}
    for step, wl in enumerate(sorted(float(w) for w in wavelengths)):
        modes = _solve(solver, sampler, wl, num_modes, n_target)
        active = [b for b in range(len(branches)) if step - last[b] <= memory]
        taken = {}
        if active and modes:
            O = np.array([[solver.overlap(branches[b][-1].u, m.u) for m in modes] for b in active])
            for i, j in zip(*linear_sum_assignment(-O)):
                if O[i, j] >= min_overlap:
                    taken[j] = (active[i], float(O[i, j]))
        for j, md in enumerate(modes):
            if j in taken:
                b, ov = taken[j]
                branches[b].append(md)
                last[b] = step
            else:
                b, ov = len(branches), None
                branches.append([md])
                last.append(step)
            md.data["branch"], md.data["overlap"] = b, ov
            if on_mode:
                on_mode(md)
        at[wl] = modes
        if verbose:
            print(f"  {wl:.5f} um: " + ", ".join(f"{m.data['branch']}:{m.neff.real:.5f}" for m in modes), flush=True)
    return branches, at


def branch_table(modes) -> dict[str, list]:
    """Dispersion table of a branch (:func:`capivarax.dispersion.dispersion_table`) in order of frequency."""
    from .dispersion import dispersion_table

    modes = sorted(modes, key=lambda m: -m.wavelength)
    if len(modes) >= 3:
        t = dispersion_table([m.wavelength for m in modes], [m.beta for m in modes], [m.data["group_index"] for m in modes])
    else:
        nan = np.full(len(modes), np.nan)
        w = np.array([2 * np.pi * C0 / (m.wavelength * 1e-6) for m in modes])
        t = {"wavelength_um": [m.wavelength for m in modes], "omega_rad_per_s": w, "frequency_THz": w / 2e12 / np.pi,
             "beta_per_m": [m.beta.real * 1e6 for m in modes], "neff": [m.neff.real for m in modes],
             "group_index": [m.data["group_index"] for m in modes],
             "beta1_s_per_m": [m.data["group_index"] / C0 for m in modes], "beta2_ps2_per_km": nan,
             "beta3_ps3_per_km": nan, "beta4_ps4_per_km": nan, "D_ps_per_nm_km": nan}
    out = {k: [None if not np.isfinite(x) else float(x) for x in v] for k, v in t.items()}
    out["mode_index"] = [m.index for m in modes]
    for k in ("te_fraction", "effective_area_um2", "edge_power_fraction", "nonlinear_power_fraction", "overlap", "fem_file"):
        out[k] = [m.data.get(k) for m in modes]
    return out


def branch_beta(table: dict[str, Any]):
    """``beta(omega)`` (1/m) of a branch table: cubic Hermite through beta and the exact slope n_g/c;
    NaN outside the solved range."""
    from scipy.interpolate import CubicHermiteSpline

    w = np.asarray(table["omega_rad_per_s"], float)
    if len(w) < 2:
        raise ValueError("a branch needs at least two wavelengths for phase-matching curves")
    return CubicHermiteSpline(w, np.asarray(table["beta_per_m"], float), np.asarray(table["beta1_s_per_m"], float),
                              extrapolate=False)


def tuning_curve(process: str, tables, wavelength: float, signal: float | None = None, kappa: float | None = None,
                 length_mm: float = 10.0, period_um: float | None = None, order: int = 1, points: int = 801,
                 span: tuple[float, float] | None = None) -> dict[str, Any]:
    """Phase matching of three branches (tables of waves 1, 2, 3) against wavelength.

    The axis is the fundamental (SHG), the first input at fixed second input (SFG) or the signal at fixed
    pump (DFG, SPDC), over the part of the band where the three branches were solved.  Returns ``axis_um``,
    ``delta_beta_per_um``, ``qpm_period_um`` and ``response`` = sinc^2 of the mismatch left by a grating of
    ``period_um`` (default: matched at the nominal wavelengths) over ``length_mm``.  With ``kappa``
    (1/(sqrt(W) cm), grating factor included): ``conversion_percent_per_W`` (SHG, SFG, DFG) or, for SPDC,
    ``pairs_per_s_GHz_mW`` and ``pairs_per_s_mW``.  The overlap is held at its nominal value; its
    frequency prefactor is not."""
    w = lambda l: 2 * np.pi * C0 / (np.asarray(l, float) * 1e-6)  # noqa: E731
    waves = process_waves(process, wavelength, signal)
    B = [branch_beta(t) for t in tables]
    rng = [(b.x[0], b.x[-1]) for b in B]
    W1, W2, W3 = (float(w(l)) for l in waves)

    def three(x):
        if process == "shg":
            return x, x, 2 * x
        if process == "sfg":
            return x, np.full_like(x, W2), x + W2
        return x, W3 - x, np.full_like(x, W3)

    def beta(k, v):  # samples a rounding error outside the solved range belong to its end
        lo, hi = rng[k]
        return B[k](np.where(np.abs(v - np.clip(v, lo, hi)) < 1e-9 * hi, np.clip(v, lo, hi), v))

    def dbeta(x):
        a, b, c = three(np.asarray(x, float))
        return beta(2, c) - beta(0, a) - beta(1, b)

    lo, hi = rng[0]
    if process == "shg":
        lo, hi = max(lo, rng[1][0], rng[2][0] / 2), min(hi, rng[1][1], rng[2][1] / 2)
    elif process == "sfg":
        lo, hi = max(lo, rng[2][0] - W2), min(hi, rng[2][1] - W2)
    else:
        lo, hi = max(lo, W3 - rng[1][1]), min(hi, W3 - rng[1][0])
    if span:
        lo, hi = max(lo, float(w(max(span)))), min(hi, float(w(min(span))))
    db0 = float(np.atleast_1d(dbeta(np.array([W1])))[0])
    if not hi > lo or not np.isfinite(db0):
        raise ValueError("the chosen branches do not cover the wavelengths of this process: extend the dispersion range")
    K = 2 * np.pi * order / (period_um * 1e-6) * np.sign(db0 or 1.0) if period_um else db0
    L = float(length_mm) * 1e-3
    x = np.linspace(lo, hi, int(points))
    # refine around the phase-matched wavelengths: |residual| L below a few pi
    res = dbeta(x) - K
    near = np.flatnonzero((np.abs(res[:-1]) * L < 60) | (np.sign(res[:-1]) != np.sign(res[1:])))
    if near.size and near.size < len(x) - 1:
        extra = max(int(points) // near.size, 4)
        x = np.unique(np.concatenate([x] + [np.linspace(x[i], x[i + 1], extra) for i in near]))
    db = dbeta(x)
    res = db - K
    s2 = np.sinc(res * L / 2 / np.pi) ** 2
    with np.errstate(divide="ignore"):
        per = 2 * np.pi * order / np.abs(db) * 1e6
    o = np.argsort(-x)
    x, db, per, s2, res = x[o], db[o], per[o], s2[o], res[o]
    a, b, c = three(x)
    out: dict[str, Any] = {"process": process, "axis": {"shg": "fundamental", "sfg": "pump"}.get(process, "signal"),
                           "axis_um": 2 * np.pi * C0 / x * 1e6, "delta_beta_per_um": db * 1e-6, "qpm_period_um": per,
                           "response": s2, "grating_period_um": float(2 * np.pi * order / abs(K) * 1e6) if K else None,
                           "length_mm": float(length_mm), "nominal_um": waves[0]}
    if kappa is not None:
        g2 = (kappa * 100 * L) ** 2  # (1/(sqrt(W) m) x m)^2 at the nominal frequencies
        if process == "spdc":
            dens = g2 * (a * b) / (W1 * W2) * s2  # pairs / (s Hz W)
            out["pairs_per_s_GHz_mW"] = dens * 1e9 * 1e-3
            half = 0.5 if tables[0] is tables[1] or tables[0] == tables[1] else 1.0  # one mode: every pair counted twice
            out["pairs_per_s_mW"] = float(half * abs(np.trapezoid(dens, x / (2 * np.pi))) * 1e-3)
        else:
            g = {"shg": c / W3, "sfg": c / W3, "dfg": b / W2}[process]
            out["conversion_percent_per_W"] = 100 * g2 * g**2 * s2
    return out


# ---------------------------------------------------------------------------------------- run (physics: chi2)
def dispersion_wavelengths(spec: dict[str, Any], waves) -> list[float]:
    """Grid uniform in frequency from ``start_um`` to ``stop_um`` (default: the process wavelengths with a 10 %
    margin) that contains the process wavelengths themselves."""
    a = float(spec.get("start_um") or min(waves) / 1.1)
    b = float(spec.get("stop_um") or max(waves) * 1.1)
    if not 0 < a < b:
        raise ValueError("chi2.dispersion needs 0 < start_um < stop_um")
    if a > min(waves) * (1 + 1e-9) or b < max(waves) * (1 - 1e-9):
        raise ValueError(f"chi2.dispersion range {a:g}-{b:g} um does not contain the process wavelengths "
                         + ", ".join(f"{w:.6g}" for w in sorted(set(waves))))
    n = max(int(spec.get("points", 21)), 2)
    f = np.linspace(1 / b, 1 / a, n)
    grid = {float(v): None for v in f}
    for w in sorted(set(waves)):  # an interior sample closer than half a step moves; the ends stay
        near = [v for v in f[1:-1] if v in grid and grid[v] is None and abs(v - 1 / w) < 0.5 * (f[1] - f[0])]
        if near:
            grid[min(near, key=lambda v: abs(v - 1 / w))] = w
        elif min(abs(v - 1 / w) for v in f[[0, -1]]) < 1e-9 * f[-1]:
            grid[float(min(f[[0, -1]], key=lambda v: abs(v - 1 / w)))] = w
        else:
            grid[1 / w] = w
    return sorted(w if w is not None else 1 / v for v, w in grid.items())


def _selected(ccfg: dict[str, Any], process: str) -> tuple[int | None, int | None, int | None]:
    roles = ROLES[process]
    m = dict(ccfg.get("modes") or {})
    unknown = set(m) - set(roles)
    if unknown:
        raise ValueError(f"chi2.modes: {sorted(unknown)} not waves of {process} {roles}")
    a, b, c = (None if m.get(r) is None else int(m[r]) for r in roles)
    return (a, a if process == "shg" and b is None else b, c)


def _strongest(recs, sel, process: str) -> dict[str, Any] | None:
    """The coupling with the modes ``sel``; where ``sel`` is None, the one with the largest kappa."""
    def ok(r):
        a, b, c = r["modes"]
        if process == "shg" and sel[1] is None and a != b:
            return False  # default: both fundamental photons from one mode
        fits = lambda x, y: (sel[0] in (None, x)) and (sel[1] in (None, y))  # noqa: E731
        return sel[2] in (None, c) and (fits(a, b) or (process == "shg" and fits(b, a)))

    return max((r for r in recs if ok(r)), key=lambda r: r["kappa_per_sqrtW_cm"], default=None)


def run_chi2(cfg: dict[str, Any], base_dir: str = ".", write: bool = True, verbose: bool = False) -> dict[str, Any]:
    """``physics: chi2``: overlap integrals of SHG, SFG, DFG or SPDC between the modes of one guide.

    Input keys: ``geometry``, ``materials`` and ``solver`` as for optics (``solver.num_modes``: modes solved at
    every wavelength); ``wavelength`` (one value) and ``chi2`` as in :func:`process_waves` and the schema::

        process: shg                  # shg | sfg | dfg | spdc
        signal_wavelength_um: 1.6     # SFG: second input; DFG, SPDC: signal (SPDC default: degenerate)
        modes: {fundamental: 0}       # indices (decreasing n_eff at each wavelength); a wave left out
                                      # takes the mode that gives the largest kappa
        couplings: all                # or selected: report only the selected triplet
        dispersion: {points: 21}      # solve and link every mode over the band (true / false / range)
        length_mm: 10
        qpm: {order: 1, duty: 0.5, period_um: null}

    Writes ``results.json``, ``chi2_couplings.csv``, ``chi2_dispersion.csv`` and, with ``output.fields``, the
    native FEM files of the modes and of the integrands of the selected triplet."""
    from . import __version__
    from .runner import _field_output, _jsonable, _wavelengths, build_problem, fem_fields

    t0 = time.time()
    geo = cfg.get("geometry") or {}
    for key in ("twist", "symmetry", "coordinates"):
        if geo.get(key):
            raise ValueError(f"physics: chi2 does not support geometry.{key} yet")
    if (cfg.get("solver") or {}).get("transform"):
        raise ValueError("physics: chi2 does not support solver.transform")
    ccfg = dict(cfg.get("chi2") or {})
    process = str(ccfg.get("process", "shg")).lower()
    wls = _wavelengths(cfg)
    if len(wls) != 1:
        raise ValueError("physics: chi2 needs a single wavelength (SHG: fundamental; SFG: first input; DFG, SPDC: pump); "
                         "the dispersion band is set by chi2.dispersion")
    waves = process_waves(process, wls[0], ccfg.get("signal_wavelength_um"))
    roles = ROLES[process]
    sel = _selected(ccfg, process)
    which = str(ccfg.get("couplings", "all")).lower()
    if which not in ("all", "selected", "none"):
        raise ValueError("chi2.couplings must be all, selected or none")
    qpm = dict(ccfg.get("qpm") or {})
    length = float(ccfg.get("length_mm", 10.0))
    scfg = cfg.get("solver", {}) or {}
    n_modes = max(int(scfg.get("num_modes", 4)), max(m for m in (*sel, 0) if m is not None) + 1)
    n_target = scfg.get("n_target")
    if n_target is not None and verbose:
        print("note: solver.n_target is used at every wavelength")

    solver = build_problem(cfg, base_dir)
    cc = Chi2Coupling(solver)
    sampler = _ModeSampler(solver, [r["tag"] for r in cc.regions])
    ocfg = cfg.get("output", {}) or {}
    outdir = os.path.join(base_dir, ocfg.get("directory", "out")) if write else None
    _, _, fem_out = _field_output(ocfg)
    msh = solver.mesh
    if outdir and msh.comm.rank == 0:
        os.makedirs(outdir, exist_ok=True)
    save = bool(outdir and fem_out)

    dcfg = ccfg.get("dispersion", False)
    dcfg = {} if dcfg is True else dcfg
    branches = None
    distinct = sorted(set(waves))
    if isinstance(dcfg, dict):
        keep_fields = save and bool(dcfg.get("fields", True))

        def on_mode(md):
            if keep_fields and md.wavelength not in distinct:
                md.data["fem_file"] = f"fem_wl{md.wavelength:.6g}_m{md.index}.npz"
                _save_e_only(solver, md, os.path.join(outdir, md.data["fem_file"]))

        nm = max(int(dcfg.get("num_modes", n_modes)), n_modes)
        branches, at = track_branches(solver, dispersion_wavelengths(dcfg, waves), nm, n_target, sampler, on_mode,
                                      verbose=verbose)
    else:
        at = {w: _solve(solver, sampler, w, n_modes, n_target) for w in distinct}
    lists = [at[w] for w in waves]
    for role, lst, s in zip(roles, lists, sel):
        if s is not None and s >= len(lst):
            raise RuntimeError(f"only {len(lst)} modes at the {role} wavelength; cannot use mode {s}")
    if save:
        for w in distinct:
            solver.set_wavelength(w)  # H uses mu only; kept consistent for the metadata
            for md in at[w]:
                md.data["fem_file"] = f"fem_wl{w:.6g}_m{md.index}.npz"
                np.savez_compressed(os.path.join(outdir, md.data["fem_file"]), **fem_fields(solver, md))

    def mode_record(md):
        d = md.data
        return {"index": md.index, "neff": [md.neff.real, md.neff.imag], "beta_per_um": [md.beta.real, md.beta.imag],
                "residual": md.residual,
                **{k: d.get(k) for k in ("group_index", "te_fraction", "effective_area_um2", "edge_power_fraction",
                                         "nonlinear_power_fraction", "branch", "fem_file")}}

    results: dict[str, Any] = {
        "format": "capivarax-results/1", "code_version": __version__, "physics": "chi2", "name": cfg.get("name", ""),
        "input": cfg,
        "mesh": {"num_cells": int(msh.topology.index_map(2).size_global),
                 "geometric_order": int(msh.geometry.cmap.degree),
                 "num_dofs": int(solver.V.dofmap.index_map.size_global * solver.V.dofmap.index_map_bs),
                 "quadrature_degree": cc.qdeg},
        "conventions": {
            "frame": "x, y transverse (mesh); z propagation; fields ~ exp(i(beta z - omega t)), E(t) = Re[E exp(-i omega t)]",
            "waves": "omega_3 = omega_1 + omega_2; delta_beta = beta_3 - beta_1 - beta_2",
            "d": "P_i = 2 eps0 d_ijk E_j E_k, d = chi2/2 (pm/V), contracted J = 1..6 = xx, yy, zz, yz, xz, xy",
            "kappa": "P_generated = kappa^2 P_a P_b L^2 (SHG: P^2) phase matched and undepleted, uniform crystal; "
                     "SPDC: gain kappa sqrt(P_p). *_qpm: times the grating factor 2/(pi m) sin(pi m duty)",
            "components": "contributions to kappa, 1/(sqrt(W) cm), of every d_iJ in crystal axes (crystal_components) "
                          "or lab axes (lab_components); they add up to kappa. Overall phase: kappa real positive",
            "effective_area": "kappa^2 = 2 omega_g^2 d^2 / (n1 n2 n3 c^3 eps0 A) (one-mode SHG: omega_g = "
                              "omega_fundamental) with d = effective_area_reference_d_pm_per_V",
        },
        "chi2": {
            "process": process, "roles": list(roles), "wavelengths_um": list(waves),
            "length_mm": length, "qpm": {"order": 1, "duty": 0.5, "period_um": None, **qpm},
            "regions": [{"name": r["name"], "tag": r["tag"], "material": r["material"], "rotation": r["R"].tolist(),
                         "d_crystal_pm_per_V": r["d"].tolist(), "d_lab_pm_per_V": r["d_lab"].tolist()}
                        for r in cc.regions],
            "waves": [{"role": r, "wavelength_um": w, "modes": [mode_record(m) for m in lst]}
                      for r, w, lst in zip(roles, waves, lists)],
        },
    }
    out = results["chi2"]
    if which != "none":
        recs = cc.couplings(lists, waves, process, qpm, length, [sel] if None not in sel else None) \
            if which == "selected" else cc.couplings(lists, waves, process, qpm, length)
        cur = _strongest(recs, sel, process)
        out["couplings"] = recs if which == "all" else [cur]
        out["selected"] = list(cur["modes"])
        out["selected_coupling"] = cur
        if save:
            from .femfield import FEMField

            f = [FEMField.load(os.path.join(outdir, lst[m].data["fem_file"])) for lst, m in zip(lists, cur["modes"])]
            scale = kappa_scale(process, waves, process == "shg" and cur["modes"][0] == cur["modes"][1])
            maps = integrand_maps(*f, out["regions"], scale, complex(*cur["phase"]))
            cur["overlap_file"] = "fem_chi2_overlap.npz"
            np.savez_compressed(os.path.join(outdir, cur["overlap_file"]), **maps)
        if verbose:
            print(f"{process.upper()} {cur['modes']}: kappa = {cur['kappa_per_sqrtW_cm']:.5g} /(sqrt(W) cm), QPM period "
                  f"{cur['qpm_period_um']:.5g} um, eta (QPM) = {cur['eta_qpm_percent_per_W_cm2']:.5g} %/(W cm^2)")
    if branches is not None:
        out["branches"] = [{"id": i, "table": branch_table(b)} for i, b in enumerate(branches)]
        if which != "none":
            tabs = [out["branches"][lst[m].data["branch"]]["table"] for lst, m in zip(lists, cur["modes"])]
            try:
                out["phase_matching"] = tuning_curve(process, tabs, wls[0], waves[1] if process == "sfg" else waves[0],
                                                     cur["kappa_qpm_per_sqrtW_cm"], length, qpm.get("period_um"),
                                                     int(qpm.get("order") or 1))
            except ValueError as exc:
                out["warning"] = str(exc)
    results["elapsed_s"] = time.time() - t0
    res = _jsonable(results)
    if outdir and msh.comm.rank == 0:
        _write_csv(outdir, res["chi2"])
        with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return res


def _save_e_only(solver, md, path: str) -> None:
    """E of a sweep mode as a small FEM file (single precision, no H)."""
    from .femfield import export_fem

    s = solver.settings
    E, _ = solver.fields(md.u, md.beta, md.k0, physical=True)
    arr = export_fem(solver.mesh, solver.bundle.cell_tags, {"E": E},
                     s.degree if s.element_family == "N1curl" else s.degree + 1, continuous=False, kind="optical",
                     regions=solver.regions, meta={"mode": md.index, "wavelength_um": md.wavelength,
                                                   "neff": [md.neff.real, md.neff.imag]})
    for c in "xyz":
        arr["E" + c] = arr["E" + c].astype(np.complex64)
    np.savez_compressed(path, **arr)


def _write_csv(outdir: str, c: dict[str, Any]) -> None:
    recs = c.get("couplings")
    if recs:
        keys = ["kappa_per_sqrtW_cm", "eta_percent_per_W_cm2", "eta_qpm_percent_per_W_cm2", "delta_beta_per_um",
                "qpm_period_um", "effective_area_um2"]
        rows = [r["modes"] + [r[k] for k in keys] + [v for lb in D_LABELS for v in r["crystal_components"][lb]] for r in recs]
        head = [f"mode_{r}" for r in c["roles"]] + keys + [f"{lb}_{p}" for lb in D_LABELS for p in ("re", "im")]
        np.savetxt(os.path.join(outdir, "chi2_couplings.csv"), np.asarray(rows, float), delimiter=",", header=",".join(head),
                   comments="")
    if c.get("branches"):
        keys = [k for k in c["branches"][0]["table"] if k != "fem_file"]
        rows = [[b["id"]] + [np.nan if b["table"][k][i] is None else b["table"][k][i] for k in keys]
                for b in c["branches"] for i in range(len(b["table"]["wavelength_um"]))]
        np.savetxt(os.path.join(outdir, "chi2_dispersion.csv"), np.asarray(rows, float), delimiter=",",
                   header=",".join(["branch"] + keys), comments="")
