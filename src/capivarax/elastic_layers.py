r"""Exact elastic modes of concentric cylindrical layers of transversely isotropic solids
(axis ``z``), free or radiating outer boundary: the anisotropic-rod and leaky-capillary
benchmarks of the elastic solver.

Each layer has a stiffness that is invariant under rotations about ``z`` (isotropic, or hexagonal
with the c-axis along ``z``: ``c11 = c22, c13 = c23, c44 = c55, c66 = (c11 - c12)/2``), density
``rho``, and fields ``~ exp(i(q z - Omega t))``.  A plane wave with transverse wavenumber ``beta``
and axial ``q`` splits, in such a medium, into a shear-horizontal wave (``rho Omega^2 = c66 beta^2 +
c44 q^2``) and two sagittal waves (quasi-longitudinal / quasi-shear), whose ``B = beta^2`` solve

.. math::

    (c_{11} B + c_{44} q^2 - \rho\Omega^2)(c_{44} B + c_{33} q^2 - \rho\Omega^2)
      - (c_{13} + c_{44})^2 q^2 B = 0 .

Superposing plane waves of the same ``B`` over all transverse directions with weight
``exp(i n phi)`` gives the cylindrical partial waves (Mirsky, JASA 36, 41 (1964))

* sagittal: ``u_t = c grad_t psi``, ``u_z = d psi``, ``psi = Z_n(beta r) e^{i n theta}``, with
  ``(c, d) = (-i (c13 + c44) q, -(c11 B + c44 q^2 - rho Omega^2))`` (the Christoffel null vector,
  even in ``beta``);
* shear-horizontal: ``u_t = z x grad_t chi``, ``u_z = 0``, ``chi = Z_n(beta_SH r) e^{i n theta}``,

``Z_n`` = ``J_n`` (regular at the axis), ``J_n`` and ``Y_n`` (annular layers) or ``H_n^(1)``
(outgoing, unbounded outer layer).  Displacement and traction ``sigma . r_hat`` are evaluated at
``theta = 0`` (``r_hat = x``), where the Cartesian Hessian of ``f(r) e^{i n theta}`` is
``f_xx = f''``, ``f_xy = i n (f'/r - f/r^2)``, ``f_yy = f'/r - n^2 f/r^2``; stress is ``C S`` with
the Cartesian Voigt stiffness (invariant under the rotation to any other ``theta``).  Continuity of
``u`` and of the traction at every interface plus a free outer surface (or radiation into the
unbounded outer layer) gives a square system whose determinant vanishes at the modes.

Leaky modes (outer layer radiating): fixed real ``q``, complex ``Omega`` with ``Im Omega < 0``
(temporal decay, the same choice as the PML solver).  For the outgoing Hankel wave the branch of
``beta`` is ``Re beta > 0`` for a radiating partial wave (``Re B > 0``: improper, growing with
``r`` as leaky modes must) and ``Im beta > 0`` for an evanescent one (``Re B < 0``).

Units: SI inside (``r`` m, ``q`` 1/m, ``Omega`` rad/s, ``C`` Pa, ``rho`` kg/m^3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp, yv, yvp

__all__ = ["Layer", "transversely_isotropic", "layered_matrix", "layered_det", "find_mode", "bulk_velocities_z"]


@dataclass
class Layer:
    """A cylindrical layer ``r_in < r < r_out`` (``r_out = None``: unbounded, radiating)."""

    C: np.ndarray  # 6x6 Voigt stiffness (Pa), transversely isotropic about z
    rho: float
    r_out: float | None


def transversely_isotropic(C, tol: float = 1e-6) -> bool:
    C = np.asarray(C, float)
    s = np.abs(C).max()
    ok = [abs(C[0, 0] - C[1, 1]), abs(C[0, 2] - C[1, 2]), abs(C[3, 3] - C[4, 4]),
          abs(C[5, 5] - 0.5 * (C[0, 0] - C[0, 1]))]
    mask = np.ones((6, 6), bool)
    for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (3, 3), (4, 4), (5, 5)]:
        mask[i, j] = False
    return max(ok) <= tol * s and np.abs(C[mask]).max() <= tol * s


def bulk_velocities_z(C, rho):
    """(v_shear, v_long) along z: sqrt(c44/rho), sqrt(c33/rho)."""
    C = np.asarray(C, float)
    return float(np.sqrt(C[3, 3] / rho)), float(np.sqrt(C[2, 2] / rho))


def _sagittal_B(C, rho, omega, q):
    a1, a0 = C[0, 0], C[4, 4] * q * q
    b1, b0 = C[4, 4], C[2, 2] * q * q
    g = C[0, 2] + C[4, 4]
    w = rho * omega * omega
    # (a1 B + a0 - w)(b1 B + b0 - w) - g^2 q^2 B = 0
    A = a1 * b1
    Bc = a1 * (b0 - w) + b1 * (a0 - w) - g * g * q * q
    Cc = (a0 - w) * (b0 - w)
    disc = np.sqrt(complex(Bc * Bc - 4 * A * Cc))
    r1, r2 = (-Bc + disc) / (2 * A), (-Bc - disc) / (2 * A)
    # order: larger Re B first (slower, quasi-shear) then quasi-longitudinal, stable labelling
    return sorted([complex(r1), complex(r2)], key=lambda z: -z.real)


def _beta(B: complex, kind: str) -> complex:
    B = complex(B)
    if kind == "H":
        return np.sqrt(B) if B.real > 0 else 1j * np.sqrt(-B)
    return np.sqrt(B)


def _radial(kind: str, n: int, beta: complex, r: float):
    x = beta * r
    if kind == "J":
        Z, Zp = jv(n, x), jvp(n, x)
    elif kind == "Y":
        Z, Zp = yv(n, x), yvp(n, x)
    else:
        Z, Zp = hankel1(n, x), h1vp(n, x)
    Zpp = -Zp / x - (1 - n * n / (x * x)) * Z
    return Z, beta * Zp, beta * beta * Zpp


def _hessian(n, f, fp, fpp, r):
    return (f, fp, 1j * n * f / r, fpp, 1j * n * (fp / r - f / r**2), fp / r - n * n * f / r**2)


def partial_wave(C, rho, omega, q, n, branch: int, kind: str, r: float) -> np.ndarray:
    """``[u_x, u_y, u_z, t_x, t_y, t_z]`` at ``(r, theta=0)`` of one partial wave.

    ``branch`` 0, 1: sagittal (quasi-shear, quasi-longitudinal), 2: shear-horizontal.
    """
    C = np.asarray(C, float)
    w = rho * omega * omega
    if branch < 2:
        B = _sagittal_B(C, rho, omega, q)[branch]
        c = -1j * (C[0, 2] + C[4, 4]) * q
        d = -(C[0, 0] * B + C[4, 4] * q * q - w)
    else:
        B = (w - C[3, 3] * q * q) / C[5, 5]
    beta = _beta(B, kind)
    f, fp, fpp = _radial(kind, n, beta, r)
    p, px, py, pxx, pxy, pyy = _hessian(n, f, fp, fpp, r)
    iq = 1j * q
    if branch < 2:
        u = np.array([c * px, c * py, d * p])
        G = np.array([[c * pxx, c * pxy, iq * c * px],
                      [c * pxy, c * pyy, iq * c * py],
                      [d * px, d * py, iq * d * p]])
    else:
        u = np.array([-py, px, 0.0 * p])
        G = np.array([[-pxy, -pyy, -iq * py],
                      [pxx, pxy, iq * px],
                      [0 * p, 0 * p, 0 * p]])
    S = np.array([G[0, 0], G[1, 1], G[2, 2], G[1, 2] + G[2, 1], G[0, 2] + G[2, 0], G[0, 1] + G[1, 0]])
    T = C @ S
    return np.concatenate([u, [T[0], T[5], T[4]]])


def layered_matrix(omega: complex, q: float, n: int, layers: list[Layer], scale=None) -> np.ndarray:
    """Square boundary-condition matrix; ``layers[0]`` contains the axis, the last layer either
    ends at a free surface (``r_out`` given) or is unbounded (``r_out = None``, outgoing)."""
    for L in layers:
        if not transversely_isotropic(L.C):
            raise ValueError("layer stiffness is not transversely isotropic about z "
                             "(need c11=c22, c13=c23, c44=c55, c66=(c11-c12)/2, no other couplings)")
    kinds = []
    for i, L in enumerate(layers):
        if i == 0:
            kinds.append(("J",))
        elif L.r_out is None:
            kinds.append(("H",))
        else:
            kinds.append(("J", "Y"))
    cols = [(i, b, k) for i, L in enumerate(layers) for k in kinds[i] for b in range(3)]
    col_index = {c: j for j, c in enumerate(cols)}
    rows = []
    cref = max(float(np.abs(L.C).max()) for L in layers)
    rref = max(L.r_out for L in layers if L.r_out is not None)
    tscale = rref / cref  # traction rows ~ displacement rows

    def block(i, r):
        out = np.zeros((6, len(cols)), complex)
        L = layers[i]
        for k in kinds[i]:
            for b in range(3):
                out[:, col_index[(i, b, k)]] = partial_wave(L.C, L.rho, omega, q, n, b, k, r)
        out[3:] *= tscale
        return out

    for i in range(len(layers) - 1):
        r = layers[i].r_out
        rows.append(block(i, r) - block(i + 1, r))
    last = layers[-1]
    if last.r_out is not None:
        rows.append(block(len(layers) - 1, last.r_out)[3:])
    M = np.vstack(rows)
    if M.shape[0] != M.shape[1]:
        raise RuntimeError(f"non-square system {M.shape}")
    if scale is not None:
        M = M * scale[None, :]
    return M


def layered_det(omega, q, n, layers, scale=None) -> complex:
    return complex(np.linalg.det(layered_matrix(omega, q, n, layers, scale)))


def find_mode(omega_guess: complex, q: float, n: int, layers: list[Layer], tol: float = 1e-13,
              max_it: int = 100, step: float = 1e-5) -> complex:
    """Polish a root of the characteristic determinant near ``omega_guess`` (complex secant;
    columns scaled once at the guess so the function stays analytic)."""
    M0 = layered_matrix(omega_guess, q, n, layers)
    scale = 1.0 / np.maximum(np.abs(M0).max(axis=0), 1e-300)

    def f(w):
        return layered_det(w, q, n, layers, scale)

    w0, w1 = complex(omega_guess), complex(omega_guess) * (1 + step)
    f0, f1 = f(w0), f(w1)
    for _ in range(max_it):
        if f1 == f0:
            break
        w2 = w1 - f1 * (w1 - w0) / (f1 - f0)
        w0, f0 = w1, f1
        w1, f1 = w2, f(w2)
        if abs(w1 - w0) < tol * abs(w1):
            return w1
    raise RuntimeError(f"no convergence near {omega_guess}")
