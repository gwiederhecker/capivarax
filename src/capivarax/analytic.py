r"""Exact modes of circularly symmetric multilayer guides (benchmarks for the FEM solver).

Layers are concentric: a core of radius ``r_1``, shells ``r_1 < r < r_2``, ..., and an unbounded
outer medium.  In layer ``j`` (index ``n_j``, transverse wavenumber
``kappa_j = sqrt(k0^2 n_j^2 - beta^2)``, principal branch) the longitudinal fields are

.. math::

    E_z = [A_j J_m(\kappa_j r) + B_j Y_m(\kappa_j r)] e^{i m\phi},\qquad
    Z_0 H_z = [C_j J_m(\kappa_j r) + D_j Y_m(\kappa_j r)] e^{i m\phi},

with ``Y`` dropped in the core and ``H^{(1)}_m`` (outgoing for ``exp(-i omega t)``) alone in the
outer medium.  With ``h = Z_0 H`` the azimuthal components are

.. math::

    E_\phi = \frac{i}{\kappa^2}\Big[\frac{i\beta m}{r} E_z - k_0 \partial_r h_z\Big],\qquad
    h_\phi = \frac{i}{\kappa^2}\Big[\frac{i\beta m}{r} h_z + k_0 n^2 \partial_r E_z\Big],

and ``E_z, h_z, E_phi, h_phi`` are continuous at every interface.  The resulting square system
gives a characteristic function of complex ``beta``; its zeros are found by Muller's method from a
starting guess.  A leaky mode (outer index below ``n_eff``, e.g. the core mode of an anti-resonant
capillary) has ``Im beta > 0`` and ``Im kappa_out < 0``: fields grow radially outside, as expected.

Valid for any azimuthal order ``m`` (hybrid modes); for ``m = 0`` TE and TM decouple and
:func:`multilayer_det` with ``family='TE'`` or ``'TM'`` uses the 2x2-per-interface subsystem.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp, yv, yvp

__all__ = ["multilayer_det", "find_mode", "capillary_guess", "capillary_modes"]


def _kappa(k0: float, n: complex, beta: complex) -> complex:
    return np.sqrt(complex(k0**2 * n**2 - beta**2))


def _basis(kind: str, m: int, kap: complex, r: float):
    """Value and radial derivative of a cylinder function of kind J, Y or H at radius r."""
    z = kap * r
    if kind == "J":
        return jv(m, z), kap * jvp(m, z)
    if kind == "Y":
        return yv(m, z), kap * yvp(m, z)
    return hankel1(m, z), kap * h1vp(m, z)


def _layer_kinds(j: int, nlay: int) -> list[str]:
    if j == 0:
        return ["J"]
    if j == nlay - 1:
        return ["H"]
    return ["J", "Y"]


def multilayer_det(beta: complex, k0: float, radii: Sequence[float], indices: Sequence[complex], m: int = 1,
                   family: str = "hybrid") -> complex:
    """Characteristic determinant (columns normalised) of the multilayer cylinder at ``beta``.

    ``radii`` are the ``N-1`` interface radii, ``indices`` the ``N`` layer indices (core first).
    ``family``: ``hybrid`` (any m), or ``TE`` / ``TM`` (m = 0 only).
    """
    radii = list(map(float, radii))
    n = list(map(complex, indices))
    nlay = len(n)
    assert len(radii) == nlay - 1
    kinds = [_layer_kinds(j, nlay) for j in range(nlay)]
    comps = {"hybrid": ("E", "H"), "TE": ("H",), "TM": ("E",)}[family]
    if family != "hybrid" and m != 0:
        raise ValueError("TE/TM families need m = 0")
    # unknown index map: (layer, comp, kind) -> column
    cols = {}
    for j in range(nlay):
        for c in comps:
            for k in kinds[j]:
                cols[(j, c, k)] = len(cols)
    nrow = (nlay - 1) * 2 * len(comps)
    A = np.zeros((nrow, len(cols)), complex)
    row = 0
    for i, r in enumerate(radii):
        for side, j in ((+1, i), (-1, i + 1)):
            kap = _kappa(k0, n[j], beta)
            for k in kinds[j]:
                f, df = _basis(k, m, kap, r)
                pre = 1j / kap**2
                if "E" in comps:
                    ce = cols[(j, "E", k)]
                    A[row + 0, ce] += side * f  # E_z
                    if family == "hybrid":
                        A[row + 2, ce] += side * pre * (1j * beta * m / r) * f  # E_phi from E_z
                        A[row + 3, ce] += side * pre * k0 * n[j] ** 2 * df  # h_phi from E_z
                    else:  # TM: E_z, h_phi
                        A[row + 1, ce] += side * pre * k0 * n[j] ** 2 * df
                if "H" in comps:
                    ch = cols[(j, "H", k)]
                    if family == "hybrid":
                        A[row + 1, ch] += side * f  # h_z
                        A[row + 2, ch] += side * pre * (-k0) * df  # E_phi from h_z
                        A[row + 3, ch] += side * pre * (1j * beta * m / r) * f  # h_phi from h_z
                    else:  # TE: h_z, E_phi
                        A[row + 0, ch] += side * f
                        A[row + 1, ch] += side * pre * (-k0) * df
        row += 2 * len(comps)
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    return complex(np.linalg.det(A))


def find_mode(neff_guess: complex, k0: float, radii, indices, m: int = 1, family: str = "hybrid",
              tol: float = 1e-14, max_it: int = 100) -> complex:
    """Complex effective index of the mode nearest ``neff_guess`` (Muller's method on the determinant)."""
    f = lambda ne: multilayer_det(ne * k0, k0, radii, indices, m, family)
    x0, x1, x2 = complex(neff_guess) * (1 - 2e-6), complex(neff_guess) * (1 + 2e-6), complex(neff_guess)
    f0, f1, f2 = f(x0), f(x1), f(x2)
    for _ in range(max_it):
        h1, h2 = x1 - x0, x2 - x1
        d1, d2 = (f1 - f0) / h1, (f2 - f1) / h2
        a = (d2 - d1) / (h2 + h1)
        b = a * h2 + d2
        disc = np.sqrt(b * b - 4 * f2 * a)
        den = b + disc if abs(b + disc) > abs(b - disc) else b - disc
        dx = -2 * f2 / den if den != 0 else 1e-8
        x0, x1, x2 = x1, x2, x2 + dx
        f0, f1, f2 = f1, f2, f(x2)
        if abs(dx) < tol * abs(x2):
            return x2
    raise RuntimeError(f"no convergence near n_eff = {neff_guess}")


#: zeros of J_{m-1} for the capillary core modes, keyed by mode label
_CORE_ZEROS = {"HE11": (1, 2.404825557695773), "TE01": (0, 3.831705970207512),
               "TM01": (0, 3.831705970207512), "HE21": (2, 3.831705970207512),
               "HE12": (1, 5.520078110286311), "EH11": (1, 5.135622301840683)}


def capillary_guess(label: str, k0: float, a: float, n_core: float = 1.0) -> complex:
    """Marcatili-Schmeltzer starting value n_eff ~ n_core - u^2 / (2 n_core k0^2 a^2)."""
    _, u = _CORE_ZEROS[label]
    return complex(n_core - u**2 / (2 * n_core * k0**2 * a**2))


def capillary_modes(wavelength: float, core_radius: float, wall: float, n_glass: complex,
                    n_core: float = 1.0, n_out: float = 1.0, labels=("HE11", "TE01", "TM01", "HE21")) -> dict:
    """Core modes of a single thin-walled ring (anti-resonant capillary) in a uniform medium.

    Returns ``{label: complex n_eff}`` and the loss in dB/m, computed from the exact multilayer
    determinant (air core, glass ring ``a < r < a + t``, unbounded outer medium).
    """
    k0 = 2 * np.pi / wavelength
    radii, idx = [core_radius, core_radius + wall], [n_core, n_glass, n_out]
    out = {}
    for lab in labels:
        m, _ = _CORE_ZEROS[lab]
        fam = "TE" if lab == "TE01" else "TM" if lab == "TM01" else "hybrid"
        ne = find_mode(capillary_guess(lab, k0, core_radius, n_core), k0, radii, idx, m, fam)
        out[lab] = {"neff": ne, "loss_dB_per_m": 20 * np.log10(np.e) * ne.imag * k0 * 1e6}
    return out
