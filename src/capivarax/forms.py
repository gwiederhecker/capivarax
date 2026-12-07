r"""UFL forms for the vector waveguide eigenproblem.

Unknowns ``u = (e_t, e_z)`` with ``e_t`` in H(curl) (Nedelec) and ``e_z`` in
H^1 (Lagrange); the physical field is ``E = (e_t, e_z) exp(i beta z)``
*without* rescaling ``e_z``, so a full tensor ``eps`` (including the
``eps_tz`` blocks that rotations and twist produce) enters only the mass form.

With ``nabla = (d_x, d_y, i beta)``::

    curl E = P(u) + i beta Q(u)
    P(u) = (d_y e_z, -d_x e_z, d_x e_y - d_y e_x),    Q(u) = (-e_y, e_x, 0)

and the weak form of ``curl(mu^-1 curl E) - k0^2 eps E = 0`` is::

    T(beta, k0) = K0 + beta K1 + beta^2 K2 - k0^2 M
    K0 = (nu P u, P v)
    K1 = i (nu Q u, P v) - i (nu P u, Q v)
    K2 = (nu Q u, Q v)
    M  = (eps E(u), E(v))

with ``nu = mu^-1`` and ``(a, b) = int a . conj(b)``.  For real ``beta`` and
Hermitian ``eps, mu`` every block is Hermitian, which gives the fixed-beta
generalised Hermitian problem in ``k0^2``; at fixed ``k0`` the same blocks
form the quadratic eigenproblem in ``beta`` (complex symmetric continuation
for lossy media and, later, PML).
"""

from __future__ import annotations

from dataclasses import dataclass

import ufl

__all__ = ["WaveguideForms", "build_forms", "field_vector", "curl_parts"]


def field_vector(et, ez):
    return ufl.as_vector((et[0], et[1], ez))


def curl_parts(et, ez):
    P = ufl.as_vector((ez.dx(1), -ez.dx(0), et[1].dx(0) - et[0].dx(1)))
    Q = ufl.as_vector((-et[1], et[0], 0))
    return P, Q


@dataclass
class WaveguideForms:
    K0: ufl.Form
    K1: ufl.Form
    K2: ufl.Form
    M: ufl.Form


def build_forms(V, eps, nu, dx=None) -> WaveguideForms:
    """Return the UFL blocks for mixed space ``V`` and tensor coefficients ``eps``, ``nu = mu^-1``."""
    dx = dx or ufl.dx
    et, ez = ufl.TrialFunctions(V)
    vt, vz = ufl.TestFunctions(V)
    Pu, Qu = curl_parts(et, ez)
    Pv, Qv = curl_parts(vt, vz)
    Eu, Ev = field_vector(et, ez), field_vector(vt, vz)
    K0 = ufl.inner(nu * Pu, Pv) * dx
    K1 = (ufl.inner(1j * (nu * Qu), Pv) + ufl.inner(nu * Pu, 1j * Qv)) * dx
    K2 = ufl.inner(nu * Qu, Qv) * dx
    M = ufl.inner(eps * Eu, Ev) * dx
    return WaveguideForms(K0, K1, K2, M)
