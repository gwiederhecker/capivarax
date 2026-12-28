r"""Crystal physics of a single material: plane waves, slowness surfaces, rotated tensor components, dispersion.

Everything here is about a homogeneous medium (no waveguide) and needs only NumPy; the material-library tab of
the UI and scripts share it.  Tensors come from :mod:`capivarax.materials` in crystal axes and are turned to the
lab frame with the orientation matrix ``R`` (columns: crystal axes in lab coordinates,
:mod:`capivarax.rotations`).

Plane waves
-----------
* **Acoustic** (:func:`acoustic_waves`): Christoffel equation ``C_ijkl n_j n_l u_k = rho v^2 u_i``; three waves
  per direction ``n``, sorted from fastest to slowest.  Slowness is ``1/v``; the group (energy) velocity is
  ``V_j = C_ijkl u_i u_k n_l / (rho v)``, with ``V . n = v``.  The library has no piezoelectric constants, so
  velocities are those of the tabulated stiffness, without piezoelectric stiffening (it matters in strongly
  piezoelectric crystals such as LiNbO3, most for the shear waves that couple to the field).
* **Optical** (:func:`optical_waves`): for a non-magnetic medium, the two eigen-indices are ``1/sqrt`` of the
  eigenvalues of ``eps^-1`` restricted to the plane normal to ``n`` (eigenvectors: ``D``).  The optical slowness
  surface is ``k/k0 = n(direction)``.  The Hermitian part of ``eps`` is used (absorption is ignored).

In-plane rotation
-----------------
:func:`in_plane_components` gives the tensor components seen by a guide whose direction turns in a lab plane.
For the wafer plane (normal ``y``) the guide direction is ``z' = z cos(theta) + x sin(theta)`` and the
transverse axis ``x' = x cos(theta) - z sin(theta)``.  A ring about ``y`` has its radial direction along ``x'``
and its tangent along ``-z'`` at the azimuth ``theta`` measured from ``+x`` counter-clockwise seen
from ``+y``, so the same curves are the ``(r, phi, z)`` components around the ring
(``(x', y', z') -> (r, z, phi)``, the index permutation of :mod:`capivarax.components`; components with an odd
number of ``phi`` keep the sign of the solver's ``z'``).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .rotations import _VOIGT, axis_angle, bond_stress_matrix
from .materials.dispersion import Constant, DispersionModel, Tabulated

C0 = 299_792_458.0  # m/s

#: tensor properties: Material attribute, symbol, unit, factor from the stored value to the unit, long name
PROPERTIES: dict[str, dict[str, Any]] = {
    "eps": {"symbol": "ε", "unit": "", "scale": 1.0, "name": "relative permittivity"},
    "stiffness": {"symbol": "c", "unit": "GPa", "scale": 1e-9, "name": "stiffness"},
    "photoelastic": {"symbol": "p", "unit": "", "scale": 1.0, "name": "photoelastic (strain-optic)"},
    "viscosity": {"symbol": "η", "unit": "mPa·s", "scale": 1e3, "name": "acoustic viscosity"},
    "d_voigt": {"symbol": "d", "unit": "pm/V", "scale": 1.0, "name": "second-order nonlinearity, χ⁽²⁾/2"},
}

__all__ = ["PROPERTIES", "has_elastic", "available_properties", "crystal_tensor", "rotate_tensor", "lab_tensor", "guide_frame",
           "in_plane_components",
           "sphere_directions", "plane_directions", "acoustic_waves", "optical_waves", "optic_axes", "material_dispersion", "axis_models", "zero_dispersion"]


# ------------------------------------------------------------------------------------------- tensors
def has_elastic(mat) -> bool:
    """Density and a non-zero stiffness: the medium carries acoustic waves (as in :func:`capivarax.elastic.is_solid`)."""
    return bool(mat.density and mat.stiffness is not None and np.any(np.asarray(mat.stiffness)))


def available_properties(mat) -> list[str]:
    """The tensor properties this material has data for (keys of :data:`PROPERTIES`)."""
    return ["eps"] + [k for k in PROPERTIES if k != "eps" and getattr(mat, k, None) is not None
                       and np.any(np.asarray(getattr(mat, k)))]


def crystal_tensor(mat, prop: str, wl_um: float = 1.55) -> np.ndarray:
    """``eps`` (3x3, complex), a 6x6 Voigt tensor or the 3x6 ``d`` tensor in crystal axes, stored units."""
    if prop not in PROPERTIES:
        raise KeyError(f"unknown property {prop!r}; known: {list(PROPERTIES)}")
    if prop == "eps":
        return np.asarray(mat.eps_crystal(wl_um), complex)
    T = getattr(mat, prop)
    if T is None:
        raise ValueError(f"{mat.name}: no {PROPERTIES[prop]['name']} data")
    return np.asarray(T, float)


def rotate_tensor(T: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a 3x3 tensor, a 6x6 Voigt tensor of component type ``T_IJ = T_ijkl`` (stiffness, photoelastic,
    viscosity) or a 3x6 ``d_iJ = d_ijk`` tensor by the active rotation ``R``."""
    T, R = np.asarray(T), np.asarray(R, float)
    if T.shape == (3, 3):
        return R @ T @ R.T
    M = bond_stress_matrix(R)
    if T.shape == (6, 6):
        return M @ T @ M.T
    if T.shape == (3, 6):
        return R @ T @ M.T
    raise ValueError(f"cannot rotate a tensor of shape {T.shape}")


def lab_tensor(mat, prop: str, orientation: Any = None, wl_um: float = 1.55) -> np.ndarray:
    """The tensor in the lab (solver) frame for an orientation spec of the material."""
    return rotate_tensor(crystal_tensor(mat, prop, wl_um), mat.rotation(orientation))


def guide_frame(theta_deg: float, normal: str = "y") -> np.ndarray:
    """Axes ``x', y', z'`` (columns, lab coordinates) of a frame turned by ``theta`` about the lab axis ``normal``
    (right-hand rule: ``z -> x`` for ``y``, ``x -> y`` for ``z``, ``y -> z`` for ``x``)."""
    return axis_angle(normal, theta_deg)


def in_plane_components(mat, prop: str, theta_deg, orientation: Any = None, normal: str = "y",
                        wl_um: float = 1.55) -> np.ndarray:
    """Components in the turned frame of :func:`guide_frame` for every angle: ``(len(theta), 3|6, 3|6)``."""
    T = lab_tensor(mat, prop, orientation, wl_um)
    return np.array([rotate_tensor(T, guide_frame(float(t), normal).T) for t in np.atleast_1d(theta_deg)])


# ------------------------------------------------------------------------------------------- directions
def sphere_directions(n_polar: int = 61, n_azimuth: int = 121, azimuth_deg: tuple[float, float] = (0.0, 360.0)) -> np.ndarray:
    """Unit vectors ``(n_polar, n_azimuth, 3)``; the pole is lab ``y``, the azimuth runs from ``z`` to ``x``."""
    t = np.linspace(0.0, np.pi, n_polar)[:, None]
    a = np.radians(np.linspace(*azimuth_deg, n_azimuth))[None, :]
    return np.stack([np.sin(t) * np.sin(a), np.cos(t) * np.ones_like(a), np.sin(t) * np.cos(a)], axis=-1)


def plane_directions(theta_deg, normal: str = "y") -> np.ndarray:
    """Unit vectors in the lab plane with this normal; ``theta`` from ``z`` to ``x`` (``y``), ``x`` to ``y`` (``z``)
    or ``y`` to ``z`` (``x``)."""
    i = "xyz".index(normal)
    a, b = np.eye(3)[(i + 1) % 3], np.eye(3)[(i + 2) % 3]
    t = np.radians(np.atleast_1d(np.asarray(theta_deg, float)))[:, None]
    return np.cos(t) * a + np.sin(t) * b


# ------------------------------------------------------------------------------------------- plane waves
_V = np.zeros((3, 3), int)
for _I, (_i, _j) in enumerate(_VOIGT):
    _V[_i, _j] = _V[_j, _i] = _I


def acoustic_waves(C: np.ndarray, density: float, n: np.ndarray) -> dict[str, np.ndarray]:
    """The three bulk waves along unit vectors ``n`` (..., 3) for a 6x6 Voigt stiffness (Pa) and density (kg/m3).

    Returns ``v`` (..., 3) phase velocities in m/s from fastest to slowest, ``u`` (..., 3, 3) polarisations
    (wave, component), ``group`` (..., 3, 3) group velocity vectors, ``longitudinal`` ``|n.u|`` and
    ``power_angle_deg`` between group velocity and ``n``."""
    C = np.asarray(C, float)
    n = np.asarray(n, float)
    C4 = C[_V[:, :, None, None], _V[None, None, :, :]]  # C_ijkl
    G = np.einsum("ijkl,...j,...l->...ik", C4, n, n) / float(density)
    w, U = np.linalg.eigh(0.5 * (G + np.swapaxes(G, -1, -2)))
    if w.min() <= 0:
        raise ValueError("the stiffness is not positive definite: no real bulk waves for some directions")
    v = np.sqrt(w[..., ::-1])
    u = np.swapaxes(U[..., ::-1], -1, -2)
    V = np.einsum("ijkl,...mi,...mk,...l->...mj", C4, u, u, n) / (float(density) * v[..., None])
    cosine = np.clip(v / np.linalg.norm(V, axis=-1), -1, 1)
    return {"v": v, "u": u, "group": V, "longitudinal": np.abs(np.einsum("...mi,...i->...m", u, n)),
            "power_angle_deg": np.degrees(np.arccos(cosine))}


def optical_waves(eps: np.ndarray, n: np.ndarray) -> dict[str, np.ndarray]:
    """The two plane waves along unit vectors ``n`` (..., 3) in a non-magnetic medium of permittivity ``eps``.

    Returns ``index`` (..., 2), larger first (slow, fast); ``D`` and ``E`` (..., 2, 3) unit polarisations;
    ``ray`` (..., 2, 3) energy velocity over ``c`` (no material dispersion: ``ray . n = 1/index``) and
    ``walkoff_deg`` between the Poynting vector and ``n``."""
    eps = np.asarray(eps, complex)
    eps = 0.5 * (eps + eps.conj().T)
    if np.linalg.eigvalsh(eps).min() <= 0:
        raise ValueError("index surfaces need a positive permittivity (not a metal)")
    if np.abs(eps.imag).max() < 1e-14 * np.abs(eps).max():
        eps = eps.real
    eta = np.linalg.inv(eps)
    n = np.asarray(n, float)
    helper = np.where((np.abs(n[..., 2:3]) < 0.9), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    e1 = np.cross(helper, n)
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    B = np.stack([e1, np.cross(n, e1)], axis=-1)  # (..., 3, 2) basis of the plane normal to n
    w, P = np.linalg.eigh(np.einsum("...ia,ij,...jb->...ab", B, eta, B))  # ascending 1/n^2: slow wave first
    D = np.einsum("...ia,...am->...mi", B, P)
    E = np.einsum("ij,...mj->...mi", eta, D)
    index = 1.0 / np.sqrt(w)
    ED = np.einsum("...mi,...mi->...m", E, D.conj()).real
    # S ~ Re E x H*, H ~ n x D: S ~ Re[n (E.D*) - D* (E.n)]
    S = np.real(n[..., None, :] * ED[..., None] - D.conj() * np.einsum("...mi,...i->...m", E, n)[..., None])
    cosine = np.clip(np.einsum("...mi,...i->...m", S, n) / np.linalg.norm(S, axis=-1), -1, 1)
    ray = S / np.linalg.norm(S, axis=-1, keepdims=True) / (index * cosine)[..., None]
    return {"index": index, "D": D, "E": E / np.linalg.norm(E, axis=-1, keepdims=True), "ray": ray,
            "walkoff_deg": np.degrees(np.arccos(cosine))}


def optic_axes(eps: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Directions (rows) along which both waves have the same index: none (isotropic), one or two."""
    e = np.real(np.asarray(eps, complex))
    w, U = np.linalg.eigh(0.5 * (e + e.T))
    s = tol * abs(w).max()
    if w[2] - w[0] <= s:
        return np.zeros((0, 3))
    if w[1] - w[0] <= s:
        return U[:, 2][None, :]
    if w[2] - w[1] <= s:
        return U[:, 0][None, :]
    t = np.arctan(np.sqrt(w[2] / w[0] * (w[1] - w[0]) / (w[2] - w[1])))  # angle from the largest-index axis
    return np.array([np.cos(t) * U[:, 2] + s_ * np.sin(t) * U[:, 0] for s_ in (1, -1)])


# ------------------------------------------------------------------------------------------- dispersion
def axis_models(mat) -> dict[str, DispersionModel]:
    """The dispersion model of each independent principal axis (empty for a constant tensor)."""
    return dict(getattr(mat.optical, "models", {}) or {})


def _table_fit(m: Tabulated):
    """Smooth ``n(lambda)`` through tabulated data for derivatives: least squares of ``n^2`` in even powers
    of the wavelength (a Sellmeier/Laurent series).  Returns ``(function, rms residual in n)`` or ``None``
    when the table is too short or not described by it (absorption lines, noisy data)."""
    if len(m.wl) < 6:
        return None
    x0 = np.sqrt(m.wl[0] * m.wl[-1])
    best = None
    for lo, hi in ((-2, 1), (-3, 1), (-3, 2), (-4, 2)):
        pw = 2 * np.arange(lo, hi + 1)
        if len(m.wl) < len(pw) + 2:
            continue
        A = (m.wl[:, None] / x0) ** pw
        nrm = np.linalg.norm(A, axis=0)
        c = np.linalg.lstsq(A / nrm, m.n_re**2, rcond=None)[0] / nrm
        res = np.sqrt(np.clip(A @ c, 0, None)) - m.n_re
        rms = float(np.sqrt(np.sum(res**2) / (len(m.wl) - len(pw))))
        if best is None or rms < 0.8 * best[1]:
            best = (lambda w, c=c, pw=pw: np.sqrt((np.asarray(w, float)[..., None] / x0) ** pw @ c), rms)
    return best if best is not None and best[1] < 1e-3 * float(np.mean(m.n_re)) else None


def material_dispersion(model: DispersionModel, wl_um) -> dict[str, Any]:
    """Bulk dispersion of one index model on wavelengths ``wl_um``.

    ``n``, ``k``; ``group_index`` ``n - lambda dn/dlambda``; ``beta2_ps2_per_km``
    ``lambda^3/(2 pi c^2) d2n/dlambda2``; ``D_ps_per_nm_km`` ``-(lambda/c) d2n/dlambda2``.  Analytic models are
    differentiated numerically; tabulated ones through a smooth fit whose rms residual is ``fit_rms``
    (derivatives are NaN when the table cannot be fitted).  Values outside the model's range are NaN."""
    wl = np.atleast_1d(np.asarray(wl_um, float))
    r = model.wavelength_range
    ok = np.ones(wl.shape, bool) if r is None else (wl >= r[0] * (1 - 1e-12)) & (wl <= r[1] * (1 + 1e-12))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n = np.array([model.n(w) if o else np.nan for w, o in zip(wl, ok)], complex)
        out: dict[str, Any] = {"wavelength_um": wl, "n": n.real, "k": np.where(ok, n.imag, np.nan), "method": "constant",
                               "fit_rms": None}
        h = 2e-3 * wl
        if isinstance(model, Constant):
            d1 = d2 = np.zeros(wl.shape)
        elif isinstance(model, Tabulated):
            fit = _table_fit(model)
            out["method"] = "fit" if fit else "none"
            if fit is None:
                d1 = d2 = np.full(wl.shape, np.nan)
            else:
                f, out["fit_rms"] = fit
                a, b, c = f(wl - h), f(wl), f(wl + h)
                d1, d2 = (c - a) / (2 * h), (c - 2 * b + a) / h**2
        else:
            out["method"] = "formula"
            f = np.vectorize(lambda w: model.n(w).real, otypes=[float])
            a, b, c = f(wl - h), f(wl), f(wl + h)
            d1, d2 = (c - a) / (2 * h), (c - 2 * b + a) / h**2
    d1, d2 = np.where(ok, d1, np.nan), np.where(ok, d2, np.nan)
    out["group_index"] = out["n"] - wl * d1
    # lambda in um, n'' in 1/um^2: lambda^3 n'' = um -> 1e-6 m;  s^2/m -> ps^2/km: 1e27
    out["beta2_ps2_per_km"] = wl**3 * d2 * 1e-6 / (2 * np.pi * C0**2) * 1e27
    # (lambda/c) n'' = 1e6 s/m^2;  s/m^2 -> ps/(nm km): 1e6
    out["D_ps_per_nm_km"] = -wl * d2 / C0 * 1e6 * 1e6
    return out


def zero_dispersion(model: DispersionModel, points: int = 800) -> list[float]:
    """Zero-dispersion wavelengths (um) of the bulk material inside the model's range (analytic models only)."""
    r = model.wavelength_range
    if r is None or isinstance(model, (Constant, Tabulated)):
        return []
    wl = np.geomspace(r[0], r[1], points)
    D = material_dispersion(model, wl)["D_ps_per_nm_km"]
    i = np.flatnonzero(np.isfinite(D[:-1]) & np.isfinite(D[1:]) & (D[:-1] * D[1:] < 0))
    return [float(wl[j] - D[j] * (wl[j + 1] - wl[j]) / (D[j + 1] - D[j])) for j in i]
