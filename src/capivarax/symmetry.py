"""Mirror-symmetry reduction of the computational domain.

``geometry.symmetry`` asks for only half or a quarter of a mirror-symmetric cross-section to be
meshed, with a PEC or PMC wall on each symmetry plane (rectangular domain: cut in half/quarter;
circular domain: the disk is clipped to a half or quarter disk)::

    geometry:
      domain: {shape: rectangle, center: [0, 0], width: 6, height: 5, material: SiO2}
      symmetry: {x: pec}            # plane x = x_c (the domain centre); keeps x >= x_c
      # symmetry: {x: pec, y: pmc}  # also the plane y = y_c; keeps the quadrant x >= x_c, y >= y_c

The wall type selects the mode family.  On the plane normal to ``x``:

* ``pec`` (tangential E = 0): ``E_x`` even, ``E_y, E_z`` odd; ``H_x`` odd, ``H_y, H_z`` even;
* ``pmc`` (tangential H = 0): ``E_x`` odd, ``E_y, E_z`` even; ``H_x`` even, ``H_y, H_z`` odd;

and likewise with x and y exchanged for the plane normal to ``y``.  So for a guide symmetric in x
the quasi-TE fundamental (E_x dominant and even) needs ``x: pec`` and the quasi-TM fundamental
``x: pmc``.

Requirements, which are the user's responsibility except where noted: the geometry is mirror
symmetric about the plane, and every permittivity/permeability tensor is invariant under the
mirror, i.e. ``eps_xy = eps_xz = 0`` for an x plane and ``eps_xy = eps_yz = 0`` for a y plane
(checked by the runner).  Fields are normalised to unit power on the *reduced* domain; the
runner rescales the effective area and the nonlinear coefficient to the full guide.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

__all__ = ["apply_symmetry", "check_tensors", "PARITY", "parity", "unfold"]

_SIDE = {"x": "left", "y": "bottom"}

#: parity of each field component under the mirror, per plane normal and wall type
PARITY = {
    ("x", "pec"): {"Ex": +1, "Ey": -1, "Ez": -1, "Hx": -1, "Hy": +1, "Hz": +1},
    ("x", "pmc"): {"Ex": -1, "Ey": +1, "Ez": +1, "Hx": +1, "Hy": -1, "Hz": -1},
    ("y", "pec"): {"Ex": -1, "Ey": +1, "Ez": -1, "Hx": +1, "Hy": -1, "Hz": +1},
    ("y", "pmc"): {"Ex": +1, "Ey": -1, "Ez": +1, "Hx": -1, "Hy": +1, "Hz": -1},
}


def parity(axis: str, kind: str, frame: str = "cartesian") -> dict[str, int]:
    """Mirror parity of each field component; in the cylindrical frame (components ``Er, Ephi, Ez``,
    ``Hr, Hphi, Hz``, :mod:`capivarax.components`) the solver's x, z, y components respectively."""
    par = PARITY[(axis, kind)]
    if frame != "cylindrical":
        return dict(par)
    out = {}
    for f in "EH":
        for lab, src in (("r", "x"), ("phi", "z"), ("z", "y")):
            out[f + lab] = par[f + src]
    return out


def apply_symmetry(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return ``(cfg_reduced, info)``: the input with the domain cut and the wall conditions set.

    ``info`` is ``None`` when no symmetry is requested, otherwise
    ``{"planes": {"x": "pec", ...}, "center": [xc, yc], "factor": 2 or 4}``.
    The returned input has no ``geometry.symmetry`` key, so applying twice is harmless.
    """
    sym = (cfg.get("geometry") or {}).get("symmetry")
    if not sym:
        return cfg, None
    planes = {str(k).lower(): str(v).lower() for k, v in sym.items() if v}
    bad = [k for k in planes if k not in ("x", "y")] + [v for v in planes.values() if v not in ("pec", "pmc")]
    if bad:
        raise ValueError(f"geometry.symmetry: use {{x: pec|pmc, y: pec|pmc}}, got {sym}")
    if not planes:
        return cfg, None
    from .transforms import twist_rate

    if twist_rate((cfg.get("geometry") or {}).get("twist")) != 0.0:
        raise ValueError("geometry.symmetry cannot be combined with geometry.twist: a twisted guide is "
                         "chiral and has no mirror planes; solve the full cross-section")
    coords = (cfg.get("geometry") or {}).get("coordinates")
    system = coords if isinstance(coords, str) else (coords or {}).get("system", "cartesian")
    if str(system).lower() == "cylindrical" and "x" in planes:
        raise ValueError("geometry.symmetry: in cylindrical coordinates x is the radius; only the axial "
                         "mirror plane y is allowed")
    out = copy.deepcopy(cfg)
    g = out["geometry"]
    g.pop("symmetry", None)
    dom = g["domain"]
    if dom.get("shape") not in ("rectangle", "circle"):
        raise ValueError("geometry.symmetry needs a rectangular or circular domain")
    c = [float(v) for v in dom.get("center", [0.0, 0.0])]
    if dom["shape"] == "circle":
        # keep the disk, clip it to the half or quadrant x >= x_c, y >= y_c
        R = float(dom["radius"])
        w = h = 2 * R
        g["clip"] = [c[0] if "x" in planes else c[0] - R, c[1] if "y" in planes else c[1] - R, c[0] + R, c[1] + R]
    else:
        w, h = float(dom["width"]), float(dom["height"])
        new_c = list(c)
        if "x" in planes:
            new_c[0], w = c[0] + w / 4, w / 2
        if "y" in planes:
            new_c[1], h = c[1] + h / 4, h / 2
        dom["center"], dom["width"], dom["height"] = new_c, w, h
    if g.get("pml") and str(g["pml"].get("shape", "rectangular")).lower() == "circular":
        # keep the annulus of the full domain: centre and inner radius from the uncut domain
        pml = dict(g["pml"])
        pml.setdefault("center", c)
        if pml.get("inner_radius") is None:
            d0 = cfg["geometry"]["domain"]
            half = float(d0["radius"]) if d0.get("shape") == "circle" else min(float(d0["width"]), float(d0["height"])) / 2
            pml["inner_radius"] = half - float(pml["thickness"])
        g["pml"] = pml
    elif g.get("pml"):  # no absorbing layer on a symmetry plane
        pml = dict(g["pml"])
        sides = [sd for sd in pml.get("sides", ["left", "right", "bottom", "top"])
                 if sd not in [_SIDE[a] for a in planes]]
        pml["sides"] = sides
        g["pml"] = pml
    s = out.setdefault("solver", {}) or {}
    out["solver"] = s
    b = s.get("boundary", "pec")
    b = {"default": b} if isinstance(b, str) else dict(b)
    for axis, kind in planes.items():
        b[_SIDE[axis]] = kind
    s["boundary"] = b
    return out, {"planes": planes, "center": c, "factor": 2 ** len(planes)}


def check_tensors(planes: dict[str, str], tensors: dict[str, np.ndarray], tol: float = 1e-9) -> None:
    """Raise if a region tensor is not invariant under the requested mirrors."""
    idx = {"x": [(0, 1), (0, 2)], "y": [(0, 1), (1, 2)]}
    for name, T in tensors.items():
        T = np.asarray(T)
        scale = max(np.abs(T).max(), 1.0)
        for axis in planes:
            for i, j in idx[axis]:
                if max(abs(T[i, j]), abs(T[j, i])) > tol * scale:
                    raise ValueError(
                        f"geometry.symmetry {axis}: region {name!r} has a tensor component "
                        f"{'xyz'[i]}{'xyz'[j]} = {T[i, j]:.3g}, which the mirror normal to {axis} does not "
                        "preserve; solve the full domain for this orientation")


def unfold(fields: dict[str, np.ndarray], info: dict[str, Any]) -> dict[str, np.ndarray]:
    """Mirror sampled fields (as written by the runner) back onto the full cross-section.

    The amplitudes are those of the reduced-domain normalisation (unit power on the computed part).
    """
    out = dict(fields)
    from .components import frame_of

    frame = frame_of(out)
    xc, yc = info["center"]
    for axis, kind in info["planes"].items():
        par = parity(axis, kind, frame)
        comps = [k for k in par if k in out]
        if axis == "x":
            x = out["x"]
            skip = 1 if abs(x[0] - xc) < 1e-9 * max(abs(x[-1] - x[0]), 1.0) else 0
            out["x"] = np.concatenate([(2 * xc - x)[::-1][: len(x) - skip], x])
            for k in comps:
                out[k] = np.concatenate([par[k] * out[k][:, ::-1][:, : len(x) - skip], out[k]], axis=1)
            if "region_tag" in out:
                t = out["region_tag"]
                out["region_tag"] = np.concatenate([t[:, ::-1][:, : len(x) - skip], t], axis=1)
        else:
            y = out["y"]
            skip = 1 if abs(y[0] - yc) < 1e-9 * max(abs(y[-1] - y[0]), 1.0) else 0
            out["y"] = np.concatenate([(2 * yc - y)[::-1][: len(y) - skip], y])
            for k in comps:
                out[k] = np.concatenate([par[k] * out[k][::-1, :][: len(y) - skip, :], out[k]], axis=0)
            if "region_tag" in out:
                t = out["region_tag"]
                out["region_tag"] = np.concatenate([t[::-1, :][: len(y) - skip, :], t], axis=0)
        if "mesh_tri" in out:  # the triangulation copy: mirror the points and append
            j = 0 if axis == "x" else 1
            c0 = xc if axis == "x" else yc
            key = "mesh_x" if axis == "x" else "mesh_y"
            other = "mesh_y" if axis == "x" else "mesh_x"
            n = len(out[key])
            out[key] = np.concatenate([out[key], 2 * c0 - out[key]])
            out[other] = np.concatenate([out[other], out[other]])
            out["mesh_tri"] = np.concatenate([out["mesh_tri"], out["mesh_tri"][:, ::-1] + n])
            out["mesh_tag"] = np.concatenate([out["mesh_tag"], out["mesh_tag"]])
            for k in comps:
                if "mesh_" + k in out:
                    out["mesh_" + k] = np.concatenate([out["mesh_" + k], par[k] * out["mesh_" + k]])
            for k in ("mesh_edges", "mesh_void"):
                if k in out and len(out[k]):
                    m = np.array(out[k], float)
                    m[..., j] = 2 * c0 - m[..., j]
                    both = np.concatenate([out[k], m])
                    if k == "mesh_edges":  # the symmetry wall is not a boundary of the full section
                        span = np.ptp(both[..., j]) or 1.0
                        both = both[~np.all(np.abs(both[..., j] - c0) < 1e-9 * span, axis=1)]
                    out[k] = both
    return out
