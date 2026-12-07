"""Importers for external material databases.

* refractiveindex.info YAML files (CC0 database by M. Polyanskiy,
  https://github.com/polyanskiy/refractiveindex.info-database).  Formula 1-6,
  ``tabulated n``, ``tabulated k`` and ``tabulated nk`` data are supported.

* NumBAT material JSON files (``NumBATMaterial-fmt-2.0``), both the copies
  bundled in ``data/numbat`` (GPL-3, see NOTICE.md) and any user file or
  directory; and an exporter back to that format for upstream contributions.  NumBAT stores a
  single (non-dispersive) optical index per file, so imported materials get a
  constant index; elastic/photoelastic/viscosity tensors and named
  orientations (``orientation_<label>`` axis-angle codes) are kept.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import yaml

from .dispersion import Constant, DispersionModel, Formula, Tabulated
from .material import Material, OpticalModel, voigt_from_components

__all__ = ["load_rii_file", "load_numbat_json", "numbat_to_material", "material_to_numbat"]


def load_rii_file(path: str, base_dir: str | None = None) -> DispersionModel:
    """Read one refractiveindex.info data file into a dispersion model."""
    if base_dir and not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    ref = str(doc.get("REFERENCES", "")).strip() or None
    formula: Formula | None = None
    n_tab = k_tab = None
    for block in doc["DATA"]:
        typ = block["type"].strip()
        if typ.startswith("formula"):
            num = int(typ.split()[1])
            coeffs = [float(c) for c in str(block["coefficients"]).split()]
            rng = tuple(float(x) for x in str(block["wavelength_range"]).split())
            formula = Formula(num, coeffs, rng, ref)  # type: ignore[arg-type]
        elif typ.startswith("tabulated"):
            arr = np.loadtxt(str(block["data"]).splitlines(), ndmin=2)
            kind = typ.split()[1]
            if kind == "nk":
                n_tab, k_tab = arr[:, [0, 1]], arr[:, [0, 2]]
            elif kind == "n":
                n_tab = arr
            elif kind == "k":
                k_tab = arr
    if formula is not None:
        if k_tab is not None:  # formula for n plus tabulated absorption
            return _FormulaWithK(formula, k_tab)
        return formula
    if n_tab is None:
        raise ValueError(f"{path}: no refractive-index data")
    k = np.interp(n_tab[:, 0], k_tab[:, 0], k_tab[:, 1]) if k_tab is not None else None
    return Tabulated(n_tab[:, 0], n_tab[:, 1], k, reference=ref)


class _FormulaWithK(DispersionModel):
    def __init__(self, formula: Formula, k_tab: np.ndarray):
        self.formula, self.k_tab = formula, k_tab
        self.wavelength_range = formula.wavelength_range
        self.reference = formula.reference

    def n(self, wl_um: float) -> complex:
        return complex(self.formula.n(wl_um).real, np.interp(wl_um, self.k_tab[:, 0], self.k_tab[:, 1]))

    def to_dict(self) -> dict[str, Any]:
        d = self.formula.to_dict()
        d["k_tabulated"] = self.k_tab.tolist()
        return d


_COMMENT = re.compile(r"//[^\n]*")


def load_numbat_json(path: str) -> dict[str, Any]:
    """Parse a NumBAT JSON file (which allows ``//`` comments)."""
    with open(path, encoding="utf-8") as fh:
        txt = fh.read()
    lines = []
    for line in txt.splitlines():
        # strip // comments that are not inside a string (NumBAT files do not put // in strings
        # except in URLs like http://, which we protect)
        protected = line.replace("://", "\x00")
        protected = _COMMENT.sub("", protected)
        lines.append(protected.replace("\x00", "://"))
    clean = "\n".join(lines)
    clean = re.sub(r",\s*([}\]])", r"\1", clean)  # trailing commas
    return json.loads(clean)


_NB_CLASS = {"isotropic": "isotropic", "cubic": "cubic", "trigonal": "trigonal_3m", "hexagonal": "hexagonal"}


def numbat_to_material(d: dict[str, Any], name: str | None = None, source: str | None = None) -> Material:
    name = name or d.get("material_name", "numbat_material")
    if "eps_xx_r" in d:
        T = np.zeros((3, 3), complex)
        for i, a in enumerate("xyz"):
            for j, b in enumerate("xyz"):
                key = f"eps_{a}{b}" if f"eps_{a}{b}_r" in d else f"eps_{b}{a}"
                T[i, j] = complex(float(d.get(key + "_r", 0.0)), float(d.get(key + "_i", 0.0)))
        optical = OpticalModel("tensor", eps_tensor=T)
    else:
        optical = OpticalModel("isotropic", {"n": Constant(float(d["Re_n"]), float(d.get("Im_n", 0.0)))})
    cls_ = _NB_CLASS.get(str(d.get("crystal_class", "")).lower())

    def comps(prefix: str) -> dict[str, float]:
        out = {}
        for k, v in d.items():
            m = re.fullmatch(prefix + r"_(\d)(\d)", k)
            if m and v is not None:
                out[f"x{m.group(1)}{m.group(2)}"] = float(v)
        return out

    def voigt(prefix: str, symmetric: bool):
        c = comps(prefix)
        return voigt_from_components(c, cls_, symmetric=symmetric) if c else None

    orients = {}
    for k, v in d.items():
        if k.startswith("orientation_"):
            orients[k[len("orientation_"):]] = {"numbat": v}
    refs = [x for x in (d.get("author"), d.get("date"), d.get("doi")) if x]
    return Material(
        name=name,
        optical=optical,
        description=f"Imported from NumBAT ({d.get('chemical', '')}); fixed-wavelength index",
        crystal_class=cls_ or d.get("crystal_class"),
        references=[", ".join(str(r) for r in refs)] if refs else [],
        orientations=orients,
        density=float(d["s"]) if d.get("s") is not None else None,
        stiffness=voigt("c", True),
        photoelastic=voigt("p", False),
        viscosity=voigt("eta", True),
        source=source,
    )


_VOIGT_KEYS = [(i, j) for i in range(6) for j in range(6)]


def material_to_numbat(m: Material, wavelength_um: float, author: str = "", date: str = "",
                       institution: str = "", doi: str = "") -> dict[str, Any]:
    """Export ``m`` as a NumBAT ``NumBATMaterial-fmt-2.0`` dict, evaluated at ``wavelength_um``.

    NumBAT stores one optical index per file: isotropic materials give ``Re_n``/``Im_n``;
    anisotropic ones additionally give the full ``eps_ij_r``/``eps_ij_i`` tensor (crystal frame),
    with ``Re_n`` set to the root of the mean of its diagonal.  Voigt tensors are written
    component by component (all non-zero entries).  Named orientations are exported only when
    they reduce to a single axis-angle rotation.
    """
    from .. import rotations

    eps = m.eps_crystal(wavelength_um)
    n_avg = complex(np.sqrt(np.trace(eps) / 3))
    d: dict[str, Any] = {
        "format": "NumBATMaterial-fmt-2.0",
        "material_name": m.name,
        "chemical": m.description or m.name,
        "author": author, "date": date, "institution": institution,
        "doi": doi or "; ".join(m.references),
        "Re_n": float(n_avg.real), "Im_n": float(n_avg.imag),
        "comment_wavelength_um": wavelength_um,
    }
    if not np.allclose(eps, eps[0, 0] * np.eye(3)):
        for i, a in enumerate("xyz"):
            for j, b in enumerate("xyz"):
                if j >= i and abs(eps[i, j]) > 0:
                    d[f"eps_{a}{b}_r"] = float(eps[i, j].real)
                    d[f"eps_{a}{b}_i"] = float(eps[i, j].imag)
    if m.density is not None:
        d["s"] = m.density
    inv_class = {v: k for k, v in _NB_CLASS.items()}
    cls_ = inv_class.get(str(m.crystal_class or "").lower())
    d["crystal_class"] = (cls_ or "general").capitalize()
    for key, T in (("c", m.stiffness), ("p", m.photoelastic), ("eta", m.viscosity)):
        if T is None:
            continue
        for i, j in _VOIGT_KEYS:
            if (key != "p" and j < i) or T[i, j] == 0:
                continue
            d[f"{key}_{i + 1}{j + 1}"] = float(T[i, j])
    for label, spec in (m.orientations or {}).items():
        R = rotations.orientation_matrix(spec, named=m.orientations)
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        if np.isclose(ang, 0):
            d[f"orientation_{label}"] = "ident"
            continue
        if np.isclose(ang, 180):
            ax = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, None))
            k = int(np.argmax(ax))
            ax = (R[:, k] + np.eye(3)[:, k]) / (2 * ax[k])
        else:
            ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            ax /= np.linalg.norm(ax)
        d[f"orientation_{label}"] = ",".join(f"{v:.12g}" for v in (*ax, ang))
    return d
