"""Material definitions: optical tensors in the crystal frame, plus slots for elastic data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import rotations
from .dispersion import DispersionModel, make_model

__all__ = ["Material", "OpticalModel"]


@dataclass
class OpticalModel:
    """Relative permittivity in the crystal frame.

    ``kind`` is one of
      * ``isotropic``: one model ``n``;
      * ``uniaxial``: ``ordinary`` (X, Y) and ``extraordinary`` (Z);
      * ``biaxial``: ``X``, ``Y``, ``Z`` principal indices;
      * ``tensor``: a constant complex 3x3 ``eps`` (gyrotropic / lossy / measured tensors).
    """

    kind: str
    models: dict[str, DispersionModel] = field(default_factory=dict)
    eps_tensor: np.ndarray | None = None

    def eps_crystal(self, wl_um: float) -> np.ndarray:
        if self.kind == "isotropic":
            return self.models["n"].eps(wl_um) * np.eye(3, dtype=complex)
        if self.kind == "uniaxial":
            eo, ee = self.models["ordinary"].eps(wl_um), self.models["extraordinary"].eps(wl_um)
            return np.diag([eo, eo, ee]).astype(complex)
        if self.kind == "biaxial":
            return np.diag([self.models[a].eps(wl_um) for a in "XYZ"]).astype(complex)
        if self.kind == "tensor":
            return np.array(self.eps_tensor, dtype=complex)
        raise ValueError(self.kind)

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "tensor":
            T = np.asarray(self.eps_tensor)
            return {"type": "tensor", "eps_real": T.real.tolist(), "eps_imag": T.imag.tolist()}
        return {"type": self.kind, **{k: m.to_dict() for k, m in self.models.items()}}

    @classmethod
    def from_dict(cls, d: Any, base_dir: str | None = None) -> "OpticalModel":
        if not isinstance(d, Mapping) or ("type" not in d and "model" in d) or isinstance(d, (int, float)):
            return cls("isotropic", {"n": make_model(d, base_dir)})
        kind = d["type"]
        if kind == "isotropic":
            return cls(kind, {"n": make_model(d["n"], base_dir)})
        if kind == "uniaxial":
            return cls(kind, {k: make_model(d[k], base_dir) for k in ("ordinary", "extraordinary")})
        if kind == "biaxial":
            return cls(kind, {k: make_model(d[k], base_dir) for k in "XYZ"})
        if kind == "tensor":
            re = np.asarray(d.get("eps_real", d.get("eps")), float)
            im = np.asarray(d.get("eps_imag", np.zeros((3, 3))), float)
            return cls(kind, eps_tensor=re + 1j * im)
        raise ValueError(f"unknown optical type {kind!r}")


@dataclass
class Material:
    """A named material.

    Optical data are required; the magnetic, elastic, photoelastic and loss
    entries are carried through unchanged so later solvers (elastic SAFE,
    Brillouin gain) can use the same library.  Elastic tensors are 6x6 Voigt
    in the crystal frame, SI units (Pa, kg/m^3, Pa s).
    """

    name: str
    optical: OpticalModel
    mu_r: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=complex))
    description: str = ""
    crystal_class: str | None = None
    references: list[str] = field(default_factory=list)
    orientations: dict[str, Any] = field(default_factory=dict)
    density: float | None = None
    stiffness: np.ndarray | None = None
    photoelastic: np.ndarray | None = None
    viscosity: np.ndarray | None = None
    source: str | None = None
    n2: Any = None  # Kerr coefficient, m^2/W: a number or [[wl_um, n2], ...] (isotropic chi3 approximation)
    n2_info: dict[str, Any] = field(default_factory=dict)  # reference, method, ...
    extra: dict[str, Any] = field(default_factory=dict)

    # --- optics -----------------------------------------------------------
    def n2_at(self, wl_um: float) -> float:
        """Kerr coefficient (m^2/W) at ``wl_um``; tabulated data are interpolated linearly
        and held constant (with a warning) outside the tabulated range."""
        if self.n2 is None:
            return 0.0
        if np.isscalar(self.n2):
            return float(self.n2)
        tab = np.asarray(self.n2, float)
        tab = tab[np.argsort(tab[:, 0])]
        if not (tab[0, 0] <= wl_um <= tab[-1, 0]):
            import warnings

            warnings.warn(f"{self.name}: n2 tabulated only for {tab[0, 0]}-{tab[-1, 0]} um; "
                          f"using the nearest value at {wl_um} um", stacklevel=2)
        return float(np.interp(wl_um, tab[:, 0], tab[:, 1]))

    def eps_crystal(self, wl_um: float) -> np.ndarray:
        return self.optical.eps_crystal(wl_um)

    def rotation(self, orientation: Any = None) -> np.ndarray:
        return rotations.orientation_matrix(orientation, named=self.orientations)

    def eps_lab(self, wl_um: float, orientation: Any = None) -> np.ndarray:
        """Relative permittivity in the solver frame for the given orientation."""
        return rotations.rotate_rank2(self.eps_crystal(wl_um), self.rotation(orientation))

    def mu_lab(self, orientation: Any = None) -> np.ndarray:
        return rotations.rotate_rank2(self.mu_r, self.rotation(orientation))

    def max_index(self, wl_um: float) -> float:
        return float(np.sqrt(np.max(np.linalg.eigvals(self.eps_crystal(wl_um)).real)))

    def stiffness_lab(self, orientation: Any = None) -> np.ndarray | None:
        if self.stiffness is None:
            return None
        return rotations.rotate_voigt_stiffness(self.stiffness, self.rotation(orientation))

    # --- serialisation ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"description": self.description, "optical": self.optical.to_dict()}
        if not np.allclose(self.mu_r, np.eye(3)):
            d["magnetic"] = {"mu_r": np.real(self.mu_r).tolist()}
        if self.crystal_class:
            d["crystal_class"] = self.crystal_class
        if self.references:
            d["references"] = list(self.references)
        if self.orientations:
            d["orientations"] = self.orientations
        mech: dict[str, Any] = {}
        if self.density is not None:
            mech["density"] = self.density
        if self.stiffness is not None:
            mech["stiffness_voigt"] = np.asarray(self.stiffness).tolist()
        if self.photoelastic is not None:
            mech["photoelastic_voigt"] = np.asarray(self.photoelastic).tolist()
        if self.viscosity is not None:
            mech["viscosity_voigt"] = np.asarray(self.viscosity).tolist()
        if mech:
            d["acoustic"] = mech
        if self.n2 is not None:
            d["nonlinear"] = {"n2": self.n2, **self.n2_info}
        return d

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any], base_dir: str | None = None, source: str | None = None) -> "Material":
        if "optical" not in d:
            raise ValueError(f"material {name!r}: missing 'optical' entry")
        opt = OpticalModel.from_dict(d["optical"], base_dir)
        mu = np.eye(3, dtype=complex)
        if "magnetic" in d:
            m = d["magnetic"].get("mu_r", 1.0)
            mu = np.asarray(m, dtype=complex) * (np.eye(3) if np.isscalar(m) else 1.0)
        ac = d.get("acoustic", {}) or {}

        def _voigt(key: str, symmetric: bool = True):
            v = ac.get(key)
            if v is None:
                return None
            if isinstance(v, Mapping):
                return voigt_from_components(v, crystal_class=d.get("crystal_class"), symmetric=symmetric)
            return np.asarray(v, float)

        refs = d.get("references", [])
        nl = d.get("nonlinear", {}) or {}
        return cls(
            name=name,
            optical=opt,
            mu_r=mu,
            description=d.get("description", ""),
            crystal_class=d.get("crystal_class"),
            references=[refs] if isinstance(refs, str) else list(refs),
            orientations=dict(d.get("orientations", {}) or {}),
            density=ac.get("density"),
            stiffness=_voigt("stiffness_voigt"),
            photoelastic=_voigt("photoelastic_voigt", symmetric=False),
            viscosity=_voigt("viscosity_voigt"),
            source=source,
            n2=(float(nl["n2"]) if np.isscalar(nl["n2"]) else [list(map(float, r)) for r in nl["n2"]])
            if nl.get("n2") is not None else None,
            n2_info={k: v for k, v in nl.items() if k != "n2"},
            extra={k: v for k, v in d.items() if k not in {"optical", "magnetic", "acoustic", "description", "crystal_class", "references", "orientations", "nonlinear"}},
        )


# --- Voigt helpers ------------------------------------------------------------

def voigt_from_components(comp: Mapping[str, float], crystal_class: str | None = None,
                          shape=(6, 6), symmetric: bool = True) -> np.ndarray:
    """Fill a 6x6 Voigt matrix from named components (``c11``, ``p12``, ``eta44``...).

    ``symmetric=True`` (stiffness, viscosity) mirrors each entry across the
    diagonal.  Symmetry completion from the independent constants is applied
    for ``isotropic`` and ``cubic`` (all three tensors) and for
    ``hexagonal``/``trigonal_3m`` stiffness-like tensors (IEEE setting, mirror
    normal to X: c22=c11, c23=c13, c55=c44, c66=(c11-c12)/2, c24=-c14,
    c56=c14).  For any other case give the full matrix as a 6x6 list.
    """
    C = np.zeros(shape)
    for key, val in comp.items():
        k = "".join(ch for ch in key if ch.isdigit())
        if len(k) != 2:
            raise ValueError(f"bad Voigt component name {key!r}")
        i, j = int(k[0]) - 1, int(k[1]) - 1
        C[i, j] = float(val)
        if symmetric:
            C[j, i] = float(val)
    cc = (crystal_class or "").lower()
    if cc in ("isotropic", "cubic"):
        c11, c12, c44 = C[0, 0], C[0, 1], C[3, 3]
        if cc == "isotropic" and c44 == 0:
            c44 = 0.5 * (c11 - c12)
        for a in range(3):
            C[a, a] = c11
            C[a + 3, a + 3] = c44
            for b in range(3):
                if a != b:
                    C[a, b] = c12
    elif cc in ("hexagonal", "trigonal_3m", "trigonal") and symmetric:
        C[1, 1] = C[0, 0]
        C[1, 2] = C[2, 1] = C[0, 2]
        C[4, 4] = C[3, 3]
        C[5, 5] = 0.5 * (C[0, 0] - C[0, 1])
        if cc != "hexagonal" and C[0, 3] != 0:
            C[1, 3] = C[3, 1] = -C[0, 3]
            C[4, 5] = C[5, 4] = C[0, 3]
    elif cc in ("trigonal_3m", "trigonal") and not symmetric:
        # Nye form for point group 3m (mirror normal to X1)
        p11, p12, p13, p14 = C[0, 0], C[0, 1], C[0, 2], C[0, 3]
        p31, p33, p41, p44 = C[2, 0], C[2, 2], C[3, 0], C[3, 3]
        C[:] = 0.0
        C[0, :4] = [p11, p12, p13, p14]
        C[1, :4] = [p12, p11, p13, -p14]
        C[2, :3] = [p31, p31, p33]
        C[3, :4] = [p41, -p41, 0.0, p44]
        C[4, 4:] = [p44, p41]
        C[5, 4:] = [p14, 0.5 * (p11 - p12)]
    return C
