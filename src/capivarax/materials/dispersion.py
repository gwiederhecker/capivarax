"""Dispersion models: complex refractive index as a function of vacuum wavelength (um).

The analytic forms follow the refractiveindex.info "formula 1-6" definitions
(database documentation, "Dispersion formulas", 2014), so coefficient lists
can be pasted from that CC0 database unchanged.  ``lambda`` is in micrometres.

    1  Sellmeier     n^2 - 1 = C1 + sum_i C_{2i} l^2 / (l^2 - C_{2i+1}^2)
    2  Sellmeier-2   n^2 - 1 = C1 + sum_i C_{2i} l^2 / (l^2 - C_{2i+1})
    3  Polynomial    n^2     = C1 + sum_i C_{2i} l^{C_{2i+1}}
    4  RII           n^2     = C1 + C2 l^C3/(l^2 - C4^C5) + C6 l^C7/(l^2 - C8^C9)
                               + sum_{i>=10} C_i l^{C_{i+1}}
    5  Cauchy        n       = C1 + sum_i C_{2i} l^{C_{2i+1}}
    6  Gases         n - 1   = C1 + sum_i C_{2i} / (C_{2i+1} - l^-2)
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["DispersionModel", "Constant", "Formula", "Tabulated", "make_model", "describe_model"]


class DispersionModel:
    """Base class.  ``n(wl_um)`` returns the complex index ``n + i k``."""

    wavelength_range: tuple[float, float] | None = None
    reference: str | None = None

    def n(self, wl_um: float) -> complex:  # pragma: no cover - interface
        raise NotImplementedError

    def eps(self, wl_um: float) -> complex:
        return self.n(wl_um) ** 2

    def check_range(self, wl_um: float) -> None:
        r = self.wavelength_range
        if r is not None and not (r[0] <= wl_um <= r[1]):
            warnings.warn(
                f"wavelength {wl_um} um outside model range {r} ({self.reference or 'no reference'})",
                stacklevel=3,
            )

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class Constant(DispersionModel):
    n_real: float
    k_imag: float = 0.0
    reference: str | None = None
    wavelength_range: tuple[float, float] | None = None

    def n(self, wl_um: float) -> complex:
        return complex(self.n_real, self.k_imag)

    def to_dict(self) -> dict[str, Any]:
        return {"model": "constant", "n": self.n_real, "k": self.k_imag}


@dataclass
class Formula(DispersionModel):
    formula: int
    coefficients: Sequence[float]
    wavelength_range: tuple[float, float] | None = None
    reference: str | None = None
    k_imag: float = 0.0

    def __post_init__(self):
        if self.formula not in (1, 2, 3, 4, 5, 6):
            raise NotImplementedError(f"refractiveindex.info formula {self.formula} not supported")
        self.coefficients = [float(c) for c in self.coefficients]

    def n(self, wl_um: float) -> complex:
        self.check_range(wl_um)
        C = np.zeros(18)
        C[1 : len(self.coefficients) + 1] = self.coefficients  # 1-based like the docs
        l = float(wl_um)
        l2 = l * l
        f = self.formula
        if f == 1:
            n2 = 1 + C[1] + sum(C[i] * l2 / (l2 - C[i + 1] ** 2) for i in range(2, 17, 2) if C[i] != 0)
            n = np.sqrt(n2)
        elif f == 2:
            n2 = 1 + C[1] + sum(C[i] * l2 / (l2 - C[i + 1]) for i in range(2, 17, 2) if C[i] != 0)
            n = np.sqrt(n2)
        elif f == 3:
            n2 = C[1] + sum(C[i] * l ** C[i + 1] for i in range(2, 17, 2) if C[i] != 0)
            n = np.sqrt(n2)
        elif f == 4:
            n2 = C[1]
            if C[2] != 0:
                n2 += C[2] * l ** C[3] / (l2 - C[4] ** C[5])
            if C[6] != 0:
                n2 += C[6] * l ** C[7] / (l2 - C[8] ** C[9])
            n2 += sum(C[i] * l ** C[i + 1] for i in range(10, 17, 2) if C[i] != 0)
            n = np.sqrt(n2)
        elif f == 5:
            n = C[1] + sum(C[i] * l ** C[i + 1] for i in range(2, 11, 2) if C[i] != 0)
        else:  # 6
            n = 1 + C[1] + sum(C[i] / (C[i + 1] - l ** -2) for i in range(2, 11, 2) if C[i] != 0)
        return complex(n, self.k_imag)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"model": "formula", "formula": self.formula, "coefficients": list(self.coefficients)}
        if self.wavelength_range:
            d["wavelength_range"] = list(self.wavelength_range)
        return d


@dataclass
class Tabulated(DispersionModel):
    """Linear interpolation in tabulated (wavelength_um, n[, k]) data."""

    wl: np.ndarray
    n_re: np.ndarray
    k_im: np.ndarray = field(default=None)  # type: ignore[assignment]
    reference: str | None = None

    def __post_init__(self):
        self.wl = np.asarray(self.wl, float)
        self.n_re = np.asarray(self.n_re, float)
        self.k_im = np.zeros_like(self.wl) if self.k_im is None else np.asarray(self.k_im, float)
        order = np.argsort(self.wl)
        self.wl, self.n_re, self.k_im = self.wl[order], self.n_re[order], self.k_im[order]
        self.wavelength_range = (float(self.wl[0]), float(self.wl[-1]))

    def n(self, wl_um: float) -> complex:
        self.check_range(wl_um)
        return complex(np.interp(wl_um, self.wl, self.n_re), np.interp(wl_um, self.wl, self.k_im))

    def to_dict(self) -> dict[str, Any]:
        return {"model": "tabulated", "data": np.c_[self.wl, self.n_re, self.k_im].tolist()}


def _range(d: Mapping[str, Any]) -> tuple[float, float] | None:
    r = d.get("wavelength_range")
    return (float(r[0]), float(r[1])) if r is not None else None


def make_model(spec: Any, base_dir: str | None = None) -> DispersionModel:
    """Build a model from a number or a dict (see ``docs/materials.md``)."""
    if isinstance(spec, DispersionModel):
        return spec
    if isinstance(spec, (int, float)):
        return Constant(float(spec))
    if isinstance(spec, complex):
        return Constant(spec.real, spec.imag)
    if not isinstance(spec, Mapping):
        raise TypeError(f"cannot build a dispersion model from {spec!r}")
    model = spec.get("model", "constant" if "n" in spec else None)
    ref = spec.get("reference")
    if model == "constant":
        return Constant(float(spec["n"]), float(spec.get("k", 0.0)), reference=ref)
    if model == "formula":
        return Formula(int(spec["formula"]), spec["coefficients"], _range(spec), ref, float(spec.get("k", 0.0)))
    if model == "sellmeier":
        # n^2 = A + sum B_i l^2/(l^2 - C_i) + sum P_j l^q_j ; C_i in um^2
        A = float(spec.get("A", 1.0))
        B = spec.get("B", [])
        Cc = spec.get("C", [])
        if len(B) != len(Cc):
            raise ValueError("sellmeier: B and C must have equal length")
        if not spec.get("power_terms"):
            # Any number of poles: formula 2, n^2 - 1 = (A - 1) + sum B l^2/(l^2 - C)
            if len(B) > 8:
                raise ValueError("sellmeier: at most 8 pole terms")
            co = [A - 1.0]
            for b, c in zip(B, Cc):
                co += [float(b), float(c)]
            return Formula(2, co, _range(spec), ref, float(spec.get("k", 0.0)))
        coeffs: list[float] = [A, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if len(B) > 2:
            raise ValueError("sellmeier with power_terms: at most two pole terms; use formula 4 directly")
        # Map onto formula 4: C2 l^2/(l^2 - C4^1) ...
        for i, (b, c) in enumerate(zip(B, Cc)):
            coeffs[1 + 4 * i : 5 + 4 * i] = [float(b), 2.0, float(c), 1.0]
        for p, q in spec.get("power_terms", []):
            coeffs += [float(p), float(q)]
        return Formula(4, coeffs, _range(spec), ref, float(spec.get("k", 0.0)))
    if model == "tabulated":
        data = np.asarray(spec["data"], float)
        k = data[:, 2] if data.shape[1] > 2 else None
        return Tabulated(data[:, 0], data[:, 1], k, reference=ref)
    if model == "refractiveindex.info":
        from .importers import load_rii_file

        return load_rii_file(spec["file"], base_dir=base_dir)
    raise ValueError(f"unknown dispersion model {model!r}")


def describe_model(m: DispersionModel) -> dict[str, Any]:
    """A model in readable form: ``kind``, ``equation`` (HTML), ``rows`` of ``(symbol, value, meaning)``,
    ``range`` and ``reference``.  The coefficients are the stored ones, named as in the equation."""
    base = getattr(m, "formula", None)
    if isinstance(base, Formula):  # analytic n with tabulated absorption
        d = describe_model(base)
        d["rows"].append(("k", f"table, {len(m.k_tab)} points", "absorption, linear interpolation"))  # type: ignore[attr-defined]
        return d
    out: dict[str, Any] = {"range": m.wavelength_range, "reference": m.reference, "rows": []}
    rows = out["rows"]
    if isinstance(m, Constant):
        out.update(kind="constant index", equation="n = const.")
        rows.append(("n", m.n_real, "refractive index, no dispersion data"))
        if m.k_imag:
            rows.append(("k", m.k_imag, "absorption index"))
        return out
    if isinstance(m, Tabulated):
        out.update(kind="table", equation="linear interpolation of tabulated n, k")
        rows.append(("points", len(m.wl), f"{m.wl[0]:g} to {m.wl[-1]:g} µm"))
        return out
    if not isinstance(m, Formula):
        out.update(kind=type(m).__name__, equation="")
        return out
    C = [0.0] + list(m.coefficients) + [0.0] * (18 - len(m.coefficients))
    f = m.formula
    out["kind"] = {1: "Sellmeier", 2: "Sellmeier (squared poles)", 3: "polynomial", 4: "Sellmeier with free exponents",
                   5: "Cauchy", 6: "gas dispersion"}[f] + f", refractiveindex.info formula {f}"
    L2, last = "λ<sup>2</sup>", len(m.coefficients)
    pairs = [i for i in range(2, 17, 2) if i <= last and C[i] != 0]
    if f in (1, 2):
        pole = "λ<sub>i</sub><sup>2</sup>" if f == 1 else "C<sub>i</sub>"
        out["equation"] = f"n<sup>2</sup> = A + Σ<sub>i</sub> B<sub>i</sub> {L2} / ({L2} − {pole})"
        rows.append(("A", 1 + C[1], "constant term"))
        for q, i in enumerate(pairs, 1):
            rows.append((f"B{q}", C[i], "oscillator strength"))
            if f == 1:
                rows.append((f"λ{q}", C[i + 1], "resonance wavelength (µm)"))
            else:
                res = f"resonance at {np.sqrt(C[i + 1]):.5g} µm" if C[i + 1] > 0 else "no real resonance"
                rows.append((f"C{q}", C[i + 1], f"squared resonance wavelength (µm²): {res}"))
    elif f in (3, 5):
        out["equation"] = ("n<sup>2</sup>" if f == 3 else "n") + " = A + Σ<sub>i</sub> P<sub>i</sub> λ<sup>q<sub>i</sub></sup>"
        rows.append(("A", C[1], "constant term"))
        for q, i in enumerate(pairs, 1):
            rows += [(f"P{q}", C[i], "coefficient"), (f"q{q}", C[i + 1], "exponent of λ (µm)")]
    elif f == 4:
        eq = "n<sup>2</sup> = A"
        rows.append(("A", C[1], "constant term"))
        for q, i in enumerate((2, 6), 1):
            if C[i] == 0:
                continue
            eq += f" + B<sub>{q}</sub> λ<sup>e<sub>{q}</sub></sup> / ({L2} − C<sub>{q}</sub><sup>g<sub>{q}</sub></sup>)"
            p = C[i + 2] ** C[i + 3] if C[i + 2] >= 0 or float(C[i + 3]).is_integer() else float("nan")
            res = f"resonance at {np.sqrt(p):.5g} µm" if p > 0 else "no real resonance"
            rows += [(f"B{q}", C[i], "strength"), (f"e{q}", C[i + 1], "exponent of λ in the numerator"),
                     (f"C{q}", C[i + 2], res), (f"g{q}", C[i + 3], f"exponent of C{q}")]
        extra = [i for i in range(10, 17, 2) if i <= last and C[i] != 0]
        if extra:
            eq += " + Σ<sub>i</sub> P<sub>i</sub> λ<sup>q<sub>i</sub></sup>"
        for q, i in enumerate(extra, 1):
            rows += [(f"P{q}", C[i], "coefficient"), (f"q{q}", C[i + 1], "exponent of λ (µm)")]
        out["equation"] = eq
    else:
        out["equation"] = "n = A + Σ<sub>i</sub> B<sub>i</sub> / (C<sub>i</sub> − λ<sup>−2</sup>)"
        rows.append(("A", 1 + C[1], "constant term"))
        for q, i in enumerate(pairs, 1):
            rows += [(f"B{q}", C[i], "strength (µm⁻²)"), (f"C{q}", C[i + 1], "squared resonance wavenumber (µm⁻²)")]
    if m.k_imag:
        rows.append(("k", m.k_imag, "constant absorption index"))
    return out
