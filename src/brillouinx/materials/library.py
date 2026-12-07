"""Material library: named materials loaded from YAML/JSON files.

File format (``format: brillouinx-materials/1``)::

    format: brillouinx-materials/1
    materials:
      SiO2:
        description: Fused silica
        optical: {type: isotropic, n: {model: formula, formula: 1, coefficients: [...]}}
        acoustic: {density: 2203, stiffness_voigt: {c11: 78.0e9, c12: 16.1e9}}
        crystal_class: isotropic
      LiNbO3:
        optical:
          type: uniaxial
          ordinary:      {model: formula, formula: 2, coefficients: [...]}
          extraordinary: {model: formula, formula: 2, coefficients: [...]}
        orientations:
          x-cut-y-prop: {lab_axes: {y: X, z: Y}}

See ``docs/materials.md`` for every field.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from importlib import resources
from typing import Any

import yaml

from .importers import load_numbat_json, numbat_to_material
from .material import Material

__all__ = ["MaterialLibrary", "builtin_library", "numbat_library", "load_library"]

FORMAT = "brillouinx-materials/1"


class MaterialLibrary:
    def __init__(self, materials: Iterable[Material] = ()):
        self._m: dict[str, Material] = {}
        for m in materials:
            self.add(m)

    # -- container protocol
    def __contains__(self, name: str) -> bool:
        return name in self._m

    def __getitem__(self, name: str) -> Material:
        try:
            return self._m[name]
        except KeyError:
            raise KeyError(f"material {name!r} not in library; known: {sorted(self._m)}") from None

    def __iter__(self):
        return iter(self._m)

    def __len__(self) -> int:
        return len(self._m)

    def names(self) -> list[str]:
        return sorted(self._m)

    def add(self, m: Material, overwrite: bool = True) -> None:
        if not overwrite and m.name in self._m:
            raise KeyError(f"material {m.name!r} already defined")
        self._m[m.name] = m

    def update(self, other: "MaterialLibrary") -> None:
        for name in other:
            self.add(other[name])

    # -- loading
    @classmethod
    def from_dict(cls, doc: Mapping[str, Any], base_dir: str | None = None, source: str | None = None) -> "MaterialLibrary":
        fmt = doc.get("format", FORMAT)
        if fmt != FORMAT:
            raise ValueError(f"unsupported material file format {fmt!r} (expected {FORMAT})")
        lib = cls()
        for name, d in (doc.get("materials") or {}).items():
            lib.add(Material.from_dict(name, d, base_dir=base_dir, source=source))
        return lib

    @classmethod
    def from_file(cls, path: str) -> "MaterialLibrary":
        base = os.path.dirname(os.path.abspath(path))
        with open(path, encoding="utf-8") as fh:
            txt = fh.read()
        if path.endswith(".json"):
            try:
                doc = json.loads(txt)
            except json.JSONDecodeError:
                doc = load_numbat_json(path)
            if "format" in doc and str(doc["format"]).startswith("NumBATMaterial"):
                return cls([numbat_to_material(doc, source=path)])
        else:
            doc = yaml.safe_load(txt)
        return cls.from_dict(doc, base_dir=base, source=path)

    @classmethod
    def from_numbat_dir(cls, path: str) -> "MaterialLibrary":
        """Import every ``*.json`` material in a NumBAT ``material_data`` directory."""
        lib = cls()
        for fn in sorted(os.listdir(path)):
            if fn.endswith(".json"):
                full = os.path.join(path, fn)
                lib.add(numbat_to_material(load_numbat_json(full), name=fn[:-5], source=full))
        return lib

    def to_dict(self) -> dict[str, Any]:
        return {"format": FORMAT, "materials": {n: self._m[n].to_dict() for n in self.names()}}


def builtin_library() -> MaterialLibrary:
    """The materials shipped with the package (``materials/data/*.yaml``)."""
    lib = MaterialLibrary()
    root = resources.files(__package__).joinpath("data")
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.name.endswith((".yaml", ".yml")):
            with resources.as_file(entry) as p:
                lib.update(MaterialLibrary.from_file(str(p)))
    return lib


def numbat_library() -> MaterialLibrary:
    """NumBAT's material files bundled in ``materials/data/numbat`` (GPL-3, see NOTICE.md there)."""
    root = resources.files(__package__).joinpath("data", "numbat")
    with resources.as_file(root) as p:
        return MaterialLibrary.from_numbat_dir(str(p))


def load_library(sources: Iterable[str] | None, base_dir: str | None = None) -> MaterialLibrary:
    """Build a library from a list of sources.

    ``builtin`` (brillouinx's own entries), ``numbat`` (the bundled NumBAT files),
    a brillouinx YAML/JSON file, a single NumBAT JSON file, or a NumBAT
    ``material_data`` directory.
    """
    lib = MaterialLibrary()
    for src in sources if sources is not None else ["builtin"]:
        if src == "builtin":
            lib.update(builtin_library())
            continue
        if src == "numbat":
            lib.update(numbat_library())
            continue
        path = src if (base_dir is None or os.path.isabs(src)) else os.path.join(base_dir, src)
        if os.path.isdir(path):
            lib.update(MaterialLibrary.from_numbat_dir(path))
        else:
            lib.update(MaterialLibrary.from_file(path))
    return lib
