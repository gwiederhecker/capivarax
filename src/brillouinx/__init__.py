"""brillouinx: vector FEM mode solvers for (eventually twisted) optical and acoustic waveguides."""

__version__ = "0.1.0.dev0"

from . import rotations  # noqa: F401
from .materials import Material, MaterialLibrary, builtin_library, load_library  # noqa: F401
