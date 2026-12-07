"""capivarax: Coupled Acoustic-Photonic Interactions in Vectorial, Anisotropic and Rotating Architectures.

Vector FEM mode solvers for (eventually twisted) optical and acoustic waveguides on FEniCSx.
"""

__version__ = "0.1.0.dev0"

from . import rotations  # noqa: F401
from .materials import Material, MaterialLibrary, builtin_library, load_library  # noqa: F401
