import numpy as np
import pytest

from brillouinx.geometry import Geometry, build_mesh
from brillouinx.materials import Constant, Material, MaterialLibrary, OpticalModel, builtin_library
from brillouinx.solver import OpticalModeSolver, SolverSettings


def make_solver(geom: dict, lib: MaterialLibrary | None = None, degree: int = 2, family: str = "N1curl",
                boundary=None, transform=None):
    g = Geometry.from_dict(geom)
    mb = build_mesh(g)
    lib = lib or builtin_library()
    st = SolverSettings(element_family=family, degree=degree,
                        boundary=boundary or {"default": "pec"})
    return OpticalModeSolver(mb, lib, st, transform)


def const_material(name, n=None, eps=None, principal=None):
    if eps is not None:
        return Material(name, OpticalModel("tensor", eps_tensor=np.asarray(eps, complex)))
    if principal is not None:
        return Material(name, OpticalModel("biaxial", {k: Constant(v) for k, v in zip("XYZ", principal)}))
    return Material(name, OpticalModel("isotropic", {"n": Constant(n)}))


@pytest.fixture
def solver_factory():
    return make_solver
