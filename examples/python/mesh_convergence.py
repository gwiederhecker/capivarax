"""Mesh control from Python: per-region sizes, a material-independent refinement zone, and a
mesh-convergence study of n_eff and A_eff for a Si slot waveguide.

The slot (100 nm of air between two Si rails) gets its own fine zone with `mesh_zone`: the zone
covers air and silicon alike, so no extra region (and material) is needed.  `mesh_convergence`
re-solves with every element size multiplied by each factor.

    python mesh_convergence.py
"""

import os

from capivarax import api
from capivarax.builder import Model, rect

HERE = os.path.dirname(os.path.abspath(__file__))


def build(slot=0.1, rail=0.22, height=0.25):
    m = Model("Si slot waveguide, 100 nm slot")
    m.domain(rect(4.0, 3.0), "SiO2")
    x = (slot + rail) / 2
    m.add("left", rect(rail, height, center=(-x, 0)), "Si", mesh_size=0.04)
    m.add("right", rect(rail, height, center=(x, 0)), "Si", mesh_size=0.04)
    m.mesh_zone(rect(slot + 0.1, height + 0.1), size=0.015, transition=0.1)   # the slot and its corners
    m.mesh(size=0.3)
    m.set(wavelength=1.55, solver={"num_modes": 2, "n_target": 2.5,
                                   "element": {"family": "N1curl", "degree": 2}})
    return m


def measure(sim):
    md = sim.solve(1.55, num_modes=1)[0]
    return {"neff": md.neff.real, "aeff_um2": md.properties["effective_area_um2"]}


if __name__ == "__main__":
    m = build()
    m.plot(os.path.join(HERE, "slot_geometry.png"))              # zones drawn dotted
    m.plot_mesh(os.path.join(HERE, "slot_mesh.png"), color_by="size")
    res = api.mesh_convergence(m, [2.0, 1.5, 1.0, 0.75, 0.5], measure)
    for r in res.records:
        print(f"factor {r['factor']:4.2f}  dofs {r['num_dofs']:7d}  n_eff {r['neff']:.8f}  A_eff {r['aeff_um2']:.5f}")
    res.plot("num_dofs", "neff", path=os.path.join(HERE, "slot_convergence.png"))
