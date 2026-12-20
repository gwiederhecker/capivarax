"""Two-parameter sweep from Python: strip width (needs a new mesh) x wavelength (same mesh).

The simulation is cached per width, so the wavelength loop reuses mesh and spaces; a point that
fails is recorded, not fatal.  The table is saved after every point.

    python width_wavelength_sweep.py
"""

import functools
import os

import numpy as np

from capivarax import api
from capivarax.builder import Model, rect

HERE = os.path.dirname(os.path.abspath(__file__))


def build(width, height=0.8):
    m = Model(f"Si3N4 strip {width:g} x {height:g}")
    m.domain(rect(5.0, 4.0), "SiO2")
    m.add("core", rect(width, height), "Si3N4", mesh_size=0.07)
    m.mesh(size=0.35)
    m.set(wavelength=1.55, solver={"num_modes": 2, "element": {"family": "N1curl", "degree": 2}})
    return m


@functools.lru_cache(maxsize=1)                  # geometry is the outer loop: one mesh per width
def simulation(width):
    return build(width).optical()


def point(width, wavelength):
    md = simulation(width).solve(wavelength, num_modes=1)[0]
    p = md.properties
    return {"neff": md.neff.real, "ng": p["group_index"], "aeff_um2": p["effective_area_um2"],
            "te_fraction": p["te_fraction"]}


if __name__ == "__main__":
    res = api.sweep(point, width=[1.0, 1.2, 1.4, 1.6, 1.8], wavelength=np.linspace(1.45, 1.65, 5),
                    save=os.path.join(HERE, "out_sweep", "width_wavelength.csv"))
    print(res)
    print("n_eff grid (width x wavelength):\n", res.grid("neff"))
    res.plot("wavelength", "neff", by="width", path=os.path.join(HERE, "sweep_neff.png"))
    res.plot("width", "aeff_um2", by="wavelength", path=os.path.join(HERE, "sweep_aeff.png"))
