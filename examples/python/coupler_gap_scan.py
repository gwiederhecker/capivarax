"""Parametric study the YAML cannot express on its own: two Si wires (0.45 x 0.22 um) side by
side, one input file per gap, ready for `capivarax run` (or `--run` to solve them all here).
The even/odd supermode splitting gives the coupling length L_c = lambda / (2 dn).

    python coupler_gap_scan.py [--run]
"""

import sys

from capivarax.builder import Model, rect


def build(gap, width=0.45, height=0.22):
    m = Model(f"Si wire coupler, gap {gap * 1000:.0f} nm")
    m.domain(rect(5.0, 3.0), "SiO2")
    x = (gap + width) / 2
    m.add("left", rect(width, height, center=(-x, 0)), "Si", mesh_size=0.03)
    m.add("right", rect(width, height, center=(x, 0)), "Si", mesh_size=0.03)
    m.mesh(size=0.2)
    m.set(wavelength=1.55,
          solver={"num_modes": 4, "n_target": 2.6, "element": {"family": "N1curl", "degree": 2}},
          output={"directory": f"out_gap_{gap * 1000:.0f}nm"})
    return m


if __name__ == "__main__":
    for gap in (0.1, 0.15, 0.2, 0.3):
        m = build(gap)
        path = m.save(f"coupler/gap_{gap * 1000:.0f}nm.yaml")
        print("wrote", path)
        if "--run" in sys.argv:
            res = m.run()
            n = sorted((md["neff"][0] for md in res["solves"][0]["modes"]), reverse=True)
            print(f"gap {gap:.2f} um: n_even - n_odd = {n[0] - n[1]:.5f}, L_c = {1.55 / (2 * (n[0] - n[1])):.1f} um")
