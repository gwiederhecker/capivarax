"""Case 2. Z-cut LiNbO3 ridge (600 nm film, 200 nm residual slab) on silica, X-propagating, backward
SBS of the quasi-TE mode.  Every phase-matched acoustic mode leaks into the substrate and the slab.

Crystal Z along the wafer normal (lab y), crystal X along the guide (lab z).  The mirror plane of
3m is normal to X, i.e. normal to the propagation direction: the elastic operator is z-mirror
symmetric and the left eigenvector of a mode is (u_x, u_y, -u_z), with no extra eigen-solve.

Two windows: the sharp line of the slow (shear/Rayleigh-like) mode near 8.5 GHz, which is weakly leaky,
and the broad band of the longitudinal-like resonance near 16.5 GHz, which is strongly leaky.

    python case2_ln_zcut_leaky.py     # writes case2_zcut*.png, case2_zcut.json, case2_zcut.yaml
"""

from ln_ridge import run_case

ZCUT_X_PROP = {"lab_axes": {"y": "Z", "z": "X"}}

WINDOWS = [
    {"name": "line_8GHz", "target_GHz": 8.5, "num_modes": 40, "f": (8.2, 8.8), "points": 61, "lines": True},
    {"name": "band_16GHz", "target_GHz": 16.8, "num_modes": 150, "f": (15.8, 18.2), "points": 49, "lines": False},
]

if __name__ == "__main__":
    run_case("case2_zcut", "z-cut LiNbO3 ridge on silica, X-propagating", ZCUT_X_PROP, WINDOWS)
