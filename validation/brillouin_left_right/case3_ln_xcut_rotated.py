"""Case 3. The ridge of case 2 in X-cut LiNbO3, with the guide turned 30 degrees from crystal Y in the
wafer plane: an orientation without any mirror plane of the cross-section or of the propagation axis.

Crystal X along the wafer normal (lab y); the only mirror plane of 3m (normal to X) is then the wafer
plane, so neither x -> -x nor z -> -z is a symmetry: the permittivity has an xz element (the Stokes
field is the solved backward mode, not a mirror image) and the stiffness couples the xz/yz strains to
the others.  The left eigenvectors are therefore neither conj(u) nor (u_x, u_y, -u_z): the modes at -q
are solved and paired by eigenvalue (one more eigenproblem per window).

    python case3_ln_xcut_rotated.py   # writes case3_xcut30*.png, case3_xcut30.json, case3_xcut30.yaml
"""

from ln_ridge import run_case

XCUT_30DEG = [{"lab_axes": {"y": "X", "z": "Y"}}, {"axis_angle": {"axis": "y", "angle_deg": -30}}]

WINDOWS = [
    {"name": "lines_10GHz", "target_GHz": 9.95, "num_modes": 60, "f": (9.4, 10.6), "points": 61, "lines": True},
    {"name": "band_16GHz", "target_GHz": 15.8, "num_modes": 150, "f": (15.0, 16.8), "points": 49, "lines": False},
]

if __name__ == "__main__":
    run_case("case3_xcut30", "x-cut LiNbO3 ridge on silica, 30 deg from crystal Y", XCUT_30DEG, WINDOWS)
