"""Orientation conventions: composition, Euler/axis-angle consistency, tensor rotation."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from brillouinx import rotations as rot

rng = np.random.default_rng(1234)


def random_R():
    return Rotation.random(random_state=rng.integers(1 << 30)).as_matrix()


def test_axis_angle_right_hand_rule():
    R = rot.axis_angle("z", 90)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(rot.axis_angle("x", 90) @ [0, 1, 0], [0, 0, 1])
    assert np.allclose(rot.axis_angle("y", 90) @ [0, 0, 1], [1, 0, 0])


@pytest.mark.parametrize("trial", range(20))
def test_axis_angle_matches_scipy(trial):
    u = rng.normal(size=3)
    ang = rng.uniform(-360, 360)
    ref = Rotation.from_rotvec(np.deg2rad(ang) * u / np.linalg.norm(u)).as_matrix()
    assert np.allclose(rot.axis_angle(u, ang), ref, atol=1e-12)


@pytest.mark.parametrize("seq", ["ZXZ", "ZYZ", "XYZ", "ZYX", "zxz", "xyz", "zyx", "yxy"])
def test_euler_matches_scipy(seq):
    for _ in range(10):
        ang = rng.uniform(-180, 180, size=3)
        ref = Rotation.from_euler(seq, ang, degrees=True).as_matrix()
        assert np.allclose(rot.euler(seq, ang), ref, atol=1e-12)


def test_intrinsic_equals_reversed_extrinsic():
    a = [30.0, 50.0, -20.0]
    assert np.allclose(rot.euler("ZXZ", a), rot.euler("zxz", a[::-1]))


def test_sequence_composes_in_lab_frame():
    """sequence [A, B] means apply A then B about fixed lab axes: R = B @ A."""
    A, B = {"axis_angle": {"axis": "x", "angle_deg": 90}}, {"axis_angle": {"axis": "z", "angle_deg": 90}}
    R = rot.orientation_matrix({"sequence": [A, B]})
    assert np.allclose(R, rot.axis_angle("z", 90) @ rot.axis_angle("x", 90))
    # crystal Z: x-rotation sends it to -y, then z-rotation sends -y to +x
    assert np.allclose(R[:, 2], [1, 0, 0])
    # list shorthand
    assert np.allclose(rot.orientation_matrix([A, B]), R)


def test_sequence_equals_intrinsic_euler():
    a, b, c = 40.0, 25.0, -70.0
    seq = [{"axis_angle": {"axis": "z", "angle_deg": c}}, {"axis_angle": {"axis": "x", "angle_deg": b}},
           {"axis_angle": {"axis": "z", "angle_deg": a}}]
    assert np.allclose(rot.orientation_matrix(seq), rot.euler("ZXZ", [a, b, c]))


def test_composition_is_associative_and_inverse():
    for _ in range(10):
        R1, R2, R3 = random_R(), random_R(), random_R()
        spec = [{"matrix": R1}, {"matrix": R2}, {"matrix": R3}]
        assert np.allclose(rot.orientation_matrix(spec), R3 @ R2 @ R1)
        assert np.allclose(rot.orientation_matrix([{"matrix": R1}, {"matrix": R1.T}]), np.eye(3))


def test_lab_axes_and_crystal_axes_are_transposes():
    R = rot.from_lab_axes({"y": "X", "z": "Y"})  # X-cut, Y-propagating
    assert np.allclose(R[0], [0, 0, 1])  # lab x along crystal Z
    assert np.allclose(R[:, 2], [1, 0, 0])  # crystal Z (c-axis) along lab x
    R2 = rot.from_crystal_axes({"X": "y", "Y": "z"})
    assert np.allclose(R, R2)
    assert rot.is_rotation(R)


def test_lab_axes_miller_directions():
    R = rot.from_lab_axes({"y": [1, 0, 0], "z": [0, 1, 1]})
    assert rot.is_rotation(R)
    assert np.allclose(R[2], np.array([0, 1, 1]) / np.sqrt(2))


def test_lab_axes_validation():
    with pytest.raises(ValueError):
        rot.from_lab_axes({"y": "X", "z": [1, 1, 0]})  # not orthogonal
    with pytest.raises(ValueError):
        rot.from_lab_axes({"x": "X", "y": "Z", "z": "Y"})  # left-handed
    with pytest.raises(ValueError):
        rot.orientation_matrix({"matrix": np.diag([1, 1, -1])})


def test_numbat_code_matches_axis_angle():
    assert np.allclose(rot.orientation_matrix({"numbat": "0,0,1,90"}), rot.axis_angle("z", 90))


def test_rank2_rotation_invariants():
    eps = np.diag([2.0, 3.0, 5.0]) + 0j
    for _ in range(10):
        R = random_R()
        e = rot.rotate_rank2(eps, R)
        assert np.allclose(e, e.T)
        assert np.allclose(np.sort(np.linalg.eigvalsh(e)), [2, 3, 5])
        assert np.isclose(np.trace(e), 10)


def test_uniaxial_tilt_gives_extraordinary_index():
    """c-axis tilted by theta from z in the x-z plane: a plane wave along z polarised along x sees n(theta)."""
    no, ne = 2.21, 2.14
    eps = np.diag([no**2, no**2, ne**2])
    for theta in (0, 17, 45, 73, 90):
        R = rot.axis_angle("y", theta)  # crystal Z -> (sin t, 0, cos t)
        e = rot.rotate_rank2(eps, R)
        # D_z = 0 for a z-propagating plane wave: effective eps_xx = eps_xx - eps_xz^2/eps_zz
        eff = e[0, 0] - e[0, 2] ** 2 / e[2, 2]
        t = np.deg2rad(theta)
        n_theta = 1 / np.sqrt(np.cos(t) ** 2 / no**2 + np.sin(t) ** 2 / ne**2)
        assert np.isclose(np.sqrt(eff), n_theta)
        assert np.isclose(e[1, 1], no**2)


def test_bond_matrix_matches_full_tensor_rotation():
    """Rotate an arbitrary symmetric stiffness via full c_ijkl and via Bond matrices."""
    A = rng.normal(size=(6, 6))
    C = A @ A.T
    V = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    idx = np.zeros((3, 3), int)
    for I, (i, j) in enumerate(V):
        idx[i, j] = idx[j, i] = I
    c4 = C[np.ix_(idx.ravel(), idx.ravel())].reshape(3, 3, 3, 3)
    for _ in range(5):
        R = random_R()
        c4r = np.einsum("ip,jq,kr,ls,pqrs->ijkl", R, R, R, R, c4)
        Cr = np.array([[c4r[i, j, k, l] for (k, l) in V] for (i, j) in V])
        assert np.allclose(rot.rotate_voigt_stiffness(C, R), Cr)


def test_isotropic_stiffness_invariant():
    from brillouinx.materials import voigt_from_components

    C = voigt_from_components({"c11": 78e9, "c12": 16e9}, "isotropic")
    R = random_R()
    assert np.allclose(rot.rotate_voigt_stiffness(C, R), C, rtol=1e-12, atol=1e-3)
