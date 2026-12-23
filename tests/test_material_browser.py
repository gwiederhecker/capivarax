"""Material-library browser: plane waves, rotated components, bulk dispersion, catalogue and the UI tab."""

import numpy as np
import pytest

from capivarax import crystal as K
from capivarax.materials import describe_model, load_library, make_model
from capivarax.rotations import axis_angle, rotate_voigt_stiffness

BUILTIN, NUMBAT = load_library(["builtin"]), load_library(["numbat"])
SI, LN, KTP = BUILTIN["Si"], BUILTIN["LiNbO3"], BUILTIN["KTP"]
LNA = NUMBAT["LiNbO3_1973_Auld"]
RNG = np.random.default_rng(3)


def _dirs(n=40):
    v = RNG.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------- acoustic
def test_cubic_velocities_along_symmetry_directions():
    c11, c12, c44, rho = 165.7e9, 63.9e9, 79.6e9, 2329.0
    n = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]]) / np.sqrt([[1], [2], [3]])
    v = K.acoustic_waves(SI.stiffness, SI.density, n)["v"]
    exact = [[c11, c44, c44], [(c11 + c12 + 2 * c44) / 2, c44, (c11 - c12) / 2],
             [(c11 + 2 * c12 + 4 * c44) / 3] + [(c11 - c12 + c44) / 3] * 2]
    assert np.allclose(v, np.sqrt(np.array(exact) / rho), rtol=1e-12)


@pytest.mark.parametrize("mat", [SI, LNA, NUMBAT["CdS_1973_Auld"]], ids=lambda m: m.name)
def test_group_velocity_is_the_gradient_of_frequency(mat):
    n, h = _dirs(), 1e-6
    w = K.acoustic_waves(mat.stiffness, mat.density, n)
    assert np.allclose(np.einsum("amj,aj->am", w["group"], n), w["v"], rtol=1e-12)

    def omega(k):  # homogeneous of degree 1: omega(k) = |k| v(k/|k|)
        q = np.linalg.norm(k, axis=1, keepdims=True)
        return q * K.acoustic_waves(mat.stiffness, mat.density, k / q)["v"]

    grad = np.stack([(omega(n + h * e) - omega(n - h * e)) / (2 * h) for e in np.eye(3)], axis=-1)
    split = np.min(np.abs(np.diff(w["v"], axis=1)), axis=1) > 20  # away from acoustic axes, where sheets touch
    assert split.sum() > 20
    assert np.allclose(grad[split], w["group"][split], rtol=1e-4, atol=0.5)


def test_isotropic_solid_has_no_power_flow_angle():
    m = NUMBAT["SiO2_2013_Laude"]
    w = K.acoustic_waves(m.stiffness, m.density, _dirs())
    assert np.ptp(w["v"], axis=0).max() < 1e-6 * w["v"].max()
    assert w["power_angle_deg"].max() < 1e-4 and np.allclose(w["longitudinal"][:, 0], 1)


# ---------------------------------------------------------------- optical
def test_uniaxial_index_and_walkoff():
    eps = LN.eps_crystal(1.55)
    no2, ne2 = eps[0, 0].real, eps[2, 2].real
    t = np.radians(np.linspace(1, 89, 12))
    w = K.optical_waves(eps, np.stack([np.sin(t), 0 * t, np.cos(t)], axis=1))
    ne = 1 / np.sqrt(np.cos(t) ** 2 / no2 + np.sin(t) ** 2 / ne2)
    assert np.allclose(w["index"], np.c_[np.full(t.shape, np.sqrt(no2)), ne], rtol=1e-12)
    rho = np.degrees(np.abs(np.arctan(no2 / ne2 * np.tan(t)) - t))
    assert np.allclose(w["walkoff_deg"][:, 1], rho, atol=1e-5) and w["walkoff_deg"][:, 0].max() < 1e-4


def test_plane_waves_satisfy_the_wave_equation_and_ray_condition():
    R = axis_angle([1, 2, 3], 37)
    eps = K.rotate_tensor(KTP.eps_crystal(1.0), R)
    n = _dirs()
    w = K.optical_waves(eps, n)
    for m in range(2):
        E, N = w["E"][:, m], w["index"][:, m, None]
        res = N**2 * (E - n * np.einsum("ai,ai->a", n, E)[:, None]) - E @ eps.T
        assert np.abs(res).max() < 1e-10
    assert np.allclose(np.einsum("ami,ai->am", w["ray"], n) * w["index"], 1, rtol=1e-12)


def test_gyrotropic_medium_gives_circular_waves():
    eps = np.diag([5.0, 5.0, 5.0]).astype(complex)
    eps[0, 1], eps[1, 0] = 0.3j, -0.3j
    w = K.optical_waves(eps, np.array([[0.0, 0.0, 1.0]]))
    assert np.allclose(w["index"] ** 2, [[5.3, 4.7]]) and np.allclose(np.abs(w["E"][0, :, :2]), 1 / np.sqrt(2))


def test_optic_axes():
    assert len(K.optic_axes(BUILTIN["SiO2"].eps_crystal(1.55))) == 0
    assert np.allclose(np.abs(K.optic_axes(LN.eps_crystal(1.55))), [[0, 0, 1]])
    ax = K.optic_axes(KTP.eps_crystal(1.064))
    n = K.optical_waves(KTP.eps_crystal(1.064), ax)["index"]
    assert ax.shape == (2, 3) and np.allclose(n[:, 0], n[:, 1], rtol=1e-8)
    assert np.allclose(ax[:, 1], 0)  # in the X-Z plane, since nX < nY < nZ


# ---------------------------------------------------------------- rotated components
def test_rotation_of_every_tensor_type_against_full_index_notation():
    from capivarax.brillouin import photoelastic_lab
    from capivarax.chi2 import d_lab

    R = axis_angle([0.3, -1, 0.5], 64)
    P = photoelastic_lab(LNA.photoelastic, R)
    v = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    assert np.allclose(K.rotate_tensor(LNA.photoelastic, R), [[P[a + b] for b in v] for a in v])
    assert np.allclose(K.rotate_tensor(LN.d_voigt, R), d_lab(LN.d_voigt, R))
    assert np.allclose(K.rotate_tensor(LNA.stiffness, R), rotate_voigt_stiffness(LNA.stiffness, R))


@pytest.mark.parametrize("normal", ["x", "y", "z"])
def test_turning_the_guide_is_turning_the_crystal_back(normal):
    ori = "x-cut-y-prop"
    T = K.in_plane_components(LN, "d_voigt", [0, 25], ori, normal)
    assert np.allclose(T[0], K.lab_tensor(LN, "d_voigt", ori))
    back = {"sequence": [ori, {"axis_angle": {"axis": normal, "angle_deg": -25}}]}  # docs/conventions.md
    assert np.allclose(T[1], K.lab_tensor(LN, "d_voigt", back))
    i = "xyz".index(normal)  # the turned axes point where plane_directions says
    assert np.allclose(K.guide_frame(25, normal)[:, (i + 1) % 3], K.plane_directions(25, normal)[0])


def test_x_cut_linbo3_in_plane_permittivity():
    t = np.linspace(0, 180, 7)
    e = K.in_plane_components(LN, "eps", t, "x-cut-y-prop")[:, 2, 2].real  # along the guide; c axis is lab x
    no2, ne2 = np.diag(LN.eps_crystal(1.55)).real[[0, 2]]
    assert np.allclose(e, no2 * np.cos(np.radians(t)) ** 2 + ne2 * np.sin(np.radians(t)) ** 2)


# ---------------------------------------------------------------- dispersion
def test_bulk_dispersion_of_silica():
    m = K.axis_models(BUILTIN["SiO2"])["n"]
    wl = np.array([0.6, 1.0, 1.55])
    c = m.coefficients
    B, L = np.array(c[1::2])[:, None], np.array(c[2::2])[:, None] ** 2
    x = wl**2
    n = np.sqrt(1 + (B * x / (x - L)).sum(0))
    s1 = (-2 * B * L * wl / (x - L) ** 2).sum(0)  # d(n^2)/d lambda and its derivative, by hand
    s2 = (2 * B * L * (3 * x + L) / (x - L) ** 3).sum(0)
    d1, d2 = s1 / (2 * n), s2 / (2 * n) - s1**2 / (4 * n**3)
    d = K.material_dispersion(m, wl)
    assert np.allclose(d["group_index"], n - wl * d1, rtol=1e-6)
    assert np.allclose(d["D_ps_per_nm_km"], -wl * d2 / K.C0 * 1e12, rtol=1e-3)
    # beta2 = -D lambda^2 / (2 pi c): ps/(nm km) um^2 / (um/ps) -> 1e3 ps^2/km
    assert np.allclose(d["beta2_ps2_per_km"], -d["D_ps_per_nm_km"] * wl**2 * 1e3 / (2 * np.pi * 299.792458), rtol=1e-9)
    assert abs(K.zero_dispersion(m)[0] - 1.273) < 1e-3  # textbook zero-dispersion wavelength
    assert np.isnan(K.material_dispersion(m, [9.0])["n"][0])  # outside the model's range


def test_table_derivatives_come_from_a_smooth_fit():
    exact = K.axis_models(BUILTIN["SiO2"])["n"]
    wl = np.linspace(0.5, 2.2, 35)
    tab = make_model({"model": "tabulated", "data": [[w, round(exact.n(w).real, 5)] for w in wl]})
    a, b = (K.material_dispersion(m, [0.8, 1.2, 1.7]) for m in (tab, exact))
    assert a["method"] == "fit" and a["fit_rms"] < 1e-5
    assert np.allclose(a["group_index"], b["group_index"], atol=2e-4)
    assert np.allclose(a["beta2_ps2_per_km"], b["beta2_ps2_per_km"], atol=3)
    step = make_model({"model": "tabulated", "data": [[w, 1.5 + 0.2 * (w > 1)] for w in wl]})
    d = K.material_dispersion(step, [1.2])
    assert d["method"] == "none" and np.isnan(d["group_index"][0]) and d["n"][0] == 1.7


@pytest.mark.parametrize("name", ["SiO2", "LiNbO3", "KTP", "Air"])
def test_described_coefficients_reproduce_the_index(name):
    x = 1.2
    for m in K.axis_models(BUILTIN[name]).values():
        r = {k: v for k, v, _ in describe_model(m)["rows"]}
        q = range(1, 1 + sum(k.startswith("B") for k in r))
        if m.formula == 1:
            n = np.sqrt(r["A"] + sum(r[f"B{i}"] * x**2 / (x**2 - r[f"λ{i}"] ** 2) for i in q))
        elif m.formula == 2:
            n = np.sqrt(r["A"] + sum(r[f"B{i}"] * x**2 / (x**2 - r[f"C{i}"]) for i in q))
        elif m.formula == 4:
            n = np.sqrt(r["A"] + sum(r[f"B{i}"] * x ** r[f"e{i}"] / (x**2 - r[f"C{i}"] ** r[f"g{i}"]) for i in q))
        else:
            n = r["A"] + sum(r[f"B{i}"] / (r[f"C{i}"] - x**-2) for i in q)
        assert np.isclose(n, m.n(x).real, rtol=1e-12)


# ---------------------------------------------------------------- catalogue, figures, tab
pytest.importorskip("plotly")
from capivarax.ui import library_view as V  # noqa: E402
from capivarax.ui import model as M  # noqa: E402


def test_catalogue_filters_and_assignment(tmp_path):
    cfg = M.parse_input(M.DEFAULT_INPUT)
    entries, problems = V.catalogue(cfg, str(tmp_path))
    by = {e["key"]: e for e in entries}
    assert not problems and {"builtin:Air", "numbat:Air"} <= set(by)
    rows = V.table_rows(entries, "linbo3", "all", ["χ⁽²⁾ d"])
    assert [r["key"] for r in rows] == ["builtin:LiNbO3"]
    assert all(r["Library"] == "numbat" for r in V.table_rows(entries, "", "numbat"))
    assert not any(r["Material"] == "Vacuum" and r["c"] for r in V.table_rows(entries))  # zero stiffness is no data

    before = {r["name"]: r["material"] for r in M.region_list(cfg)}
    region = next(n for n, m in before.items() if m == "LiNbO3")
    new, msg = V.assign_material(cfg, by["numbat:LiNbO3_1973_Auld"], region, {"lab_axes": {"y": "X", "z": "Y"}}, str(tmp_path))
    assert new["materials"]["library"] == ["numbat", "builtin"] and "numbat" in msg and not M.validate_input(new)
    lib = M.library_of(new, str(tmp_path))
    assert lib["Air"].to_dict() == BUILTIN["Air"].to_dict()  # the other regions keep their materials
    with pytest.raises(ValueError, match="another Air"):
        V.assign_material(cfg, by["numbat:Air"], region, None, str(tmp_path))
    assert "library" not in (cfg.get("materials") or {}) or cfg["materials"]["library"] == ["builtin"]


def test_unreadable_library_is_reported(tmp_path):
    entries, problems = V.catalogue({"materials": {"library": ["builtin", "nope.yaml"], "define": {
        "glass": {"optical": {"type": "isotropic", "n": 1.6}}}}}, str(tmp_path))
    assert len(problems) == 1 and "nope.yaml" in problems[0] and "input:glass" in {e["key"] for e in entries}


def test_surface_radii_are_the_wave_quantities():
    fig = V.surface_figure(LNA, "acoustic", "slowness", None, cut=False)
    s = [t for t in fig.data if t.type == "surface"]
    r = np.sqrt(s[0].x**2 + s[0].y**2 + s[0].z**2)
    assert len(s) == 3 and np.allclose(r, s[0].customdata[..., 0]) and np.isclose(r[0, 0], 1e3 / 6568, rtol=0.05)
    f5 = V.surface_figure(LN, "optical", "slowness", None, 1.55, 5.0)
    a = next(t for t in f5.data if t.type == "surface")
    r = np.sqrt(a.x**2 + a.y**2 + a.z**2)
    assert np.ptp(a.customdata[..., 0]) < 1e-9 and np.ptp(r) < 1e-9  # the ordinary sheet stays a sphere


def test_library_tab(tmp_path):
    pytest.importorskip("panel")
    from capivarax.ui.app import App

    app = App(str(tmp_path), watch=False)
    app.view()
    assert app.ml_key is None  # nothing is loaded before the tab is opened
    app._goto("Material library")
    assert app.ml_key == "builtin:LiNbO3" and app.ml_cut.value == "x-cut-y-prop"
    R = app._ml_R.copy()
    app._ml_show("numbat:LiNbO3_1973_Auld")  # same crystal class: the cut is carried over
    assert np.allclose(app._ml_R, R) and app.ml_spec.value
    app.ml_cut.value = "identity"
    app.ml_angle.value = 30.0
    assert not app.ml_spec.value
    for i in range(6):
        app.ml_tabs.active = i
    assert app.ml_surf["acoustic"]["fig3"].object is not None and app.ml_polar.object is not None
    app.ml_angle.value = 0.0
    app._ml_show("builtin:LiNbO3")
    app.ml_cut.value = "z-cut-x-prop"
    app._ml_show("numbat:LiNbO3_1973_Auld")
    app._ml_assign()
    r = next(r for r in M.region_list(app.cfg) if r["name"] == app.ml_region.value)
    assert r["material"] == "LiNbO3_1973_Auld" and r["orientation"] == {"lab_axes": {"y": "Z", "z": "X"}} and not app.problems
    app._ml_show("builtin:Si")  # another class: back to the reference pose
    assert np.allclose(app._ml_R, np.eye(3)) and not app.ml_spec.value
    app.ml_frame.value = "cylindrical"
    app.ml_prop.value = "stiffness"
    app.ml_tabs.active = 3
    assert "c11 (rr,rr)" in app.ml_comps.options
    app.ml_spec.value = "{euler: {seq: QQQ}}"
    assert "cx-bad" in app.ml_or_msg.object
