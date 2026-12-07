"""Material library: dispersion formulas, file formats, importers, orientation hooks."""

import json
import textwrap

import numpy as np
import pytest

from brillouinx.materials import MaterialLibrary, builtin_library, load_library, make_model
from brillouinx.materials.importers import load_numbat_json, load_rii_file

LIB = builtin_library()


@pytest.mark.parametrize(
    "name, wl, n_ref, tol",
    [
        # published values (refractiveindex.info pages / original papers)
        ("SiO2", 1.55, 1.4440, 2e-4),     # Malitson
        ("SiO2", 0.6328, 1.4570, 2e-4),
        ("Si", 1.55, 3.4757, 1e-4),       # Li 1980 table
        ("Si3N4", 1.55, 1.9963, 2e-4),    # Luke 2015
    ],
)
def test_isotropic_indices(name, wl, n_ref, tol):
    assert abs(LIB[name].eps_crystal(wl)[0, 0] ** 0.5 - n_ref) < tol


def test_linbo3_and_ktp_principal_indices():
    no, _, ne = np.sqrt(np.diag(LIB["LiNbO3"].eps_crystal(1.55))).real
    assert abs(no - 2.2111) < 2e-4 and abs(ne - 2.1376) < 2e-4  # Zelmon 1997, congruent
    nx, ny, nz = np.sqrt(np.diag(LIB["KTP"].eps_crystal(1.064))).real
    assert nx < ny < nz
    assert abs(nx - 1.738) < 2e-3 and abs(ny - 1.745) < 2e-3 and abs(nz - 1.830) < 2e-3


def test_named_orientation_x_cut_y_prop():
    e = LIB["LiNbO3"].eps_lab(1.55, "x-cut-y-prop")
    no2, ne2 = LIB["LiNbO3"].eps_crystal(1.55)[0, 0], LIB["LiNbO3"].eps_crystal(1.55)[2, 2]
    assert np.allclose(np.diag(e), [ne2, no2, no2])  # TE (x) sees n_e
    assert np.allclose(e - np.diag(np.diag(e)), 0)


def test_sellmeier_convenience_equals_formula():
    m1 = make_model({"model": "formula", "formula": 1, "coefficients": [0, 0.6961663, 0.0684043, 0.4079426, 0.1162414]})
    m2 = make_model({"model": "sellmeier", "B": [0.6961663, 0.4079426], "C": [0.0684043**2, 0.1162414**2]})
    for wl in (0.5, 1.0, 1.55):
        assert np.isclose(m1.n(wl), m2.n(wl))


def test_tabulated_and_constant():
    m = make_model({"model": "tabulated", "data": [[1.0, 2.0, 0.0], [2.0, 3.0, 0.1]]})
    assert np.isclose(m.n(1.5), 2.5 + 0.05j)
    assert make_model(1.5).n(1.0) == 1.5
    assert np.isclose(make_model({"n": 2.0, "k": 0.01}).eps(1.0), (2 + 0.01j) ** 2)


def test_yaml_roundtrip_and_user_file(tmp_path):
    f = tmp_path / "mine.yaml"
    f.write_text(textwrap.dedent("""
        format: brillouinx-materials/1
        materials:
          Glass:
            optical: {type: isotropic, n: {model: constant, n: 1.47}}
          Crystal:
            crystal_class: trigonal_3m
            optical:
              type: tensor
              eps_real: [[4.8, 0.1, 0], [0.1, 4.8, 0], [0, 0, 4.6]]
              eps_imag: [[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]]
            acoustic:
              # synthetic numbers, only to exercise the symmetry completion
              density: 1000
              stiffness_voigt: {c11: 3.0e11, c12: 1.0e11, c13: 0.9e11, c14: 0.2e11, c33: 2.5e11, c44: 0.7e11}
              photoelastic_voigt: {p11: 0.11, p12: 0.12, p13: 0.13, p14: 0.14, p31: 0.31, p33: 0.33, p41: 0.41, p44: 0.44}
            orientations:
              tilted: {euler: {seq: ZXZ, angles_deg: [0, 30, 0]}}
    """))
    lib = load_library(["builtin", str(f)])
    assert "Glass" in lib and "SiO2" in lib
    c = lib["Crystal"]
    assert np.isclose(c.eps_crystal(1.0)[0, 0], 4.8 + 0.01j)
    C = c.stiffness
    assert np.isclose(C[1, 1], C[0, 0]) and np.isclose(C[1, 3], -C[0, 3]) and np.isclose(C[4, 5], C[0, 3])
    assert np.isclose(C[5, 5], 0.5 * (C[0, 0] - C[0, 1]))
    P = c.photoelastic
    assert np.isclose(P[2, 0], 0.31) and np.isclose(P[0, 2], 0.13)  # not symmetrised
    assert np.isclose(P[3, 1], -0.41) and np.isclose(P[5, 4], 0.14) and np.isclose(P[1, 3], -0.14)
    # roundtrip
    lib2 = MaterialLibrary.from_dict(lib.to_dict())
    assert np.allclose(lib2["Crystal"].eps_lab(1.0, "tilted"), c.eps_lab(1.0, "tilted"))
    assert np.allclose(lib2["Crystal"].stiffness, C)
    assert np.isclose(lib2["SiO2"].eps_crystal(1.3)[0, 0], LIB["SiO2"].eps_crystal(1.3)[0, 0])


def test_rii_importer(tmp_path):
    f = tmp_path / "rii.yml"
    f.write_text(textwrap.dedent("""
        REFERENCES: "I. H. Malitson"
        DATA:
          - type: formula 1
            wavelength_range: 0.21 6.7
            coefficients: 0 0.6961663 0.0684043 0.4079426 0.1162414 0.8974794 9.896161
    """))
    m = load_rii_file(str(f))
    assert np.isclose(m.n(1.55).real, LIB["SiO2"].eps_crystal(1.55)[0, 0] ** 0.5)
    g = tmp_path / "tab.yml"
    g.write_text("DATA:\n  - type: tabulated nk\n    data: |\n        1.0 2.0 0.1\n        2.0 2.2 0.3\n")
    assert np.isclose(load_rii_file(str(g)).n(1.5), 2.1 + 0.2j)


def test_every_builtin_entry_records_its_source():
    for name in LIB.names():
        m = LIB[name]
        assert m.references, name
        assert m.extra.get("data_source"), name


def test_numbat_importer(tmp_path):
    # Synthetic file in NumBAT's format (with // comments); no NumBAT data is used.
    f = tmp_path / "Fake_2024.json"
    f.write_text(textwrap.dedent("""
    {
        "format": "NumBATMaterial-fmt-2.0",
        "material_name": "Fake_2024",  // identifier
        "doi": "http://example.org/x",  // url with //
        "Re_n": 2.0,  // index
        "Im_n": 0.001,
        "s": 3000,
        "crystal_class": "Isotropic",
        "c_11": 100e9, "c_12": 40e9, "c_44": 30e9,
        "p_11": 0.1, "p_12": 0.2, "p_44": -0.05,
        "orientation_x-cut": "0,0,1,90",
        "orientation_y-cut": "ident"
    }
    """))
    d = load_numbat_json(str(f))
    assert d["doi"] == "http://example.org/x"
    lib = MaterialLibrary.from_file(str(f))
    m = lib["Fake_2024"]
    assert np.isclose(m.eps_crystal(1.0)[0, 0], (2.0 + 0.001j) ** 2)
    assert m.density == 3000 and np.isclose(m.stiffness[2, 2], 100e9) and np.isclose(m.stiffness[5, 5], 30e9)
    assert np.allclose(m.rotation("x-cut"), [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert np.allclose(m.rotation("y-cut"), np.eye(3))


def test_bundled_numbat_library():
    lib = load_library(["numbat"])
    assert len(lib) == 46
    ln = lib["LiNbO3aniso_2021_Steel"]
    assert ln.stiffness is not None and ln.photoelastic is not None
    assert "x-cut" in ln.orientations
    C = ln.stiffness
    assert np.isclose(C[1, 3], -C[0, 3]) and np.isclose(C[4, 5], C[0, 3])


def test_numbat_export_roundtrip(tmp_path):
    from brillouinx.materials.importers import material_to_numbat

    lib = load_library(["builtin"])
    for name, wl in (("LiNbO3", 1.55), ("Si", 1.55), ("KTP", 1.064)):
        m = lib[name]
        d = material_to_numbat(m, wl)
        f = tmp_path / f"{name}.json"
        f.write_text(json.dumps(d))
        back = MaterialLibrary.from_file(str(f))[name]
        assert np.allclose(back.eps_crystal(wl), m.eps_crystal(wl))
        for k in m.orientations:
            assert np.allclose(back.rotation(k), m.rotation(k), atol=1e-10)
        if m.stiffness is not None:
            assert np.allclose(back.stiffness, m.stiffness)
            assert np.allclose(back.photoelastic, m.photoelastic)
