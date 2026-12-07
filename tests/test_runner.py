"""End-to-end: declarative YAML input -> results.json + field files."""

import json

import numpy as np
import pytest
import yaml

from brillouinx.runner import run

pytestmark = pytest.mark.slow

INPUT = """
name: runner smoke test
materials:
  library: [builtin]
  define:
    Tilted:
      optical:
        type: uniaxial
        ordinary: {model: constant, n: 2.2}
        extraordinary: {model: constant, n: 2.1}
      orientations:
        tilt30: {axis_angle: {axis: [0, 1, 0], angle_deg: 30}}
geometry:
  domain: {shape: rectangle, width: 3, height: 2, material: SiO2}
  regions:
    - {name: core, shape: rectangle, width: 1.0, height: 0.5, material: Tilted, orientation: tilt30,
       mesh_size: 0.06}
  mesh: {size: 0.2}
wavelength: [1.5, 1.6]
solver: {num_modes: 2, element: {family: N1curl, degree: 2}}
output: {directory: out, group_index: true, fields: {grid: [31, 21]}}
"""


def test_run_yaml(tmp_path):
    f = tmp_path / "in.yaml"
    f.write_text(INPUT)
    res = run(str(f))
    out = json.loads((tmp_path / "out" / "results.json").read_text())
    assert out["format"] == "brillouinx-results/1"
    assert len(out["solves"]) == 2 and len(out["solves"][0]["modes"]) == 2
    reg = {r["name"]: r for r in out["solves"][0]["regions"]}
    e = np.array(reg["core"]["eps_lab_real"])
    assert abs(e[0, 2]) > 0.01  # tilt produces eps_xz
    m0 = out["solves"][0]["modes"][0]
    assert 1.444 < m0["neff"][0] < 2.2 and m0["group_index"] > m0["neff"][0]
    d = np.load(tmp_path / "out" / m0["field_file"])
    assert d["Ex"].shape == (21, 31) and np.isfinite(d["Ex"]).mean() > 0.9
    assert res["solves"][1]["wavelength_um"] == 1.6


def test_fixed_beta_driver_yaml(tmp_path):
    cfg = yaml.safe_load(INPUT)
    cfg["solver"].update({"driver": "fixed_beta", "neff": [1.9]})
    cfg["wavelength"] = 1.55
    res = run(cfg, write=False)
    k0s = [m["k0_per_um"] for m in res["solves"][0]["modes"]]
    assert all(k > 0 for k in k0s)
