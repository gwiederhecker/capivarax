"""brillouin.method: the choice between the energy-normalised Lorentzians, the left/right modal sum
and the driven problem (auto rule, warnings), in the runner, the Python API and the UI model."""

import json
import os

import numpy as np
import pytest

from capivarax.brillouin import choose_method, gain_diagnostics, gain_lines, gain_warnings


def _analysis(f, lw_MHz, gain, unpaired=(), pml=0.0, gram=0.0):
    f, lw, g = (np.asarray(x, float) for x in (f, lw_MHz, gain))
    return {"index": list(range(len(f))), "frequency_GHz": f, "frequency_imag_GHz": -0.5e-3 * lw,
            "linewidth_MHz": lw, "quality_factor": f * 1e3 / lw, "gain_complex_per_W_per_m": g.astype(complex),
            "unpaired": list(unpaired), "force_fraction_in_pml": pml, "gram_offdiagonal_max": gram}


def test_auto_rule():
    iso = _analysis([8.0, 9.0], [8.0, 9.0], [1.0, 0.5])                     # Q 1000, well separated
    assert choose_method("auto", gain_diagnostics(iso, True))[0] == "energy"
    assert choose_method("auto", gain_diagnostics(iso, False))[0] == "modal"
    leaky = _analysis([8.0, 16.0], [8.0, 600.0], [1.0, 0.3])                # second line Q ~ 27
    d = gain_diagnostics(leaky, False)
    assert d["low_q"] == [1] and choose_method("auto", d)[0] == "driven"
    weak = _analysis([8.0, 16.0], [8.0, 600.0], [1.0, 1e-3])                # leaky but insignificant
    assert choose_method("auto", gain_diagnostics(weak, False))[0] == "modal"
    assert choose_method("modal", d) == ("modal", "requested")
    with pytest.raises(ValueError):
        choose_method("lorentz", d)


def test_warnings():
    an = _analysis([8.000, 8.004, 12.0], [10.0, 6.0, 12.0], [1.0, 0.8, 0.2], pml=3e-3)
    d = gain_diagnostics(an, False)
    assert [(a, b) for a, b, _ in d["overlapping"]] == [(0, 1)]
    w = gain_warnings("energy", d, an)
    assert any("PML" in x and "0.3%" in x for x in w)
    assert any(x.startswith("Overlapping lines") and "interference" in x for x in w)
    assert any("depends on where the PML starts" in x for x in w)
    assert not gain_warnings("modal", gain_diagnostics(_analysis([8.0], [8.0], [1.0]), False),
                             _analysis([8.0], [8.0], [1.0]))
    ln = gain_lines(an)
    assert ln[0]["quality_factor"] == pytest.approx(800) and ln[1]["linewidth_MHz"] == 6.0
    assert ln[2]["gain_peak_per_W_per_m"] == 0.2 and ln[2]["gain_dispersive_per_W_per_m"] == 0.0


def _rod_cfg(tmp_path, **b):
    from test_brillouin_loss import _rod

    cfg = _rod(24).to_dict()
    cfg["brillouin"].update(maps="none", spectrum={"start_GHz": 8.4, "stop_GHz": 8.7, "points": 401}, **b)
    cfg["output"] = {"directory": str(tmp_path), "fields": {"grid": None, "fem": False}}
    return cfg


def test_runner_method_auto_and_driven(tmp_path):
    from capivarax.runner import run

    r = run(_rod_cfg(tmp_path / "a"))["brillouin"]               # uniform Q only: Hermitian
    assert r["method"]["used"] == "energy" and r["method"]["requested"] == "auto"
    assert "spectrum_driven" not in r and r["warnings"] == []
    gs = r["gain_spectrum"]
    assert gs["gain_per_W_per_m"] == r["spectrum"]["gain_per_W_per_m"]
    assert gs["peak_gain_per_W_per_m"] == pytest.approx(max(gs["gain_per_W_per_m"]))
    assert {"quality_factor", "linewidth_MHz", "gain_peak_per_W_per_m"} <= set(r["lines"][0])

    r = run(_rod_cfg(tmp_path / "b", viscosity=True, viscosity_frequency_GHz=9.0))["brillouin"]
    assert r["method"]["used"] == "modal" and r["gain_spectrum"]["gain_per_W_per_m"] == r["spectrum"]["gain_modal_per_W_per_m"]

    r = run(_rod_cfg(tmp_path / "c", method="driven", driven={"points": 6, "per_line": 5}))["brillouin"]
    assert r["method"] == {"requested": "driven", "used": "driven", "reason": "requested", "label": "driven problem"}
    sd, gs = r["spectrum_driven"], r["gain_spectrum"]
    assert gs["frequency_GHz"] == sd["frequency_GHz"] and len(gs["frequency_GHz"]) >= 6
    Gd, Gl = np.array(sd["gain_per_W_per_m"]), np.array(sd["gain_lorentzian_per_W_per_m"])
    k = int(np.argmax(Gd))                                    # Hermitian: same peak (24 modes kept, so lines
    assert abs(Gd[k] - Gl[k]) < 1e-2 * Gd[k]                  # above them appear in the driven gain only)
    head = open(tmp_path / "c" / "brillouin_gain.csv").readline()
    assert head.strip() == "frequency_GHz,gain_driven_per_W_per_m"
    saved = json.load(open(tmp_path / "c" / "results.json"))
    assert saved["brillouin"]["method"]["used"] == "driven"


def test_api_gain(tmp_path):
    from test_brillouin_loss import _rod

    m = _rod(24)
    m.set(brillouin={"mechanical_q": None, "viscosity": True, "viscosity_frequency_GHz": 9.0,
                     "spectrum": {"start_GHz": 8.4, "stop_GHz": 8.7, "points": 801}})
    b = m.brillouin()
    res = b.run()
    g = b.gain(res, compare=True, driven_points=8)
    assert g.method == "modal" and g.requested == "auto" and set(g.curves) == {"energy", "modal", "driven"}
    assert g.warnings == []
    # 24 modes end near 8.65 GHz; the driven problem sees the line at 9.21 GHz, the modal sum cannot
    assert "highest acoustic mode solved" in b.gain(res, stop_GHz=9.5).warnings[0]
    f0, g0 = g.peak
    k = int(np.nanargmax([ln["gain_peak_per_W_per_m"] or 0 for ln in g.lines]))
    assert f0 == pytest.approx(g.lines[k]["frequency_GHz"], abs=2e-3)
    assert g.lines[k]["quality_factor"] > 10 and g.lines[k]["linewidth_MHz"] > 0
    fd, Gd = g.curves["driven"]
    assert np.abs(b.modal_spectrum(fd, res) - Gd).max() < 5e-3 * Gd.max()
    gd = b.gain(res, method="driven", driven_points=4)
    assert gd.method == "driven" and set(gd.curves) == {"driven"}
    d = g.to_dict()
    assert d["method"] == "modal" and isinstance(d["lines"][0]["residue_ratio"], list)
    g.plot(path=str(tmp_path / "gain.png"), log=True)
    assert os.path.getsize(tmp_path / "gain.png") > 1000


def test_ui_brillouin_input_and_results(tmp_path):
    from capivarax.ui import model as M
    from capivarax.ui import plots as P

    cfg = M.parse_input(M.DEFAULT_INPUT)
    cfg.setdefault("geometry", {})["pml"] = {"thickness": 1.0}
    b = M.brillouin_input(cfg, None, mechanical_q=None, method="driven", viscosity=True, pml=True, driven_points=51)
    assert b["geometry"]["pml"] == {"thickness": 1.0}
    assert b["brillouin"]["mechanical_q"] is None and b["brillouin"]["viscosity"] is True
    assert b["brillouin"]["method"] == "driven" and b["brillouin"]["driven"] == {"points": 51}
    assert not M.validate_input(b)
    b0 = M.brillouin_input(cfg, None)
    assert "pml" not in b0["geometry"] and "driven" not in b0["brillouin"] and b0["brillouin"]["method"] == "auto"

    # a results file with all three curves
    f = np.linspace(8, 9, 11).tolist()
    mode = {"acoustic_mode": 3, "frequency_GHz": 8.5, "family": "L", "gain_over_Qm_per_W_per_m": 1e-3,
            "gain_peak_per_W_per_m": 0.8, "mechanical_q": None, "mechanical_q_total": 120.0, "linewidth_MHz": 70.8,
            "gain_peak_biorthogonal_per_W_per_m": 1.5, "fano_asymmetry": 0.02,
            "overlap_N_per_W_per_m": {k: [0.1, 0.0] for k in ("total", "photoelastic", "roto_optic", "moving_boundary")}}
    data = {"physics": "brillouin", "name": "t", "optical": {"modes": []},
            "brillouin": {"modes": [mode], "loss": {"hermitian": False, "pml": True},
                          "spectrum": {"frequency_GHz": f, "gain_per_W_per_m": [0.1] * 11,
                                       "gain_modal_per_W_per_m": [0.2] * 11},
                          "spectrum_driven": {"frequency_GHz": f[:5], "gain_per_W_per_m": [0.3] * 5},
                          "method": {"requested": "auto", "used": "modal", "reason": "x", "label": "left/right modal sum"},
                          "warnings": ["Overlapping lines: ..."],
                          "gain_spectrum": {"peak_frequency_GHz": 8.5, "peak_gain_per_W_per_m": 1.5}}}
    p = tmp_path / "results.json"
    p.write_text(json.dumps(data))
    r = M.BrillouinResults(str(p))
    assert r.nonhermitian and r.method["used"] == "modal" and r.warnings and r.peak() == (8.5, 1.5)
    c = r.curves()
    assert set(c) == {"energy", "modal", "driven"} and len(c["driven"][0]) == 5
    row = r.rows()[0]
    assert row["Q"] == 120.0 and row["G_peak_LR_per_W_per_m"] == 1.5
    fig = P.gain_spectrum_figure(*c["modal"], r.rows(), curves=c, used="modal", peak_key="G_peak_LR_per_W_per_m")
    names = [t.name for t in fig.data]
    assert "left/right modal (used)" in names and "driven" in names
    assert [t for t in fig.data if t.name == "L"][0].y[0] == 1.5


def test_range_limits_the_lines_considered():
    an = _analysis([8.0, 16.0], [8.0, 600.0], [1.0, 0.3])
    assert choose_method("auto", gain_diagnostics(an, False, range_GHz=(7.5, 8.5)))[0] == "modal"
    assert choose_method("auto", gain_diagnostics(an, False, range_GHz=(7.5, 17.0)))[0] == "driven"
    w = gain_warnings("modal", gain_diagnostics(an, False), an, (7.5, 30.0))
    assert any("highest acoustic mode solved" in x for x in w)
    assert not any("highest" in x for x in gain_warnings("modal", gain_diagnostics(an, False), an, (7.5, 30.0),
                                                          check_top=False))
