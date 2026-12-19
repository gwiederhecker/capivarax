"""Folder watching: the UI picks up inputs and results that scripts (capivarax.builder) or the CLI write."""

import json
import os

import pytest

from capivarax.builder import Model, rect
from capivarax.ui import model as M
from capivarax.ui import watch as W


def _model(name="guide", w=1.0):
    m = Model(name)
    m.domain(rect(4.0, 3.0), "Air")
    m.add("core", rect(w, 0.5), "Si3N4")
    m.mesh(size=0.3)
    m.set(wavelength=1.55)
    return m


def _touch_later(path, ds=2):
    """Move a file's mtime forward, so a rewrite in the same clock tick still counts as a change."""
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + ds * 1_000_000_000))


def _settle(w):
    """Two scans: a file is reported once its signature has been stable for one scan."""
    a = w.scan()
    b = w.scan()
    out = W.Changes()
    for k in ("new_inputs", "changed_inputs", "removed_inputs", "new_results", "sweep_results"):
        getattr(out, k).extend(getattr(a, k) + getattr(b, k))
    return out


def _results(path, name="t", neff=2.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = {"index": 0, "wavelength_um": 1.55, "neff": [neff, 0.0], "group_index": 2.1,
            "beta_per_um": [6.28 / 1.55 * neff, 0]}
    with open(path, "w") as fh:
        json.dump({"name": name, "solves": [{"driver": "fixed_wavelength", "wavelength_um": 1.55, "modes": [mode]}],
                   "mesh": {"num_cells": 10}}, fh)


def test_watcher_inputs_and_results(tmp_path):
    (tmp_path / "environment.yml").write_text("name: x\ndependencies: [python]\n")  # YAML, not an input
    (tmp_path / "notes.yaml").write_text("a: 1\n")  # no geometry block: not an input
    _model("old").save(str(tmp_path / "old.yaml"))
    w = W.FolderWatcher(str(tmp_path))
    assert not w.scan()  # baseline
    assert w.inputs == [str(tmp_path / "old.yaml")]

    # a script saves a new input (YAML and JSON both count)
    _model("new").save(str(tmp_path / "new.yaml"))
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "j.json").write_text(json.dumps(_model("j").to_dict()))
    ch = _settle(w)
    assert sorted(ch.new_inputs) == sorted([str(tmp_path / "new.yaml"), str(tmp_path / "sub" / "j.json")])
    assert not ch.changed_inputs and not ch.new_results
    assert not _settle(w)  # reported once

    # rewritten
    _model("new", w=1.2).save(str(tmp_path / "new.yaml"))
    _touch_later(tmp_path / "new.yaml")
    assert _settle(w).changed_inputs == [str(tmp_path / "new.yaml")]

    # a run: results.json under out/ is a result, the input copy under runs/ is not an input
    _results(str(tmp_path / "out" / "results.json"))
    run = tmp_path / "runs" / "20261219_guide"
    run.mkdir(parents=True)
    _model().save(str(run / "input.yaml"))
    _results(str(run / "out" / "results.json"))
    ch = _settle(w)
    assert sorted(ch.new_results) == sorted([str(tmp_path / "out" / "results.json"), str(run / "out" / "results.json")])
    assert not ch.new_inputs

    # sweep points are reported apart, so the app refreshes the sweep instead of loading every point
    sw = tmp_path / "runs" / "20261219_guide_sweep"
    (sw / "p0000").mkdir(parents=True)
    (sw / "sweep.json").write_text("{}")
    _results(str(sw / "p0000" / "out" / "results.json"))
    ch = _settle(w)
    assert ch.sweep_results == [str(sw / "p0000" / "out" / "results.json")] and not ch.new_results

    os.remove(tmp_path / "old.yaml")
    assert w.scan().removed_inputs == [str(tmp_path / "old.yaml")]


def test_watcher_waits_until_a_file_is_stable(tmp_path):
    w = W.FolderWatcher(str(tmp_path))
    w.scan()
    _model().save(str(tmp_path / "a.yaml"))
    assert not w.scan()  # just appeared: not yet
    with open(tmp_path / "a.yaml", "a") as fh:  # still being written
        fh.write("# more\n")
    assert not w.scan()
    assert w.scan().new_inputs == [str(tmp_path / "a.yaml")]
    # a half-written file that does not parse is not an input yet
    (tmp_path / "b.yaml").write_text("geometry: {domain: [1, 2\n")
    assert not _settle(w)
    _model().save(str(tmp_path / "b.yaml"))
    _touch_later(tmp_path / "b.yaml")
    assert _settle(w).new_inputs == [str(tmp_path / "b.yaml")]


def test_acknowledge_hides_own_writes(tmp_path):
    w = W.FolderWatcher(str(tmp_path))
    w.scan()
    _model().save(str(tmp_path / "a.yaml"))
    w.acknowledge(str(tmp_path / "a.yaml"))
    assert not _settle(w)


# ------------------------------------------------------------------------------------------ app
@pytest.fixture
def app(tmp_path):
    pytest.importorskip("panel")
    from capivarax.ui.app import App

    a = App(str(tmp_path), poll_s=0.5)
    a.view()
    return a


def _poll(a):
    a._poll_folder()
    a._poll_folder()


def test_app_opens_new_input_and_reloads_clean_file(app, tmp_path):
    assert not app._dirty()
    _model("from script").save(str(tmp_path / "s.yaml"))
    _poll(app)
    assert app.input_path == str(tmp_path / "s.yaml")
    assert app.cfg["name"] == "from script" and "from script" in app.editor.value
    assert "saved" in app.fo_file.object and list(app.fo_inputs.options) == ["s.yaml"]
    # the script changes the geometry; no edits here, so it reloads
    _model("from script", w=1.3).save(str(tmp_path / "s.yaml"))
    _touch_later(tmp_path / "s.yaml")
    _poll(app)
    assert M.region_list(app.cfg)[-1]["width"] == 1.3
    assert not app.fo_alert.visible


def test_app_never_drops_unsaved_edits(app, tmp_path):
    _model("s").save(str(tmp_path / "s.yaml"))
    _poll(app)
    edited = M.parse_input(app.editor.value)
    edited["wavelength"] = 1.31
    app.editor.value = M.dump_input(edited)  # an edit in the browser
    assert app._dirty() and "unsaved edits" in app.fo_file.object

    _model("s", w=1.4).save(str(tmp_path / "s.yaml"))  # the script writes the same file
    _touch_later(tmp_path / "s.yaml")
    _poll(app)
    assert app.cfg["wavelength"] == 1.31  # untouched
    assert app.fo_alert.visible and app._pending == ("reload", str(tmp_path / "s.yaml"))

    # a new input from a script is not opened over the edits either
    _model("other").save(str(tmp_path / "other.yaml"))
    _poll(app)
    assert app.cfg["wavelength"] == 1.31 and app.input_path == str(tmp_path / "s.yaml")

    app._resolve_pending(discard=False)  # keep mine
    assert app.cfg["wavelength"] == 1.31 and not app.fo_alert.visible
    app._request_open(str(tmp_path / "s.yaml"))  # explicit open asks too
    assert app._pending == ("open", str(tmp_path / "s.yaml"))
    app._resolve_pending(discard=True)
    assert app.cfg["wavelength"] == 1.55 and M.region_list(app.cfg)[-1]["width"] == 1.4
    assert not app._dirty()


def test_app_save_and_save_as(app, tmp_path):
    app._save_input("mine")  # the default input, into the folder
    p = tmp_path / "mine.yaml"
    assert p.exists() and app.input_path == str(p) and not app._dirty()
    assert M.parse_input(p.read_text()) == app.cfg
    _poll(app)
    assert not app.fo_alert.visible and "opened" not in app.fo_log.object  # own write is not news
    app._save_input("mine.yaml")  # same file: allowed (it is the open one)
    app._save_input("../escape.yaml")
    assert not (tmp_path.parent / "escape.yaml").exists() and "inside the folder" in app.fo_log.object
    (tmp_path / "taken.yaml").write_text("x: 1\n")
    app._save_input("taken.yaml")
    assert (tmp_path / "taken.yaml").read_text() == "x: 1\n"  # never overwrites another file

    edited = dict(app.cfg, wavelength=1.31)
    app.editor.value = M.dump_input(edited)
    assert app._dirty()
    app._save_input()
    assert M.parse_input(p.read_text())["wavelength"] == 1.31 and not app._dirty()


def test_app_loads_new_results_and_switches_folder(app, tmp_path):
    _results(str(tmp_path / "out" / "results.json"), name="scripted")
    _poll(app)
    assert app.results is not None and app.results.name == "scripted"
    assert "new results" in app.fo_log.object

    other = tmp_path / "elsewhere"
    other.mkdir()
    _model("there").save(str(other / "there.yaml"))
    app.fo_browse.value = "elsewhere"  # browsing moves the path field only
    assert app.fo_path.value == str(other) and app.workspace == str(tmp_path)
    app._set_folder(app.fo_path.value)
    assert app.workspace == str(other) and app.watcher.folder == str(other)
    assert list(app.fo_inputs.options) == ["there.yaml"]
    assert app.cfg["name"] != "there"  # listed, not opened: it was there already
    app._set_folder(str(tmp_path / "nope"))
    assert app.workspace == str(other) and "not a folder" in app.fo_log.object


def test_app_watch_off_and_lock(tmp_path):
    pytest.importorskip("panel")
    from capivarax.ui.app import App

    a = App(str(tmp_path), watch=False, lock_folder=True)
    a.view()
    assert a.fo_path.disabled and a.fo_use.disabled
    _model("s").save(str(tmp_path / "s.yaml"))
    _poll(a)
    assert a.input_path is None  # not watching
    a._poll_folder(force=True)  # Check now
    assert a.input_path == str(tmp_path / "s.yaml")


def test_cli_ui_options():
    from capivarax import cli

    seen = {}

    def fake_serve(**kw):
        seen.update(kw)

    import capivarax.ui.app as appmod

    pytest.importorskip("panel")
    orig = appmod.serve
    appmod.serve = fake_serve
    try:
        assert cli.main(["ui", "--folder", "/tmp", "--no-watch", "--poll", "3", "--lock-folder", "--no-browser"]) == 0
    finally:
        appmod.serve = orig
    assert seen["workspace"] == "/tmp" and seen["watch"] is False and seen["poll_s"] == 3.0
    assert seen["lock_folder"] is True and seen["show"] is False


def test_app_follows_a_script_saving_another_input_again(app, tmp_path):
    _model("a").save(str(tmp_path / "a.yaml"))
    _model("b").save(str(tmp_path / "b.yaml"))
    _poll(app)
    app._request_open(str(tmp_path / "a.yaml"))
    assert app.cfg["name"] == "a"
    _model("b", w=1.7).save(str(tmp_path / "b.yaml"))  # the script for b runs again
    _touch_later(tmp_path / "b.yaml")
    _poll(app)
    assert app.input_path == str(tmp_path / "b.yaml") and M.region_list(app.cfg)[-1]["width"] == 1.7
