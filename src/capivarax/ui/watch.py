"""Watch a folder for input files and results written by scripts, the CLI or another UI session.

Polling only (``os.scandir`` and file signatures), so it needs no extra dependency and behaves the same
on Linux, macOS, WSL and network or synced folders where change notifications are unreliable.  Like the
rest of ``capivarax.ui.model`` this module has no Panel import: the app calls :meth:`FolderWatcher.scan`
from a periodic callback and decides what to do with the :class:`Changes` it returns.

A file is reported once its signature (modification time and size) has been the same for two consecutive
scans, so a file that is still being written (a large ``results.json``, an editor saving in two steps)
is not read half-written.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import yaml

INPUT_EXTENSIONS = (".yaml", ".yml", ".json")
#: files that are never inputs, whatever they contain
NOT_INPUTS = {"results.json", "sweep.json", "package.json", "environment.yml", "environment.yaml", "mkdocs.yml"}
#: directories that hold outputs or tooling, not inputs written by a person or a script
SKIP_DIRS = {"runs", "node_modules", "__pycache__", "site-packages"}
#: files larger than this are not opened to check whether they are inputs
MAX_INPUT_BYTES = 2_000_000

Signature = tuple[int, int]  # (mtime_ns, size)


def signature(path: str) -> Signature | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def read_input_text(path: str) -> str:
    """The text of an input file as YAML (a JSON input is converted)."""
    with open(path, encoding="utf-8") as fh:
        txt = fh.read()
    if path.lower().endswith(".json"):
        txt = yaml.safe_dump(json.loads(txt), sort_keys=False, default_flow_style=None, width=100)
    return txt


def is_input_file(path: str) -> bool:
    """A capivarax input: a YAML/JSON mapping with a ``geometry`` block (results and configs are not)."""
    name = os.path.basename(path)
    if name in NOT_INPUTS or not name.lower().endswith(INPUT_EXTENSIONS) or name.startswith("."):
        return False
    try:
        if os.path.getsize(path) > MAX_INPUT_BYTES:
            return False
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh) if name.lower().endswith(".json") else yaml.safe_load(fh)
    except Exception:  # noqa: BLE001  (unreadable, half-written or not YAML: not an input, for now)
        return False
    return isinstance(data, dict) and isinstance(data.get("geometry"), dict)


def list_subfolders(folder: str) -> list[str]:
    """Visible subfolders of ``folder``, sorted by name (for the folder browser)."""
    try:
        with os.scandir(folder) as it:
            return sorted((e.name for e in it if e.is_dir() and not e.name.startswith(".")), key=str.lower)
    except OSError:
        return []


@dataclass
class Changes:
    """What changed since the previous scan (paths are absolute)."""

    new_inputs: list[str] = field(default_factory=list)
    changed_inputs: list[str] = field(default_factory=list)
    removed_inputs: list[str] = field(default_factory=list)
    new_results: list[str] = field(default_factory=list)  # new or rewritten results.json, outside sweeps
    sweep_results: list[str] = field(default_factory=list)  # results.json of parameter-sweep points

    def __bool__(self) -> bool:
        return any((self.new_inputs, self.changed_inputs, self.removed_inputs, self.new_results, self.sweep_results))


class FolderWatcher:
    """Poll ``folder`` for input files (to ``input_depth`` levels, not inside ``runs/`` or output folders)
    and ``results.json`` files (to ``results_depth`` levels, as the results lists do).

    The first :meth:`scan` takes the baseline and reports nothing; later scans report what appeared,
    changed or disappeared since.
    """

    def __init__(self, folder: str, input_depth: int = 2, results_depth: int = 4):
        self.folder = os.path.abspath(folder)
        self.input_depth = input_depth
        self.results_depth = results_depth
        self._reported: dict[str, Signature] = {}  # signature last reported (or taken as baseline)
        self._seen: dict[str, Signature] = {}  # signature at the previous scan
        self._is_input: dict[str, tuple[Signature, bool]] = {}  # cache of is_input_file per signature
        self._started = False
        self.inputs: list[str] = []  # current input files, newest first
        self.scans = 0

    # ---------------------------------------------------------------- walking
    def _walk(self) -> tuple[dict[str, Signature], dict[str, Signature], set[str]]:
        inputs: dict[str, Signature] = {}
        results: dict[str, Signature] = {}
        sweep_dirs: set[str] = set()
        root = self.folder
        for dirpath, dirnames, filenames in os.walk(root):
            depth = 0 if dirpath == root else dirpath[len(root):].count(os.sep)
            if depth >= self.results_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
            if "sweep.json" in filenames:
                sweep_dirs.add(dirpath)
            if "results.json" in filenames:
                p = os.path.join(dirpath, "results.json")
                sig = signature(p)
                if sig:
                    results[p] = sig
            rel_parts = os.path.relpath(dirpath, root).split(os.sep) if dirpath != root else []
            if depth >= self.input_depth or any(part in SKIP_DIRS or part.startswith(".") for part in rel_parts) \
                    or "results.json" in filenames:
                continue
            for fn in filenames:
                if fn.lower().endswith(INPUT_EXTENSIONS) and fn not in NOT_INPUTS and not fn.startswith("."):
                    p = os.path.join(dirpath, fn)
                    sig = signature(p)
                    if sig and self._input_cached(p, sig):
                        inputs[p] = sig
        return inputs, results, sweep_dirs

    def _input_cached(self, path: str, sig: Signature) -> bool:
        hit = self._is_input.get(path)
        if hit and hit[0] == sig:
            return hit[1]
        ok = is_input_file(path)
        self._is_input[path] = (sig, ok)
        return ok

    # ---------------------------------------------------------------- scanning
    def scan(self) -> Changes:
        """Look at the folder once and return what changed (nothing on the first call)."""
        self.scans += 1
        ch = Changes()
        if not os.path.isdir(self.folder):
            return ch
        inputs, results, sweep_dirs = self._walk()
        current = {**inputs, **results}
        self.inputs = sorted(inputs, key=lambda p: inputs[p][0], reverse=True)
        if not self._started:
            self._started = True
            self._reported = dict(current)
            self._seen = dict(current)
            return ch
        for p, sig in current.items():
            if self._reported.get(p) == sig:
                continue
            if self._seen.get(p) != sig:  # still changing (or just appeared): wait one more scan
                continue
            is_new = p not in self._reported
            self._reported[p] = sig
            if p in results:
                in_sweep = any(p.startswith(d + os.sep) for d in sweep_dirs)
                (ch.sweep_results if in_sweep else ch.new_results).append(p)
            else:
                (ch.new_inputs if is_new else ch.changed_inputs).append(p)
        for p in list(self._reported):
            if p not in current:
                del self._reported[p]
                if not p.endswith(os.sep + "results.json"):
                    ch.removed_inputs.append(p)
        self._seen = dict(current)
        for lst in (ch.new_inputs, ch.changed_inputs, ch.new_results, ch.sweep_results):
            lst.sort(key=lambda p: current[p][0], reverse=True)
        return ch

    def acknowledge(self, path: str) -> None:
        """Take the file's present state as known (after the app wrote it itself), so it is not reported."""
        p = os.path.abspath(path)
        sig = signature(p)
        if sig:
            self._reported[p] = sig
            self._seen[p] = sig
