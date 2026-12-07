"""Browser user interface for capivarax (Panel + Plotly).

The UI is a thin layer: it edits the same declarative input the CLI reads, runs
``capivarax mesh`` / ``capivarax run`` in a subprocess, and reads ``results.json``
and the sampled-field ``.npz`` files back.  Material and orientation previews call
:mod:`capivarax.materials` and :mod:`capivarax.rotations` directly.  No physics is
implemented here.

Start it with ``capivarax ui`` (or ``python -m capivarax.ui``).  The modules
:mod:`.model` and :mod:`.plots` do not import Panel, so they can be used from a
notebook or a different front end.
"""
