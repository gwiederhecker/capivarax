"""A Plotly pane that reports right-clicks on data points and shows a small inset over the plot.

Plotly has no right-click event, so this wraps a :class:`panel.pane.Plotly` in a small
:class:`panel.custom.JSComponent`: on ``contextmenu`` it reads the point Plotly is hovering
(``gd._hoverdata``), suppresses the browser menu, and sends ``{"points": [...], "x": .., "y": ..}``
to Python, where ``on_point`` is called.  The ``inset`` child is drawn as a floating card at the
click position while ``open`` is true; its close button sets ``open`` back to false.
"""

from __future__ import annotations

from typing import Any, Callable

import param
from panel.custom import Child, JSComponent


class ContextClickPlot(JSComponent):
    plot = Child()
    inset = Child()
    open = param.Boolean(default=False)
    inset_x = param.Number(default=0)
    inset_y = param.Number(default=0)
    inset_width = param.Integer(default=400)

    _esm = r"""
function findPlotly(root) {
  // Panel renders its panes inside shadow roots: walk them to the plotly graph div
  const stack = [root];
  while (stack.length) {
    const n = stack.pop();
    if (n.classList && n.classList.contains("js-plotly-plot")) return n;
    if (n.shadowRoot) stack.push(n.shadowRoot);
    for (const c of (n.children || [])) stack.push(c);
  }
  return null;
}

export function render({ model, el }) {
  const wrap = document.createElement("div");
  wrap.style.position = "relative";
  wrap.style.width = "100%";
  const plot = model.get_child("plot");
  wrap.appendChild(plot);
  const box = document.createElement("div");
  box.className = "cx-inset";
  Object.assign(box.style, {
    position: "absolute", zIndex: 20, background: "white", border: "1px solid #c9d1dc",
    borderRadius: "8px", boxShadow: "0 6px 22px rgba(20,30,50,0.22)", padding: "4px 6px 6px 6px",
    display: "none", boxSizing: "border-box",
  });
  const close = document.createElement("button");
  close.textContent = "×";
  close.title = "Close (Esc)";
  Object.assign(close.style, {
    position: "absolute", top: "2px", right: "6px", zIndex: 2, border: "none", background: "transparent",
    fontSize: "18px", lineHeight: "18px", cursor: "pointer", color: "#555",
  });
  close.addEventListener("click", () => { model.open = false; });
  box.appendChild(close);
  box.appendChild(model.get_child("inset"));
  wrap.appendChild(box);
  el.appendChild(wrap);

  const place = () => {
    const W = wrap.clientWidth || 600, H = wrap.clientHeight || 480;
    const w = Math.min(model.inset_width, W - 8);
    box.style.width = w + "px";
    let x = model.inset_x + 14, y = model.inset_y - 40;
    if (x + w > W) x = model.inset_x - w - 14;  // left of the point when there is no room on the right
    box.style.left = Math.max(4, Math.min(x, W - w - 4)) + "px";
    const h = box.offsetHeight || 360;
    box.style.top = Math.max(4, Math.min(y, H - h - 4)) + "px";
  };
  const show = () => {
    box.style.display = model.open ? "block" : "none";
    if (model.open) place();
  };
  model.on("open", show);
  model.on(["inset_x", "inset_y", "inset_width"], show);
  model.on("inset", show);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && model.open) model.open = false; });

  wrap.addEventListener("contextmenu", (e) => {
    if (box.contains(e.target) || e.composedPath().includes(box)) return;  // the inset keeps the normal menu
    const gd = findPlotly(plot);
    const hd = gd && gd._hoverdata;
    if (!hd || !hd.length) return;  // not on a point: keep the normal browser menu
    e.preventDefault();
    const r = wrap.getBoundingClientRect();
    const points = hd.map((p) => ({
      curveNumber: p.curveNumber, pointNumber: p.pointNumber, x: p.x, y: p.y,
      customdata: p.customdata === undefined ? null : p.customdata,
      name: p.data && p.data.name,
    }));
    model.send_msg({ points: points, x: e.clientX - r.left, y: e.clientY - r.top });
  });
}
"""

    def __init__(self, on_point: Callable[[dict[str, Any]], None] | None = None, **params: Any):
        super().__init__(**params)
        self._on_point = on_point

    def _handle_msg(self, msg: Any) -> None:
        if not isinstance(msg, dict) or not msg.get("points"):
            return
        self.inset_x, self.inset_y = float(msg.get("x", 0)), float(msg.get("y", 0))
        if self._on_point is not None:
            self._on_point(msg)
