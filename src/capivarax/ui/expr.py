"""Safe evaluation of field expressions such as ``abs(Ex)**2 + abs(Ey)**2`` or ``real(Ex*conj(Hy_b))``.

Only arithmetic, the listed functions and the field names are allowed (the expression is parsed
with :mod:`ast` and checked node by node; nothing else can run).

Names: ``Ex Ey Ez Hx Hy Hz`` (complex, H stored as Z0*H) of the selected mode; the same with the
suffix ``_b`` for a second mode; ``x``, ``y`` (um, 2D grids); ``pi``; shorthands ``E2`` = |E|^2,
``H2`` = |Z0 H|^2, ``Sz`` = 0.5 Re(Ex Hy* - Ey Hx*) and ``E2_b``, ``H2_b``, ``Sz_b``.
"""

from __future__ import annotations

import ast
import operator as op
from typing import Any

import numpy as np

__all__ = ["evaluate", "FUNCTIONS", "ExpressionError", "namespace"]

FUNCTIONS = {
    "abs": np.abs, "real": np.real, "imag": np.imag, "conj": np.conj, "angle": np.angle, "sqrt": np.sqrt,
    "exp": np.exp, "log": np.log, "log10": np.log10, "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "arctan2": np.arctan2, "maximum": np.maximum, "minimum": np.minimum, "sign": np.sign,
}
_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow}
_UN = {ast.UAdd: op.pos, ast.USub: op.neg}


class ExpressionError(ValueError):
    pass


def namespace(f: dict[str, np.ndarray], f_b: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    ns: dict[str, Any] = {"pi": np.pi}
    if "tri" in f:  # fields on the triangulation: x, y are per point already
        ns["x"], ns["y"] = f["x"], f["y"]
    else:
        X, Y = np.meshgrid(f["x"], f["y"])
        ns["x"], ns["y"] = X, Y

    def add(d: dict[str, np.ndarray], suf: str) -> None:
        for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            if k in d:
                ns[k + suf] = d[k]
        ns["E2" + suf] = np.abs(d["Ex"]) ** 2 + np.abs(d["Ey"]) ** 2 + np.abs(d["Ez"]) ** 2
        ns["H2" + suf] = np.abs(d["Hx"]) ** 2 + np.abs(d["Hy"]) ** 2 + np.abs(d["Hz"]) ** 2
        ns["Sz" + suf] = 0.5 * np.real(d["Ex"] * np.conj(d["Hy"]) - d["Ey"] * np.conj(d["Hx"]))

    add(f, "")
    if f_b is not None:
        if f_b["Ex"].shape != f["Ex"].shape:
            raise ExpressionError("the second mode is sampled on a different grid or mesh")
        add(f_b, "_b")
    return ns


def evaluate(expression: str, f: dict[str, np.ndarray], f_b: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Evaluate ``expression`` on sampled fields; returns a 2D array (possibly complex)."""
    ns = namespace(f, f_b)
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"syntax error: {e.msg}") from None

    def ev(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, complex)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in ns:
                return ns[n.id]
            if n.id.endswith("_b"):
                raise ExpressionError(f"{n.id}: choose a second mode (B) to use the _b fields")
            raise ExpressionError(f"unknown name {n.id!r}; available: {', '.join(sorted(k for k in ns))}")
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCTIONS and not n.keywords:
            return FUNCTIONS[n.func.id](*[ev(a) for a in n.args])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            raise ExpressionError(f"unknown function {n.func.id!r}; available: {', '.join(sorted(FUNCTIONS))}")
        raise ExpressionError("only numbers, field names, + - * / ** and the listed functions are allowed")

    with np.errstate(all="ignore"):
        val = ev(tree)
    shape = f["Ex"].shape
    return np.broadcast_to(np.asarray(val), shape).copy()
