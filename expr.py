"""
expr.py
=======
A small, safe mathematical expression parser used by the GUI and the tests.

The user types a function such as  "sin(x) + x**2 - 1"  and the text is turned
into a callable.  Raw input is NEVER passed to eval()/exec():

  * the text is parsed with ast.parse in "eval" mode,
  * the syntax tree is checked against a strict allow-list of node types,
  * the tree is then walked by our own interpreter (_eval), which knows only
    the operators + - * / ** and a handful of math functions.

Anything else (attribute access, indexing, imports, lambdas, comparisons,
strings, names that are not x or a known constant) raises FunctionError.
"""

from __future__ import annotations

import ast
import math

import numpy as np


class FunctionError(ValueError):
    """Raised when the typed expression is not a valid, allowed formula."""


MAX_LENGTH = 300          # characters
MAX_NODES = 120           # syntax-tree nodes
MAX_EXPONENT = 200.0      # keeps x**1e9 from hanging the browser

_FUNCTIONS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "ln": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs,
}

_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
    ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
    ast.USub, ast.UAdd,
)


def _check_tree(tree):
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > MAX_NODES:
            raise FunctionError("the formula is too long or too deeply nested")
        if not isinstance(node, _ALLOWED_NODES):
            raise FunctionError(
                f"'{type(node).__name__}' is not allowed in a formula")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise FunctionError("only plain function names are allowed")
            if node.func.id not in _FUNCTIONS:
                raise FunctionError(
                    f"unknown function '{node.func.id}' - allowed: "
                    + ", ".join(sorted(_FUNCTIONS)))
            if node.keywords:
                raise FunctionError("function keywords are not allowed")
        if isinstance(node, ast.Name):
            if node.id not in _FUNCTIONS and node.id not in _CONSTANTS and node.id != "x":
                raise FunctionError(
                    f"unknown name '{node.id}' - the only variable is x")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise FunctionError("only numeric constants are allowed")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            right = node.right
            if isinstance(right, ast.Constant) and abs(float(right.value)) > MAX_EXPONENT:
                raise FunctionError(
                    f"an exponent larger than {MAX_EXPONENT:g} is not allowed")


def _eval(node, x):
    if isinstance(node, ast.Expression):
        return _eval(node.body, x)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "x":
            return x
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise FunctionError(f"unknown name '{node.id}'")
    if isinstance(node, ast.UnaryOp):
        val = _eval(node.operand, x)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.BinOp):
        left = _eval(node.left, x)
        right = _eval(node.right, x)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
        raise FunctionError("unsupported operator")
    if isinstance(node, ast.Call):
        func = _FUNCTIONS[node.func.id]
        if len(node.args) != 1:
            raise FunctionError(f"{node.func.id}() takes exactly one argument")
        return func(_eval(node.args[0], x))
    raise FunctionError("unsupported expression element")


def compile_expression(text, variable="x"):
    """Turn a typed formula into a callable f(x). Works on scalars and arrays."""
    if text is None:
        raise FunctionError("no formula was given")
    text = str(text).strip()
    if not text:
        raise FunctionError("the formula is empty")
    if len(text) > MAX_LENGTH:
        raise FunctionError(f"the formula is longer than {MAX_LENGTH} characters")
    if "^" in text:
        # a friendly hint: Python uses ** for powers
        raise FunctionError("use ** for powers, not ^ (for example x**2)")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise FunctionError(f"syntax error in the formula: {exc.msg}") from exc
    _check_tree(tree)

    def f(value):
        return _eval(tree, value)

    f.source = text
    return f


def derivative(text, h=None):
    """Numerical derivative of a typed formula (central difference)."""
    f = compile_expression(text) if isinstance(text, str) else text

    def df(value):
        step = h if h else 1e-7 * max(1.0, abs(float(value)))
        return (f(value + step) - f(value - step)) / (2 * step)

    return df


def parse_numbers(text, name="values"):
    """Parse "1, 2, 3" or "1 2 3" or newline-separated numbers into a list."""
    if isinstance(text, (list, tuple)):
        return [float(v) for v in text]
    raw = str(text or "").replace(";", ",").replace("\n", ",").replace("\t", ",")
    parts = [p for chunk in raw.split(",") for p in chunk.split()]
    if not parts:
        raise FunctionError(f"{name}: no numbers were given")
    try:
        return [float(p) for p in parts]
    except ValueError as exc:
        bad = next((p for p in parts if not _is_number(p)), parts[0])
        raise FunctionError(f"{name}: '{bad}' is not a number") from exc


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def parse_matrix(text, name="matrix"):
    """Parse rows separated by newlines or ';', numbers by commas/spaces."""
    if isinstance(text, (list, tuple)):
        rows = text
    else:
        raw = str(text or "").strip()
        if not raw:
            raise FunctionError(f"{name}: no numbers were given")
        rows = [r for r in raw.replace(";", "\n").split("\n") if r.strip()]
    matrix = [parse_numbers(r, name) for r in rows]
    width = len(matrix[0])
    if any(len(r) != width for r in matrix):
        raise FunctionError(f"{name}: every row must have the same number of values")
    return matrix
