"""
gui_web.py
==========
The interactive GUI of the project.

It is a local web application built only with the Python standard library:
a small HTTP server (http.server) serves an HTML/CSS/JavaScript page and a
JSON API.  The browser is the user interface, so nothing has to be installed
except numpy and matplotlib.

Every tab accepts the user's own input: their own function f(x), their own
interval, tolerance, initial guesses, matrix, vector or data points.  Nothing
is hard-coded to a fixed example (the "example" buttons only fill the boxes,
and the numbers can be edited freely).

Run:      python gui_web.py
Then open: http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np

import expr
import methods
import plots

BASE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(BASE, "web")

MIME = {".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".png": "image/png",
        ".ico": "image/x-icon"}


class UserError(ValueError):
    """An input problem that should be shown to the user, not a crash."""


# ---------------------------------------------------------------------------
# input helpers
# ---------------------------------------------------------------------------

def text(data, key, default=""):
    value = data.get(key, default)
    return "" if value is None else str(value).strip()


def number(data, key, default=None, label=None):
    raw = text(data, key)
    if raw == "":
        if default is None:
            raise UserError(f"{label or key} is required")
        return float(default)
    try:
        value = float(raw)
    except ValueError as exc:
        raise UserError(f"{label or key} must be a number") from exc
    if not math.isfinite(value):
        raise UserError(f"{label or key} must be a finite number")
    return value


def integer(data, key, default=None, label=None, minimum=None, maximum=None):
    value = number(data, key, default, label)
    if abs(value - round(value)) > 1e-9:
        raise UserError(f"{label or key} must be a whole number")
    value = int(round(value))
    if minimum is not None and value < minimum:
        raise UserError(f"{label or key} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise UserError(f"{label or key} must be at most {maximum}")
    return value


def fmt(value, digits=6):
    """Format a number for a table cell."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    if abs(v) < 1e-4 or abs(v) >= 1e6:
        return f"{v:.{digits - 1}e}"
    return f"{v:.{digits}g}"


def table(title, columns, rows):
    return {"title": title, "columns": columns,
            "rows": [[fmt(c) for c in row] for row in rows]}


def clean(obj):
    """Make an object JSON-safe (numpy types, NaN/Inf)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    return obj


def response(headline, summary=None, tables=None, notes=None, plots_list=None):
    return {"ok": True, "headline": headline, "summary": summary or [],
            "tables": tables or [], "notes": notes or [],
            "plots": [p for p in (plots_list or []) if p]}


# ---------------------------------------------------------------------------
# 1. interpolation
# ---------------------------------------------------------------------------

def do_interpolation(d):
    xs = expr.parse_numbers(d.get("x_values"), "x values")
    fx_text = text(d, "fx")
    y_raw = text(d, "y_values")
    if y_raw:
        ys = expr.parse_numbers(y_raw, "y values")
    elif fx_text:
        f = expr.compile_expression(fx_text)
        ys = [float(f(t)) for t in xs]
    else:
        raise UserError("enter the y values, or a function f(x) that generates them")
    if len(xs) != len(ys):
        raise UserError(f"you gave {len(xs)} x values but {len(ys)} y values")
    if len(xs) < 2:
        raise UserError("at least two data points are needed")
    if len(xs) > 12:
        raise UserError("this demo accepts at most 12 points (the table gets unreadable)")

    lo, hi = min(xs), max(xs)
    eval_at = number(d, "eval_at", default=(lo + hi) / 2.0, label="evaluation point")

    data = methods.newton_divided_differences(xs, ys)
    P_newton = methods.newton_interpolate(xs, ys)
    v_newton = float(P_newton(eval_at))
    v_lagrange = float(methods.lagrange_eval(xs, ys, eval_at))
    coeffs = data["coefficients"]

    rows = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        rows.append([i, x, y, coeffs[i]])
    tables = [table("Divided-difference coefficients (top row of the table)",
                    ["i", "x_i", "y_i = f(x_i)", "c_i (Newton coefficient)"], rows),
              table("Value at x = %s" % fmt(eval_at),
                    ["form", "P(x)"],
                    [["Newton (Horner)", v_newton],
                     ["Lagrange", v_lagrange],
                     ["|difference|", abs(v_newton - v_lagrange)]])]

    notes = [f"Degree of the interpolating polynomial: {len(xs) - 1}."]
    if fx_text:
        f = expr.compile_expression(fx_text)
        exact = float(f(eval_at))
        notes.append(f"Exact f({fmt(eval_at)}) = {fmt(exact)}; "
                     f"interpolation error = {fmt(abs(exact - v_newton))}.")
    if eval_at < lo or eval_at > hi:
        notes.append("The evaluation point lies outside the data range: "
                     "this is extrapolation and the error can grow quickly.")
    notes.append("Both forms build the same polynomial; Newton's form is "
                 "cheaper to extend and O(n) per evaluation with Horner's rule.")

    fig = plots.plot_interpolation(xs, ys, P_newton, eval_at, v_newton)
    return response(f"P({fmt(eval_at)}) = {fmt(v_newton, 10)}",
                    summary=[{"label": "Newton value", "value": fmt(v_newton, 10)},
                             {"label": "Lagrange value", "value": fmt(v_lagrange, 10)},
                             {"label": "points", "value": len(xs)},
                             {"label": "degree", "value": len(xs) - 1}],
                    tables=tables, notes=notes,
                    plots_list=[{"title": "Interpolating polynomial", "src": fig}])


# ---------------------------------------------------------------------------
# 2. bisection
# ---------------------------------------------------------------------------

def do_bisection(d):
    f = expr.compile_expression(text(d, "fx") or "x**3 - x - 2")
    a = number(d, "a", label="a")
    b = number(d, "b", label="b")
    tol = number(d, "tol", default=1e-6, label="tolerance")
    max_iter = integer(d, "max_iter", default=100, label="max iterations",
                       minimum=1, maximum=2000)
    if not (0 < tol < 1):
        raise UserError("the tolerance should be between 0 and 1 (for example 1e-6)")
    res = methods.bisection(f, a, b, tol=tol, max_iter=max_iter)

    rows = [[h["iteration"], h["a"], h["b"], h["c"], h["f(c)"], h["error_estimate"]]
            for h in res["history"]]
    shown = rows[:120]
    tables = [table("Iterations", ["k", "a", "b", "c = (a+b)/2", "f(c)",
                                   "error estimate (b-a)/2"], shown)]
    notes = [res.get("note", "")]
    if len(rows) > len(shown):
        notes.append(f"The table shows the first {len(shown)} of {len(rows)} iterations.")
    notes.append("Bisection always converges when f(a) and f(b) have opposite "
                 "signs, but only linearly: each step halves the interval.")
    expected = math.ceil(math.log2((b - a) / tol)) if b > a else 0
    notes.append(f"Theory predicts about log2((b-a)/tol) = {expected} iterations.")

    errs = [h["error_estimate"] for h in res["history"]]
    fig1 = plots.plot_function_with_root(f, a, b, res["root"])
    fig2 = plots.plot_convergence(errs, title="Bisection: interval width vs iteration",
                                  ylabel="(b-a)/2")
    digits = max(4, min(10, int(-math.log10(tol)) + 2))
    return response(f"root ~ {fmt(res['root'], digits)}",
                    summary=[{"label": "root", "value": fmt(res["root"], digits)},
                             {"label": "f(root)", "value": fmt(res["f_root"], 4)},
                             {"label": "iterations", "value": res["iterations"]},
                             {"label": "converged", "value": "yes" if res["converged"] else "no"}],
                    tables=tables, notes=notes,
                    plots_list=[{"title": "f(x) and the root", "src": fig1},
                                {"title": "Convergence", "src": fig2}])


# ---------------------------------------------------------------------------
# 3. open methods: secant and Newton-Raphson
# ---------------------------------------------------------------------------

def do_open(d):
    method = text(d, "method") or "newton"
    f = expr.compile_expression(text(d, "fx") or "x**3 - x - 2")
    tol = number(d, "tol", default=1e-8, label="tolerance")
    max_iter = integer(d, "max_iter", default=50, label="max iterations",
                       minimum=1, maximum=500)
    if not (0 < tol < 1):
        raise UserError("the tolerance should be between 0 and 1 (for example 1e-8)")

    if method == "secant":
        x0 = number(d, "x0", default=1.0, label="x0")
        x1 = number(d, "x1", default=2.0, label="x1")
        res = methods.secant(f, x0, x1, tol=tol, max_iter=max_iter)
        rows = [[h["iteration"], h["x0"], h["x1"], h["x_new"], h["f(x_new)"],
                 h["error_estimate"]] for h in res["history"]]
        tables = [table("Iterations", ["k", "x(k-1)", "x(k)", "x(k+1)",
                                       "f(x(k+1))", "|step|"], rows)]
        order = "superlinear, order about 1.618 (the golden ratio)"
    else:
        x0 = number(d, "x0", default=1.5, label="x0")
        df_text = text(d, "dfx")
        df = expr.compile_expression(df_text) if df_text else None
        res = methods.newton_raphson(f, df, x0, tol=tol, max_iter=max_iter)
        rows = [[h["iteration"], h["x"], h["f(x)"], h["f'(x)"], h["x_new"],
                 h["error_estimate"]] for h in res["history"]]
        tables = [table("Iterations", ["k", "x(k)", "f(x)", "f'(x)", "x(k+1)",
                                       "|step|"], rows)]
        order = "quadratic (order 2)" if df is not None else \
                "quadratic, with a numerical derivative"
    notes = [res.get("note", ""), f"Convergence order: {order}."]
    if method != "secant":
        notes.append("The derivative is taken from the f'(x) box when you fill "
                     "it, otherwise by a central difference.")
    errs = [h["error_estimate"] for h in res["history"]]
    lo, hi = (x0, x1) if method == "secant" else (x0 - 1, x0 + 1)
    fig1 = plots.plot_function_with_root(f, min(lo, res["root"]) - 0.5,
                                         max(hi, res["root"]) + 0.5, res["root"])
    fig2 = plots.plot_convergence(errs, title="Step size vs iteration",
                                  ylabel="|x(k+1) - x(k)|")
    return response(f"root ~ {fmt(res['root'], 12)}",
                    summary=[{"label": "root", "value": fmt(res["root"], 12)},
                             {"label": "f(root)", "value": fmt(res["f_root"], 4)},
                             {"label": "iterations", "value": res["iterations"]},
                             {"label": "converged", "value": "yes" if res["converged"] else "no"}],
                    tables=tables, notes=notes,
                    plots_list=[{"title": "f(x) and the root", "src": fig1},
                                {"title": "Convergence", "src": fig2}])


# ---------------------------------------------------------------------------
# 4. numerical integration
# ---------------------------------------------------------------------------

def do_integration(d):
    f = expr.compile_expression(text(d, "fx") or "sin(x)")
    a = number(d, "a", default=0.0, label="a")
    b = number(d, "b", default=math.pi, label="b")
    n = integer(d, "n", default=8, label="n (sub-intervals)", minimum=1, maximum=200000)
    method = text(d, "method") or "trapezoidal"

    runners = {"trapezoidal": methods.trapezoidal,
               "simpson13": methods.simpson_13,
               "simpson38": methods.simpson_38}
    labels = {"trapezoidal": "Trapezoidal", "simpson13": "Simpson 1/3",
              "simpson38": "Simpson 3/8"}
    if method != "all" and method not in runners:
        raise UserError("choose trapezoidal, simpson13, simpson38 or all")

    if method == "all":
        rows = []
        for key, fn in runners.items():
            r = fn(f, a, b, n)
            rows.append([labels[key], r["n"], fmt(r["h"], 6), fmt(r["value"], 10),
                         r["order"]])
        tables = [table("All three rules with n = %d" % n,
                        ["rule", "n used", "h", "integral", "order"], rows)]
        main = runners["simpson13"](f, a, b, n)
        headline = f"Simpson 1/3 = {fmt(main['value'], 10)}"
        notes = ["Compare the values: the Simpson rules should agree to many "
                 "digits on a smooth function, the trapezoidal rule less so."]
    else:
        r = runners[method](f, a, b, n)
        main = r
        headline = f"integral ~ {fmt(r['value'], 12)}"
        rows = [[labels[method], r["n"], fmt(r["h"], 6), fmt(r["value"], 10),
                 r["order"]]]
        tables = [table("Result", ["rule", "n used", "h", "integral", "order"], rows)]
        notes = [r.get("note", "")]

    # refinement study: n, 2n, 4n, 8n with the selected rule
    key = "simpson13" if method == "all" else method
    refine = []
    nn = max(1, int(n))
    for factor in (1, 2, 4, 8):
        r = runners[key](f, a, b, nn * factor)
        refine.append([nn * factor, fmt(r["h"], 6), fmt(r["value"], 10),
                       fmt(abs(r["value"] - main["value"]), 4)])
    tables.append(table(f"Refinement study ({labels[key]})",
                        ["n", "h", "integral", "|change from previous|"], refine))

    notes.append("Trapezoidal rule is O(h^2); both Simpson rules are O(h^4), "
                 "so doubling n cuts their error by about 16.")
    fig = plots.plot_function(f, a, b, n if method != "all" else n, 
                              "trapezoidal" if key == "trapezoidal" else "simpson")
    return response(headline,
                    summary=[{"label": "integral", "value": fmt(main["value"], 12)},
                             {"label": "h", "value": fmt(main["h"], 6)},
                             {"label": "n used", "value": main["n"]},
                             {"label": "method", "value": labels[key]}],
                    tables=tables, notes=notes,
                    plots_list=[{"title": "Integrand and panels", "src": fig}])


# ---------------------------------------------------------------------------
# 5. iterative linear systems
# ---------------------------------------------------------------------------

def do_linear_systems(d):
    A = expr.parse_matrix(d.get("A"), "matrix A")
    b = expr.parse_numbers(d.get("b"), "vector b")
    if len(A) != len(A[0]):
        raise UserError("A must be square")
    if len(A) != len(b):
        raise UserError(f"A is {len(A)}x{len(A[0])} but b has {len(b)} entries")
    method = text(d, "method") or "gauss_seidel"
    tol = number(d, "tol", default=1e-10, label="tolerance")
    max_iter = integer(d, "max_iter", default=500, label="max iterations",
                       minimum=1, maximum=20000)
    x0_raw = text(d, "x0")
    x0 = expr.parse_numbers(x0_raw, "initial guess") if x0_raw else None

    if method == "jacobi":
        res = methods.jacobi(A, b, tol=tol, max_iter=max_iter, x0=x0)
        name = "Jacobi"
    else:
        res = methods.gauss_seidel(A, b, tol=tol, max_iter=max_iter, x0=x0)
        name = "Gauss-Seidel"

    x = np.asarray(res["solution"], dtype=float)
    exact = np.linalg.solve(np.asarray(A, float), np.asarray(b, float))
    rows = [[i + 1, v] for i, v in enumerate(x)]
    tables = [table("Solution vector", ["i", "x_i"], rows),
              table("Iteration history",
                    ["k", "residual ||Ax-b||inf", "step ||x(k)-x(k-1)||inf"],
                    [[h["iteration"], h["residual"], h["step"]]
                     for h in res["history"][:200]])]
    dominant = methods.is_diagonally_dominant(A)
    notes = [res["note"],
             "The matrix is " + ("strictly diagonally dominant, so both methods "
                                 "are guaranteed to converge."
                                 if dominant else
                                 "NOT diagonally dominant: convergence is not guaranteed."),
             f"Estimated spectral radius of the iteration matrix: "
             f"{fmt(res['spectral_radius'], 4)} (convergence needs < 1).",
             f"Difference from numpy.linalg.solve: "
             f"{fmt(float(np.max(np.abs(x - exact))), 4)}."]
    fig = plots.plot_convergence([h["residual"] for h in res["history"]],
                                 label="residual ||Ax-b||inf",
                                 title=f"{name}: residual vs iteration",
                                 ylabel="||Ax - b||inf")
    return response(f"x = [{', '.join(fmt(v, 6) for v in x)}]",
                    summary=[{"label": "iterations", "value": res["iterations"]},
                             {"label": "residual", "value": fmt(res["residual"], 4)},
                             {"label": "converged", "value": "yes" if res["converged"] else "no"},
                             {"label": "spectral radius",
                              "value": fmt(res["spectral_radius"], 4)}],
                    tables=tables, notes=notes,
                    plots_list=[{"title": "Convergence", "src": fig}])


# ---------------------------------------------------------------------------
# 6. LU decomposition
# ---------------------------------------------------------------------------

def do_lu(d):
    A = expr.parse_matrix(d.get("A"), "matrix A")
    b = expr.parse_numbers(d.get("b"), "vector b")
    if len(A) != len(A[0]):
        raise UserError("A must be square")
    if len(A) != len(b):
        raise UserError(f"A is {len(A)}x{len(A[0])} but b has {len(b)} entries")
    if len(A) > 12:
        raise UserError("this demo shows matrices up to 12x12")

    res = methods.lu_solve(A, b)
    n = len(A)
    L, U = res["L"], res["U"]
    l_rows = [[i + 1] + list(L[i]) for i in range(n)]
    u_rows = [[i + 1] + list(U[i]) for i in range(n)]
    x_rows = [[i + 1, b[i], res["solution"][i]] for i in range(n)]
    resid = np.asarray(A, float) @ np.asarray(res["solution"], float) - np.asarray(b, float)

    tables = [table("L (unit lower triangular)",
                    ["i"] + [f"column {j+1}" for j in range(n)], l_rows),
              table("U (upper triangular)",
                    ["i"] + [f"column {j+1}" for j in range(n)], u_rows),
              table("Solution and check", ["i", "b_i", "x_i"], x_rows),
              table("Verification A x - b", ["i", "residual component"],
                    [[i + 1, v] for i, v in enumerate(resid)])]
    notes = [f"Partial pivoting swapped {len(res['swaps'])} row(s).",
             f"det(A) = product of the diagonal of U with the sign of the "
             f"permutation = {fmt(res['det'], 8)}.",
             "Once L and U are known, each extra right-hand side costs only two "
             "triangular solves (O(n^2))."]
    fig = plots.plot_bars(res["solution"], [f"x{i+1}" for i in range(n)],
                          title="Solution vector")
    return response(f"x = [{', '.join(fmt(v, 8) for v in res['solution'])}]",
                    summary=[{"label": "residual", "value": fmt(res["residual"], 4)},
                             {"label": "det(A)", "value": fmt(res["det"], 8)},
                             {"label": "row swaps", "value": len(res["swaps"])},
                             {"label": "size", "value": f"{n}x{n}"}],
                    tables=tables, notes=notes,
                    plots_list=[{"title": "Solution", "src": fig}])


# ---------------------------------------------------------------------------
# 7. curve fitting
# ---------------------------------------------------------------------------

def do_curve_fitting(d):
    x = expr.parse_numbers(d.get("x_values"), "x values")
    y = expr.parse_numbers(d.get("y_values"), "y values")
    if len(x) != len(y):
        raise UserError(f"you gave {len(x)} x values but {len(y)} y values")
    if len(x) < 2:
        raise UserError("at least two data points are needed")
    model = text(d, "model") or "linear"
    if model not in methods.CURVE_MODELS:
        raise UserError("unknown model")

    res = methods.fit_curve(x, y, model)
    a, b = res["params"]["a"], res["params"]["b"]
    rows = [[xi, yi, yh, yi - yh] for xi, yi, yh in zip(x, y, res["y_hat"])]
    tables = [table("Data and residuals",
                    ["x", "y", "y fit", "residual y - y_fit"], rows)]
    notes = [res.get("note", ""),
             f"Model: {res['formula']} with a = {fmt(a, 8)}, b = {fmt(b, 8)}.",
             f"Coefficient of determination R\u00b2 = {fmt(res['r2'], 6)}; "
             f"RMSE = {fmt(res['rmse'], 6)}."]
    if model != "linear":
        notes.append("The nonlinear model was linearised, fitted by least "
                     "squares in the transformed variables, then converted back.")
    predict_at = text(d, "predict_at")
    if predict_at:
        px = number(d, "predict_at", label="prediction point")
        if model == "linear":
            py = a + b * px
        elif model == "exponential":
            py = a * math.exp(b * px)
        elif model == "power":
            py = a * px ** b
        elif model == "logarithmic":
            py = a + b * math.log(px)
        else:
            py = a * px / (b + px)
        tables.append(table(f"Prediction at x = {fmt(px)}", ["x", "fitted y"],
                            [[px, py]]))
        notes.append(f"Prediction outside the data range is an extrapolation.")
    fig = plots.plot_curve_fit(x, y, res["params"], model)
    return response(f"R\u00b2 = {fmt(res['r2'], 6)}",
                    summary=[{"label": "a", "value": fmt(a, 8)},
                             {"label": "b", "value": fmt(b, 8)},
                             {"label": "R\u00b2", "value": fmt(res["r2"], 6)},
                             {"label": "RMSE", "value": fmt(res["rmse"], 6)}],
                    tables=tables, notes=notes,
                    plots_list=[{"title": "Data and fitted curve", "src": fig}])


TOPICS = {
    "interpolation": do_interpolation,
    "bisection": do_bisection,
    "open": do_open,
    "integration": do_integration,
    "linear_systems": do_linear_systems,
    "lu": do_lu,
    "curve_fitting": do_curve_fitting,
}


def compute(payload):
    topic = str(payload.get("topic", "")).strip()
    handler = TOPICS.get(topic)
    if handler is None:
        raise UserError(f"unknown topic '{topic}'")
    try:
        return handler(payload)
    except methods.NumericalError as exc:
        raise UserError(str(exc)) from exc
    except expr.FunctionError as exc:
        raise UserError(str(exc)) from exc


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "NumericalToolkit/1.0"

    def log_message(self, fmt_str, *args):
        if os.environ.get("GUI_VERBOSE"):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt_str % args))

    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        body = json.dumps(clean(obj), ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._file("index.html")
        if path == "/api/health":
            return self._json(200, {"ok": True, "topics": list(TOPICS)})
        if path.startswith("/static/"):
            return self._file(os.path.basename(path), subdir="")
        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        return self._send(404, b"not found", "text/plain; charset=utf-8")

    def _file(self, name, subdir=""):
        safe = os.path.basename(name)
        full = os.path.join(WEB, subdir, safe)
        if not os.path.isfile(full):
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        with open(full, "rb") as fh:
            body = fh.read()
        ctype = MIME.get(os.path.splitext(safe)[1], "application/octet-stream")
        return self._send(200, body, ctype)

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/compute":
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > 512 * 1024:
            return self._json(400, {"ok": False, "error": "empty or oversized request"})
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return self._json(400, {"ok": False, "error": "the request was not valid JSON"})
        try:
            result = compute(payload)
        except UserError as exc:
            return self._json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:  # never crash the server on one bad input
            return self._json(500, {"ok": False,
                                    "error": f"unexpected error: {type(exc).__name__}: {exc}"})
        return self._json(200, result)


def serve(port=8000, host="127.0.0.1", open_browser=True, tries=20):
    httpd = None
    for candidate in range(port, port + tries):
        try:
            httpd = ThreadingHTTPServer((host, candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        raise SystemExit(f"could not bind a port in {port}..{port + tries - 1}")
    url = f"http://{host}:{port}/"
    print("Numerical Analysis Toolkit")
    print(f"  serving on {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped")
    finally:
        httpd.server_close()


def main():
    parser = argparse.ArgumentParser(description="Local web GUI for the "
                                                 "numerical analysis project")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open a browser window automatically")
    args = parser.parse_args()
    serve(args.port, args.host, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
