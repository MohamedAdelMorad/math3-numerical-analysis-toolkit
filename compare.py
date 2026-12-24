"""
compare.py
==========
Runs every method against reference answers and writes the comparison
material used in the report:

    outputs/*.csv    one table per topic (accuracy, iterations, time, order)
    outputs/summary.json   the headline numbers
    figures/*.png    the comparison graphs and the explanatory figures

Run it with:   python compare.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import methods

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures")
OUT = os.path.join(BASE, "outputs")
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.autolayout": True,
})

C1, C2, C3, C4 = "#1f77b4", "#d62728", "#2ca02c", "#9467bd"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def timeit(fn, repeat=3):
    """Best wall-clock time of `repeat` runs, in milliseconds."""
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def write_csv(name, rows, fieldnames=None):
    path = os.path.join(OUT, name)
    if not rows:
        return path
    fields = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(v) for k, v in row.items()})
    return path


def _fmt(value):
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) < 1e-4 or abs(value) >= 1e5:
            return f"{value:.6e}"
        return f"{value:.10g}"
    return value


def savefig(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 1. Interpolation: Newton vs Lagrange
# ---------------------------------------------------------------------------

def experiment_interpolation():
    f = math.exp
    a, b = 0.0, 2.0
    test = np.linspace(a, b, 400)
    exact = np.array([f(t) for t in test])
    rows = []
    for n in (3, 4, 5, 6, 8, 10, 12):
        xs = list(np.linspace(a, b, n))
        ys = [f(t) for t in xs]

        t_newton = timeit(lambda: methods.newton_divided_differences(xs, ys))
        Pn = methods.newton_interpolate(xs, ys)
        t_eval_n = timeit(lambda: methods.newton_eval(xs, Pn.coefficients, test))

        t_lag_eval = timeit(lambda: methods.lagrange_eval(xs, ys, test))

        err_n = float(np.max(np.abs(np.asarray(Pn(test), float) - exact)))
        err_l = float(np.max(np.abs(np.asarray(
            methods.lagrange_eval(xs, ys, test), float) - exact)))
        rows.append({"n_points": n, "method": "Newton divided differences",
                     "max_error": err_n, "build_ms": t_newton,
                     "eval_400_points_ms": t_eval_n})
        rows.append({"n_points": n, "method": "Lagrange",
                     "max_error": err_l, "build_ms": 0.0,
                     "eval_400_points_ms": t_lag_eval})

    write_csv("interpolation_comparison.csv", rows)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ns = sorted({r["n_points"] for r in rows})
    for method, color, marker in (("Newton divided differences", C1, "o"),
                                  ("Lagrange", C2, "s")):
        ys = [next(r["max_error"] for r in rows
                   if r["n_points"] == n and r["method"] == method) for n in ns]
        ax.semilogy(ns, ys, marker=marker, color=color, label=method)
    ax.set_xlabel("number of interpolation points n")
    ax.set_ylabel("max |f(x) - P(x)| on [0, 2]")
    ax.set_title("Interpolation of e$^x$: error against the exact function")
    ax.legend()
    savefig(fig, "interpolation_error.png")
    return rows


def demo_interpolation():
    f = np.exp
    a, b = 0.0, 2.0
    xs_dense = np.linspace(a, b, 400)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(xs_dense, f(xs_dense), color="black", lw=2, label="f(x) = e$^x$")
    for n, color in ((4, C2), (10, C3)):
        xs = list(np.linspace(a, b, n))
        P = methods.newton_interpolate(xs, [float(f(t)) for t in xs])
        ax.plot(xs_dense, np.asarray(P(xs_dense), float), color=color, lw=1.4,
                label=f"Newton polynomial, n = {n}")
        ax.plot(xs, [float(f(t)) for t in xs], "o", color=color, ms=4)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("The same polynomial through 4 and 10 equally spaced points")
    ax.legend()
    savefig(fig, "interpolation_demo.png")


# ---------------------------------------------------------------------------
# 2 + 3. Root finding: bisection vs Newton vs secant
# ---------------------------------------------------------------------------

F_CUBIC = lambda x: x ** 3 - x - 2
DF_CUBIC = lambda x: 3 * x ** 2 - 1
ROOT_REF = methods.bisection(F_CUBIC, 1.0, 2.0, tol=1e-15, max_iter=200)["root"]


def experiment_root_finding():
    rows = []
    tol = 1e-10

    def run(name, fn, order_note):
        t0 = time.perf_counter()
        res = fn()
        elapsed = (time.perf_counter() - t0) * 1000.0
        rows.append({"method": name,
                     "root": res["root"],
                     "error_vs_reference": abs(res["root"] - ROOT_REF),
                     "f(root)": res["f_root"],
                     "iterations": res["iterations"],
                     "time_ms": elapsed,
                     "converged": res["converged"],
                     "convergence_order": order_note,
                     "note": res.get("note", "")})

    run("Bisection", lambda: methods.bisection(F_CUBIC, 1, 2, tol=tol, max_iter=200),
        "linear (p = 1)")
    run("Newton-Raphson", lambda: methods.newton_raphson(F_CUBIC, DF_CUBIC, 1.5,
                                                         tol=tol, max_iter=100),
        "quadratic (p = 2)")
    run("Secant", lambda: methods.secant(F_CUBIC, 1.0, 2.0, tol=tol, max_iter=100),
        "superlinear (p = 1.618)")
    write_csv("root_finding_comparison.csv", rows)

    # convergence figure: error against the reference root per iteration
    series = []
    series.append(("Bisection",
                   [abs(h["c"] - ROOT_REF) for h in
                    methods.bisection(F_CUBIC, 1, 2, tol=tol, max_iter=200)["history"]],
                   C1, "o"))
    series.append(("Newton-Raphson",
                   [abs(h["x_new"] - ROOT_REF) for h in
                    methods.newton_raphson(F_CUBIC, DF_CUBIC, 1.5, tol=tol)["history"]],
                   C2, "s"))
    series.append(("Secant",
                   [abs(h["x_new"] - ROOT_REF) for h in
                    methods.secant(F_CUBIC, 1.0, 2.0, tol=tol)["history"]],
                   C3, "^"))

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for name, errs, color, marker in series:
        ax.semilogy(range(1, len(errs) + 1), errs, marker=marker, color=color,
                    ms=4, label=name)
    ax.set_xlabel("iteration k")
    ax.set_ylabel("|x$_k$ - true root|")
    ax.set_title("Root of x$^3$ - x - 2 = 0: error against the true root")
    ax.legend()
    savefig(fig, "root_convergence.png")
    return rows


def demo_root():
    xs = np.linspace(0.8, 2.2, 400)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(xs, F_CUBIC(xs), color=C1, lw=2, label="f(x) = x$^3$ - x - 2")
    ax.axhline(0, color="black", lw=0.8)
    ax.plot([ROOT_REF], [0], "o", color=C2, ms=7,
            label=f"root x = {ROOT_REF:.9f}")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("The test function used for the root-finding comparison")
    ax.legend()
    savefig(fig, "root_demo.png")


# ---------------------------------------------------------------------------
# 4. Numerical integration
# ---------------------------------------------------------------------------

def experiment_integration():
    exact = 2.0                      # integral of sin(x) from 0 to pi
    f = math.sin
    a, b = 0.0, math.pi
    # multiples of 6, so that all three rules can use the same grid
    ns = [6, 12, 24, 48, 96, 192]
    rows = []
    per_method = {"Trapezoidal": [], "Simpson 1/3": [], "Simpson 3/8": []}

    for n in ns:
        t = timeit(lambda: methods.trapezoidal(f, a, b, n), repeat=2)
        r = methods.trapezoidal(f, a, b, n)
        rows.append({"method": "Trapezoidal", "n": n, "value": r["value"],
                     "abs_error": abs(r["value"] - exact), "time_ms": t})
        per_method["Trapezoidal"].append(abs(r["value"] - exact))

        t = timeit(lambda: methods.simpson_13(f, a, b, n), repeat=2)
        r = methods.simpson_13(f, a, b, n)
        rows.append({"method": "Simpson 1/3", "n": n, "value": r["value"],
                     "abs_error": abs(r["value"] - exact), "time_ms": t})
        per_method["Simpson 1/3"].append(abs(r["value"] - exact))

        t = timeit(lambda: methods.simpson_38(f, a, b, n), repeat=2)
        r = methods.simpson_38(f, a, b, n)
        rows.append({"method": "Simpson 3/8", "n": r["n"], "value": r["value"],
                     "abs_error": abs(r["value"] - exact), "time_ms": t})
        per_method["Simpson 3/8"].append(abs(r["value"] - exact))

    # empirical order of convergence p = log2(e(n) / e(2n))
    orders = {}
    for name, errs in per_method.items():
        ps = []
        for i in range(len(ns) - 1):
            if errs[i] > 0 and errs[i + 1] > 0:
                ps.append(math.log2(errs[i] / errs[i + 1]))
        orders[name] = ps[-1] if ps else float("nan")
        rows.append({"method": name, "n": "empirical order p",
                     "value": orders[name], "abs_error": "",
                     "time_ms": ""})
    write_csv("integration_comparison.csv", rows)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for (name, errs), color, marker in zip(per_method.items(), (C1, C2, C3),
                                           ("o", "s", "^")):
        ax.loglog(ns, errs, marker=marker, color=color, ms=4,
                  label=f"{name} (measured p = {orders[name]:.2f})")
    ref = np.array(ns, dtype=float)
    ax.loglog(ref, 1.0 / ref ** 2, "--", color="gray", lw=1, label="slope h$^2$")
    ax.loglog(ref, 1.0 / ref ** 4, ":", color="gray", lw=1, label="slope h$^4$")
    ax.set_xlabel("number of sub-intervals n")
    ax.set_ylabel("|approximation - 2|")
    ax.set_title("Integration of sin(x) on [0, pi]: error against n")
    ax.legend(fontsize=8)
    savefig(fig, "integration_error.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    xs = np.linspace(a, b, 200)
    ax.plot(xs, np.sin(xs), color="black", lw=2, label="sin(x)")
    n = 8
    h = (b - a) / n
    tx = np.linspace(a, b, n + 1)
    ax.fill_between(tx, 0, np.sin(tx), step=None, alpha=0.0)
    for i in range(n):
        ax.fill([tx[i], tx[i], tx[i + 1], tx[i + 1]],
                [0, math.sin(tx[i]), math.sin(tx[i + 1]), 0],
                color=C1, alpha=0.15, edgecolor=C1, lw=0.6)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Trapezoidal panels (n = 8) approximating the area under sin(x)")
    ax.legend()
    savefig(fig, "integration_demo.png")
    return rows, orders


# ---------------------------------------------------------------------------
# 5. Linear systems: Jacobi vs Gauss-Seidel
# ---------------------------------------------------------------------------

def make_diagonally_dominant(n, seed=11):
    rng = np.random.default_rng(seed)
    A = rng.uniform(-1, 1, size=(n, n))
    np.fill_diagonal(A, 0.0)
    row = np.abs(A).sum(axis=1)
    A = A + np.diag(row + 1.0)          # strictly diagonally dominant
    x_true = rng.uniform(-2, 2, size=n)
    return A, A @ x_true, x_true


def experiment_linear_systems():
    rows = []
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for n, color in ((5, C1), (10, C2), (20, C3)):
        A, b, x_true = make_diagonally_dominant(n, seed=10 + n)
        for name, fn, marker in (("Jacobi", methods.jacobi, "o"),
                                 ("Gauss-Seidel", methods.gauss_seidel, "s")):
            t = timeit(lambda: fn(A, b, tol=1e-10, max_iter=5000), repeat=2)
            res = fn(A, b, tol=1e-10, max_iter=5000)
            rows.append({"system_size": n, "method": name,
                         "iterations": res["iterations"],
                         "time_ms": t,
                         "residual": res["residual"],
                         "spectral_radius": res["spectral_radius"],
                         "max_error_vs_exact": float(np.max(np.abs(
                             res["solution"] - x_true))),
                         "converged": res["converged"]})
        # convergence history figure for the 20x20 system
        if n == 20:
            for name, fn, color2, marker in (("Jacobi", methods.jacobi, C1, "o"),
                                             ("Gauss-Seidel", methods.gauss_seidel, C2, "s")):
                res = fn(A, b, tol=1e-10, max_iter=5000)
                resids = [h["residual"] for h in res["history"]]
                ax.semilogy(range(1, len(resids) + 1), resids, marker=marker,
                            color=color2, ms=3, label=name)

    # direct solver for reference on the same 20x20 system
    A, b, x_true = make_diagonally_dominant(20, seed=30)
    t = timeit(lambda: np.linalg.solve(A, b), repeat=3)
    rows.append({"system_size": 20, "method": "numpy.linalg.solve (direct)",
                 "iterations": "-", "time_ms": t,
                 "residual": float(np.linalg.norm(A @ np.linalg.solve(A, b) - b, np.inf)),
                 "spectral_radius": "-", "max_error_vs_exact": 0.0,
                 "converged": True})
    write_csv("linear_systems_comparison.csv", rows)

    ax.set_xlabel("iteration k")
    ax.set_ylabel("residual ||Ax - b||$_\\infty$")
    ax.set_title("Jacobi vs Gauss-Seidel on a 20 x 20 diagonally dominant system")
    ax.legend()
    savefig(fig, "iterative_convergence.png")
    return rows


# ---------------------------------------------------------------------------
# 6. LU decomposition
# ---------------------------------------------------------------------------

def experiment_lu():
    rows = []
    rng = np.random.default_rng(5)
    for n in (10, 25, 50, 100, 200):
        A = rng.normal(size=(n, n))
        b = rng.normal(size=n)
        t_lu = timeit(lambda: methods.lu_solve(A, b), repeat=3)
        t_np = timeit(lambda: np.linalg.solve(A, b), repeat=3)
        res = methods.lu_solve(A, b)
        x_np = np.linalg.solve(A, b)
        rows.append({"n": n, "lu_time_ms": t_lu, "numpy_time_ms": t_np,
                     "residual": res["residual"],
                     "max_abs_difference_vs_numpy": float(np.max(np.abs(
                         res["solution"] - x_np))),
                     "det_lu": res["det"], "det_numpy": float(np.linalg.det(A))})
    write_csv("lu_comparison.csv", rows)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ns = [r["n"] for r in rows]
    ax.loglog(ns, [r["lu_time_ms"] for r in rows], "o-", color=C1,
              label="our Doolittle LU + solve")
    ax.loglog(ns, [r["numpy_time_ms"] for r in rows], "s--", color=C2,
              label="numpy.linalg.solve (LAPACK)")
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("time (ms)")
    ax.set_title("Cost of solving A x = b: LU vs LAPACK")
    ax.legend()
    savefig(fig, "lu_timing.png")
    return rows


# ---------------------------------------------------------------------------
# 7. Curve fitting
# ---------------------------------------------------------------------------

def experiment_curve_fitting():
    rng = np.random.default_rng(3)
    rows = []
    datasets = []

    x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    y = 3.0 * np.exp(0.5 * x) * (1 + rng.normal(0, 0.02, x.size))
    r = methods.nonlinear_fit(x, y, "exponential")
    rows.append({"model": "exponential  y = a e^(bx)", "true_a": 3.0,
                 "fitted_a": r["params"]["a"], "true_b": 0.5,
                 "fitted_b": r["params"]["b"], "r2": r["r2"], "rmse": r["rmse"]})
    datasets.append(("exponential", x, y, r))

    xp = np.array([1, 2, 3, 4, 5], dtype=float)
    yp = 2.5 * xp ** 1.8 * (1 + rng.normal(0, 0.02, xp.size))
    r = methods.nonlinear_fit(xp, yp, "power")
    rows.append({"model": "power  y = a x^b", "true_a": 2.5,
                 "fitted_a": r["params"]["a"], "true_b": 1.8,
                 "fitted_b": r["params"]["b"], "r2": r["r2"], "rmse": r["rmse"]})
    datasets.append(("power", xp, yp, r))

    xl = np.array([1, 2, 4, 8, 16], dtype=float)
    yl = 12.0 * xl / (4.0 + xl) * (1 + rng.normal(0, 0.02, xl.size))
    r = methods.nonlinear_fit(xl, yl, "saturation")
    rows.append({"model": "saturation  y = a x / (b + x)", "true_a": 12.0,
                 "fitted_a": r["params"]["a"], "true_b": 4.0,
                 "fitted_b": r["params"]["b"], "r2": r["r2"], "rmse": r["rmse"]})
    datasets.append(("saturation", xl, yl, r))

    xlin = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    ylin = 2.0 + 1.5 * xlin + rng.normal(0, 0.15, xlin.size)
    r = methods.linear_least_squares(xlin, ylin)
    rows.append({"model": "linear  y = a + b x", "true_a": 2.0,
                 "fitted_a": r["params"]["a"], "true_b": 1.5,
                 "fitted_b": r["params"]["b"], "r2": r["r2"], "rmse": r["rmse"]})
    datasets.append(("linear", xlin, ylin, r))

    write_csv("curve_fitting_comparison.csv", rows)

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.6))
    titles = {"linear": "linear: y = a + b x",
              "exponential": "exponential: y = a e$^{bx}$",
              "power": "power: y = a x$^b$",
              "saturation": "saturation: y = a x / (b + x)"}
    for ax, (model, xv, yv, res) in zip(axes.ravel(), datasets):
        order = np.argsort(xv)
        grid = np.linspace(xv.min(), xv.max(), 200)
        if model == "linear":
            curve = res["params"]["a"] + res["params"]["b"] * grid
        elif model == "exponential":
            curve = res["params"]["a"] * np.exp(res["params"]["b"] * grid)
        elif model == "power":
            curve = res["params"]["a"] * grid ** res["params"]["b"]
        else:
            curve = res["params"]["a"] * grid / (res["params"]["b"] + grid)
        ax.plot(xv[order], yv[order], "o", color=C1, ms=4, label="data")
        ax.plot(grid, curve, color=C2, lw=1.6,
                label=f"fit, R$^2$ = {res['r2']:.4f}")
        ax.set_title(titles[model], fontsize=9)
        ax.legend(fontsize=7)
    savefig(fig, "curve_fitting_models.png")
    return rows


# ---------------------------------------------------------------------------

def main():
    print("Running the comparison experiments...")
    interp = experiment_interpolation()
    demo_interpolation()
    roots = experiment_root_finding()
    demo_root()
    integ, orders = experiment_integration()
    linsys = experiment_linear_systems()
    lu = experiment_lu()
    fits = experiment_curve_fitting()

    summary = {
        "root_reference": ROOT_REF,
        "root_methods": {r["method"]: {"iterations": r["iterations"],
                                       "error": r["error_vs_reference"],
                                       "time_ms": r["time_ms"]} for r in roots},
        "integration_order": orders,
        "interpolation_best": {
            "n": interp[-1]["n_points"],
            "newton_error": interp[-2]["max_error"],
            "lagrange_error": interp[-1]["max_error"],
        },
        "linear_systems": [{"n": r["system_size"], "method": r["method"],
                            "iterations": r["iterations"],
                            "time_ms": r["time_ms"]} for r in linsys],
        "lu": [{"n": r["n"], "lu_ms": r["lu_time_ms"],
                "numpy_ms": r["numpy_time_ms"]} for r in lu],
        "curve_fits": [{"model": r["model"], "r2": r["r2"]} for r in fits],
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"  reference root of x^3 - x - 2 : {ROOT_REF:.15f}")
    for r in roots:
        print(f"  {r['method']:<16} iterations={r['iterations']:>3}  "
              f"error={r['error_vs_reference']:.2e}  time={r['time_ms']:.2f} ms")
    print("  empirical integration orders:",
          {k: round(v, 2) for k, v in orders.items()})
    print(f"  files written to {OUT} and {FIG}")


if __name__ == "__main__":
    main()
