"""
plots.py
========
All the plotting for the web GUI.  Every function returns a data-URI string
("data:image/png;base64,...") that the browser can drop straight into an
<img> tag, or None when matplotlib is not installed - in that case the GUI
still shows the tables and prints a note instead of the figure.
"""

from __future__ import annotations

import base64
import io
import math

import numpy as np

try:  # matplotlib is optional: the tables work without it
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:  # pragma: no cover - only on a machine without matplotlib
    HAVE_MPL = False

C1, C2, C3 = "#2563eb", "#dc2626", "#059669"

if HAVE_MPL:
    plt.rcParams.update({
        "figure.dpi": 110,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    })


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _fig(w=6.0, h=3.4):
    return plt.subplots(figsize=(w, h))


def plot_interpolation(x, y, P, eval_x=None, eval_y=None):
    if not HAVE_MPL:
        return None
    xs = np.asarray(x, dtype=float)
    lo, hi = float(xs.min()), float(xs.max())
    pad = max(0.15 * (hi - lo), 0.1)
    grid = np.linspace(lo - pad, hi + pad, 400)
    fig, ax = _fig()
    ax.plot(grid, np.asarray(P(grid), dtype=float), color=C1, lw=1.8,
            label="interpolating polynomial P(x)")
    ax.plot(xs, np.asarray(y, dtype=float), "o", color=C2, ms=5,
            label="data points")
    if eval_x is not None and eval_y is not None:
        ax.plot([eval_x], [eval_y], "*", color=C3, ms=12,
                label=f"P({eval_x:g}) = {eval_y:.6g}")
        ax.axvline(eval_x, color=C3, ls=":", lw=1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Interpolating polynomial through the data points")
    ax.legend(fontsize=8)
    return _png(fig)


def plot_convergence(errors, label="error estimate", title="Convergence history",
                     ylabel="error estimate"):
    if not HAVE_MPL:
        return None
    errs = [max(float(e), 1e-18) for e in errors]
    fig, ax = _fig()
    ax.semilogy(range(1, len(errs) + 1), errs, "o-", color=C1, ms=3.5,
                label=label)
    ax.set_xlabel("iteration k")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _png(fig)


def plot_two_convergences(series, title, ylabel="residual"):
    """series = [(name, values), ...]"""
    if not HAVE_MPL:
        return None
    fig, ax = _fig()
    for (name, values), color, marker in zip(series, (C1, C2), ("o", "s")):
        vals = [max(float(v), 1e-18) for v in values]
        ax.semilogy(range(1, len(vals) + 1), vals, marker=marker, color=color,
                    ms=3.5, label=name)
    ax.set_xlabel("iteration k")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _png(fig)


def plot_function(f, a, b, n=None, method="trapezoidal", title=None):
    if not HAVE_MPL:
        return None
    grid = np.linspace(a, b, 500)
    try:
        values = np.asarray([float(f(t)) for t in grid], dtype=float)
    except Exception:
        return None
    fig, ax = _fig()
    ax.plot(grid, values, color=C1, lw=1.8, label="f(x)")
    if n:
        nodes = np.linspace(a, b, int(n) + 1)
        if method == "trapezoidal":
            for i in range(len(nodes) - 1):
                x0, x1 = nodes[i], nodes[i + 1]
                try:
                    y0, y1 = float(f(x0)), float(f(x1))
                except Exception:
                    continue
                ax.fill([x0, x0, x1, x1], [0, y0, y1, 0], color=C1, alpha=0.14,
                        edgecolor=C1, lw=0.6)
        else:
            ax.fill_between(grid, 0, values, color=C1, alpha=0.12)
        ax.plot(nodes, [float(f(t)) for t in nodes], "o", color=C2, ms=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title(title or "Integrand and the panels used")
    ax.legend(fontsize=8)
    return _png(fig)


def plot_curve_fit(x, y, params, model, title=None):
    if not HAVE_MPL:
        return None
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    grid = np.linspace(float(xs.min()), float(xs.max()), 300)
    a, b = params["a"], params["b"]
    if model == "linear":
        curve = a + b * grid
    elif model == "exponential":
        curve = a * np.exp(b * grid)
    elif model == "power":
        curve = a * np.power(grid, b)
    elif model == "logarithmic":
        curve = a + b * np.log(grid)
    else:
        curve = a * grid / (b + grid)
    fig, ax = _fig()
    ax.plot(xs, ys, "o", color=C1, ms=5, label="data")
    ax.plot(grid, curve, color=C2, lw=1.8, label="fitted curve")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title or "Least-squares fit")
    ax.legend(fontsize=8)
    return _png(fig)


def plot_bars(values, labels, title="Solution vector", ylabel="value"):
    if not HAVE_MPL:
        return None
    fig, ax = _fig()
    idx = np.arange(len(values))
    ax.bar(idx, values, color=C1)
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return _png(fig)


def plot_function_with_root(f, a, b, root=None, title="f(x) and the bracket"):
    if not HAVE_MPL:
        return None
    grid = np.linspace(a, b, 400)
    try:
        values = np.asarray([float(f(t)) for t in grid], dtype=float)
    except Exception:
        return None
    fig, ax = _fig()
    ax.plot(grid, values, color=C1, lw=1.8, label="f(x)")
    ax.axhline(0, color="black", lw=0.8)
    if root is not None:
        ax.plot([root], [0], "o", color=C2, ms=6, label=f"root ~ {root:.8g}")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _png(fig)
