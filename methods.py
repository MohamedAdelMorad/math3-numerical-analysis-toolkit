"""
methods.py
==========
Numerical methods for the Math 3 project (Numerical Analysis).

This module is deliberately independent of the GUI: every routine takes plain
Python / NumPy data and returns plain dictionaries, so the same code is used by
the web GUI (gui_web.py), the comparison script (compare.py) and the unit tests.

Topics covered
--------------
1. Interpolation ............ Newton divided differences, Lagrange
2. Nonlinear equations ...... Bisection
3. Open methods ............. Secant, Newton-Raphson
4. Numerical integration .... Trapezoidal, Simpson 1/3, Simpson 3/8
5. Linear systems ........... Jacobi, Gauss-Seidel
6. LU decomposition ......... Doolittle with partial pivoting
7. Curve fitting ............ Linear least squares + nonlinear by linearization

Author: Mohamed Adel Morad - group project, Faculty of Computers and AI.
"""

from __future__ import annotations

import math

import numpy as np


class NumericalError(Exception):
    """Raised when a method cannot proceed (bad input, divergence, no bracket)."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _as_float_array(values, name="data"):
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise NumericalError(f"{name} must be a list of numbers") from exc
    if arr.size == 0:
        raise NumericalError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise NumericalError(f"{name} contains a value that is not finite")
    return arr


def _as_matrix(A, name="A"):
    try:
        M = np.asarray(A, dtype=float)
    except (TypeError, ValueError) as exc:
        raise NumericalError(f"{name} must be a rectangular matrix of numbers") from exc
    if M.ndim != 2 or M.size == 0:
        raise NumericalError(f"{name} must be a 2-D matrix")
    if not np.all(np.isfinite(M)):
        raise NumericalError(f"{name} contains a value that is not finite")
    return M


def _safe_call(f, t):
    """Evaluate f at t and reject NaN / infinity."""
    try:
        value = f(t)
    except ZeroDivisionError as exc:
        raise NumericalError(f"f({t:g}) divides by zero") from exc
    except (ValueError, OverflowError) as exc:
        raise NumericalError(f"f({t:g}) could not be evaluated: {exc}") from exc
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise NumericalError("f(x) did not return a single number") from exc
    if not math.isfinite(value):
        raise NumericalError(f"f({t:g}) is not a finite number")
    return value


# ===========================================================================
# 1. INTERPOLATION
# ===========================================================================

def newton_divided_differences(x, y):
    """Build the Newton divided-difference table and return the coefficients.

    The interpolating polynomial is

        P(t) = c0 + c1 (t-x0) + c2 (t-x0)(t-x1) + ...

    where c0..cn are the top row of the divided-difference table.
    Cost: O(n^2) operations, stored in an n x n table.
    """
    x = _as_float_array(x, "x values")
    y = _as_float_array(y, "y values")
    if x.size != y.size:
        raise NumericalError("x and y must have the same number of values")
    if x.size < 2:
        raise NumericalError("at least two data points are required")
    if np.unique(x).size != x.size:
        raise NumericalError("x values must be distinct")

    n = x.size
    table = np.zeros((n, n), dtype=float)
    table[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            dx = x[i + j] - x[i]
            if dx == 0:
                raise NumericalError("two x values are equal")
            table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / dx
    coeffs = table[0, :].copy()
    return {"coefficients": coeffs, "table": table, "x": x, "y": y}


def newton_eval(x, coeffs, t):
    """Evaluate the Newton form with Horner's rule (O(n) per point)."""
    x = np.asarray(x, dtype=float).ravel()
    coeffs = np.asarray(coeffs, dtype=float).ravel()
    t_arr = np.asarray(t, dtype=float)
    result = np.full(t_arr.shape, coeffs[-1], dtype=float)
    for k in range(len(coeffs) - 2, -1, -1):
        result = result * (t_arr - x[k]) + coeffs[k]
    return result


def newton_interpolate(x, y):
    """Return a callable P(t) built with Newton divided differences."""
    data = newton_divided_differences(x, y)
    coeffs, xa = data["coefficients"], data["x"]

    def P(t):
        return newton_eval(xa, coeffs, t)

    P.coefficients = coeffs
    P.table = data["table"]
    return P


def lagrange_eval(x, y, t):
    """Evaluate the Lagrange interpolating polynomial at t (scalar or array)."""
    x = _as_float_array(x, "x values")
    y = _as_float_array(y, "y values")
    if x.size != y.size:
        raise NumericalError("x and y must have the same number of values")
    if x.size < 2:
        raise NumericalError("at least two data points are required")
    if np.unique(x).size != x.size:
        raise NumericalError("x values must be distinct")

    t_arr = np.asarray(t, dtype=float)
    total = np.zeros(t_arr.shape, dtype=float)
    for i in range(x.size):
        term = np.full(t_arr.shape, y[i], dtype=float)
        for j in range(x.size):
            if i != j:
                term = term * (t_arr - x[j]) / (x[i] - x[j])
        total = total + term
    return total


def lagrange_interpolate(x, y):
    """Return a callable P(t) built with Lagrange basis polynomials."""
    xa, ya = _as_float_array(x, "x values"), _as_float_array(y, "y values")

    def P(t):
        return lagrange_eval(xa, ya, t)

    return P


def interpolation_error(f_exact, P, a, b, samples=200):
    """Max |f_exact(t) - P(t)| over [a, b] (used for the comparison tables)."""
    ts = np.linspace(a, b, samples)
    exact = np.array([float(f_exact(t)) for t in ts])
    approx = np.asarray(P(ts), dtype=float)
    return float(np.max(np.abs(exact - approx)))


# ===========================================================================
# 2. BISECTION
# ===========================================================================

def bisection(f, a, b, tol=1e-6, max_iter=100):
    """Bracketing method: halve [a, b] until the interval is smaller than tol.

    Requires f(a) and f(b) with opposite signs. Guaranteed to converge, but
    only linearly: the error is halved at every step, so about
    log2((b-a)/tol) iterations are needed.
    """
    if not (tol > 0):
        raise NumericalError("tolerance must be positive")
    if max_iter < 1:
        raise NumericalError("max_iter must be at least 1")
    a, b = float(a), float(b)
    if b <= a:
        raise NumericalError("the interval must satisfy b > a")
    fa, fb = _safe_call(f, a), _safe_call(f, b)
    if fa == 0.0:
        return {"root": a, "iterations": 0, "history": [], "converged": True,
                "f_root": 0.0, "error_estimate": 0.0,
                "note": f"f(a) = 0, so a = {a:g} is an exact root"}
    if fb == 0.0:
        return {"root": b, "iterations": 0, "history": [], "converged": True,
                "f_root": 0.0, "error_estimate": 0.0,
                "note": f"f(b) = 0, so b = {b:g} is an exact root"}
    if fa * fb > 0:
        raise NumericalError(
            "f(a) and f(b) have the same sign: no bracket, bisection cannot start")

    history = []
    c, fc = a, fa
    converged = False
    width = (b - a) / 2.0
    for k in range(1, int(max_iter) + 1):
        c = 0.5 * (a + b)
        fc = _safe_call(f, c)
        width = (b - a) / 2.0
        history.append({"iteration": k, "a": a, "b": b, "c": c,
                        "f(c)": fc, "error_estimate": width})
        if fc == 0.0 or width < tol:
            converged = True
            break
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return {"root": c, "iterations": k, "history": history,
            "converged": converged, "f_root": fc, "error_estimate": width,
            "note": ("interval width is below the tolerance"
                     if converged else
                     "maximum number of iterations reached before the tolerance")}


# ===========================================================================
# 3. OPEN METHODS
# ===========================================================================

def newton_raphson(f, df, x0, tol=1e-8, max_iter=50):
    """x_{n+1} = x_n - f(x_n)/f'(x_n).  Quadratic convergence near a root.

    If df is None the derivative is approximated by a central difference,
    which keeps the method usable when the user only types f(x).
    """
    if not (tol > 0):
        raise NumericalError("tolerance must be positive")
    x = float(x0)
    history = []
    converged = False
    note = "maximum number of iterations reached"
    for k in range(1, int(max_iter) + 1):
        fx = _safe_call(f, x)
        if df is None:
            h = 1e-7 * max(1.0, abs(x))
            fp = (_safe_call(f, x + h) - _safe_call(f, x - h)) / (2 * h)
        else:
            try:
                fp = float(df(x))
            except (TypeError, ValueError, ZeroDivisionError) as exc:
                raise NumericalError(f"f'(x) could not be evaluated: {exc}") from exc
        if not math.isfinite(fp):
            raise NumericalError(f"f'({x:g}) is not finite")
        if fp == 0.0:
            raise NumericalError(
                f"f'({x:g}) = 0: the tangent is horizontal, Newton cannot continue")
        x_new = x - fx / fp
        step = abs(x_new - x)
        history.append({"iteration": k, "x": x, "f(x)": fx, "f'(x)": fp,
                        "x_new": x_new, "error_estimate": step})
        if step < tol or abs(fx) < tol:
            x = x_new
            converged = True
            note = "step size is below the tolerance"
            break
        if not math.isfinite(x_new) or abs(x_new) > 1e150:
            raise NumericalError("Newton iteration diverged")
        x = x_new
    return {"root": x, "iterations": k, "history": history,
            "converged": converged, "f_root": _safe_call(f, x),
            "error_estimate": history[-1]["error_estimate"] if history else 0.0,
            "note": note}


def secant(f, x0, x1, tol=1e-8, max_iter=50):
    """Secant method: a Newton step with the derivative replaced by a secant.

    No derivative is needed, and the convergence order is the golden ratio
    (about 1.618) - slower than Newton, faster than bisection.
    """
    if not (tol > 0):
        raise NumericalError("tolerance must be positive")
    x_prev, x_curr = float(x0), float(x1)
    if x_prev == x_curr:
        raise NumericalError("the two initial guesses must be different")
    f_prev = _safe_call(f, x_prev)
    f_curr = _safe_call(f, x_curr)
    history = []
    converged = False
    note = "maximum number of iterations reached"
    for k in range(1, int(max_iter) + 1):
        denom = f_curr - f_prev
        if denom == 0.0:
            raise NumericalError(
                "f(x0) = f(x1): the secant line is horizontal, the method stops")
        x_new = x_curr - f_curr * (x_curr - x_prev) / denom
        f_new = _safe_call(f, x_new)
        step = abs(x_new - x_curr)
        history.append({"iteration": k, "x0": x_prev, "x1": x_curr,
                        "x_new": x_new, "f(x_new)": f_new,
                        "error_estimate": step})
        if step < tol or abs(f_new) < tol:
            x_curr = x_new
            f_curr = f_new
            converged = True
            note = "step size is below the tolerance"
            break
        if not math.isfinite(x_new) or abs(x_new) > 1e150:
            raise NumericalError("the secant iteration diverged")
        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_new, f_new
    return {"root": x_curr, "iterations": k, "history": history,
            "converged": converged, "f_root": f_curr,
            "error_estimate": history[-1]["error_estimate"] if history else 0.0,
            "note": note}


# ===========================================================================
# 4. NUMERICAL INTEGRATION
# ===========================================================================

def _integration_grid(f, a, b, n):
    if not (n >= 1):
        raise NumericalError("n must be a positive integer")
    if b <= a:
        raise NumericalError("the interval must satisfy b > a")
    h = (b - a) / n
    xs = [a + i * h for i in range(n + 1)]
    fs = [_safe_call(f, x) for x in xs]
    return h, xs, fs


def trapezoidal(f, a, b, n=100):
    """Composite trapezoidal rule: error O(h^2)."""
    h, xs, fs = _integration_grid(f, a, b, int(n))
    total = fs[0] + fs[-1] + 2.0 * sum(fs[1:-1])
    value = h * total / 2.0
    return {"value": value, "n": int(n), "h": h,
            "formula": "h/2 * [f0 + 2(f1+...+fn-1) + fn]",
            "order": 2}


def simpson_13(f, a, b, n=100):
    """Composite Simpson 1/3 rule: needs an even number of sub-intervals."""
    n = int(n)
    if n % 2 != 0:
        n += 1  # silently use the next even count and say so in the note
        note = f"n was odd, so n = {n} was used (Simpson 1/3 needs an even n)"
    else:
        note = "n is even, as Simpson 1/3 requires"
    h, xs, fs = _integration_grid(f, a, b, n)
    total = fs[0] + fs[-1]
    total += 4.0 * sum(fs[1:-1:2])
    total += 2.0 * sum(fs[2:-1:2])
    value = h * total / 3.0
    return {"value": value, "n": n, "h": h,
            "formula": "h/3 * [f0 + 4(odd) + 2(even) + fn]",
            "order": 4, "note": note}


def simpson_38(f, a, b, n=99):
    """Composite Simpson 3/8 rule: needs n to be a multiple of 3."""
    n = int(n)
    if n % 3 != 0:
        n += 3 - (n % 3)
        note = f"n was not a multiple of 3, so n = {n} was used"
    else:
        note = "n is a multiple of 3, as Simpson 3/8 requires"
    h, xs, fs = _integration_grid(f, a, b, n)
    total = fs[0] + fs[-1]
    for i in range(1, n):
        total += (3.0 if i % 3 != 0 else 2.0) * fs[i]
    value = 3.0 * h * total / 8.0
    return {"value": value, "n": n, "h": h,
            "formula": "3h/8 * [f0 + 3f1 + 3f2 + 2f3 + ... + fn]",
            "order": 4, "note": note}


# ===========================================================================
# 5. ITERATIVE METHODS FOR LINEAR SYSTEMS
# ===========================================================================

def _check_system(A, b):
    A = _as_matrix(A, "A")
    b = _as_float_array(b, "b")
    if A.shape[0] != A.shape[1]:
        raise NumericalError("A must be square")
    if A.shape[0] != b.size:
        raise NumericalError("A and b have incompatible sizes")
    return A, b


def _spectral_radius(M):
    try:
        return float(max(abs(np.linalg.eigvals(M))))
    except np.linalg.LinAlgError:
        return float("nan")


def _iteration_matrix(A, method):
    D = np.diag(np.diag(A))
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    if method == "jacobi":
        return -np.linalg.solve(D, L + U)
    return -np.linalg.solve(D + L, U)


def jacobi(A, b, tol=1e-10, max_iter=500, x0=None):
    """Jacobi iteration: x_i^(k+1) uses only values from step k."""
    A, b = _check_system(A, b)
    n = b.size
    if np.any(np.diag(A) == 0):
        raise NumericalError("A has a zero on the diagonal: Jacobi cannot start")
    x = np.zeros(n) if x0 is None else _as_float_array(x0, "x0").copy()
    if x.size != n:
        raise NumericalError("x0 has the wrong length")
    D = np.diag(A)
    R = A - np.diag(D)
    history = []
    converged = False
    for k in range(1, int(max_iter) + 1):
        x_new = (b - R @ x) / D
        residual = float(np.linalg.norm(A @ x_new - b, np.inf))
        step = float(np.linalg.norm(x_new - x, np.inf))
        history.append({"iteration": k, "residual": residual, "step": step})
        x = x_new
        if not np.all(np.isfinite(x)):
            raise NumericalError("the iteration produced a non-finite value")
        if residual > 1e12:
            break
        if step < tol or residual < tol:
            converged = True
            break
    return {"solution": x, "iterations": k, "history": history,
            "converged": converged, "residual": float(np.linalg.norm(A @ x - b, np.inf)),
            "spectral_radius": _spectral_radius(_iteration_matrix(A, "jacobi")),
            "note": ("converged" if converged else
                     "did not converge within the iteration limit "
                     "(the spectral radius may be >= 1)")}


def gauss_seidel(A, b, tol=1e-10, max_iter=500, x0=None):
    """Gauss-Seidel: each component uses the newest values immediately.

    Usually about half the iterations of Jacobi for the same tolerance.
    """
    A, b = _check_system(A, b)
    n = b.size
    if np.any(np.diag(A) == 0):
        raise NumericalError("A has a zero on the diagonal: Gauss-Seidel cannot start")
    x = np.zeros(n) if x0 is None else _as_float_array(x0, "x0").copy()
    if x.size != n:
        raise NumericalError("x0 has the wrong length")
    history = []
    converged = False
    for k in range(1, int(max_iter) + 1):
        x_old = x.copy()
        for i in range(n):
            s = b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]
            x[i] = s / A[i, i]
        residual = float(np.linalg.norm(A @ x - b, np.inf))
        step = float(np.linalg.norm(x - x_old, np.inf))
        history.append({"iteration": k, "residual": residual, "step": step})
        if not np.all(np.isfinite(x)):
            raise NumericalError("the iteration produced a non-finite value")
        if residual > 1e12:
            break
        if step < tol or residual < tol:
            converged = True
            break
    return {"solution": x, "iterations": k, "history": history,
            "converged": converged, "residual": float(np.linalg.norm(A @ x - b, np.inf)),
            "spectral_radius": _spectral_radius(_iteration_matrix(A, "gauss_seidel")),
            "note": ("converged" if converged else
                     "did not converge within the iteration limit "
                     "(the spectral radius may be >= 1)")}


def is_diagonally_dominant(A):
    """True when |a_ii| > sum of the other |a_ij| in every row."""
    A = np.asarray(A, dtype=float)
    diag = np.abs(np.diag(A))
    off = np.abs(A).sum(axis=1) - diag
    return bool(np.all(diag > off))


# ===========================================================================
# 6. LU DECOMPOSITION
# ===========================================================================

def lu_decompose(A):
    """Doolittle LU with partial (row) pivoting: P A = L U.

    L is unit lower triangular, U is upper triangular. Partial pivoting keeps
    the multipliers small, which is what makes the method stable in practice.
    """
    A = _as_matrix(A, "A")
    if A.shape[0] != A.shape[1]:
        raise NumericalError("LU decomposition needs a square matrix")
    n = A.shape[0]
    U = A.copy()
    L = np.eye(n)
    P = np.eye(n)
    sign = 1
    swaps = []
    for k in range(n):
        pivot = int(np.argmax(np.abs(U[k:, k]))) + k
        if abs(U[pivot, k]) < 1e-14:
            raise NumericalError(
                f"the matrix is singular (zero pivot in column {k + 1})")
        if pivot != k:
            U[[k, pivot], :] = U[[pivot, k], :]
            P[[k, pivot], :] = P[[pivot, k], :]
            if k > 0:
                L[[k, pivot], :k] = L[[pivot, k], :k]
            sign = -sign
            swaps.append((k, pivot))
        for i in range(k + 1, n):
            m = U[i, k] / U[k, k]
            L[i, k] = m
            U[i, k:] -= m * U[k, k:]
    det = sign * float(np.prod(np.diag(U)))
    return {"L": L, "U": U, "P": P, "det": det, "swaps": swaps,
            "n": n}


def _forward_substitution(L, b):
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def _back_substitution(U, y):
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if U[i, i] == 0:
            raise NumericalError("U has a zero on the diagonal: no unique solution")
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def lu_solve(A, b):
    """Solve A x = b as L y = P b then U x = y."""
    A = _as_matrix(A, "A")
    b = _as_float_array(b, "b")
    if A.shape[0] != A.shape[1]:
        raise NumericalError("A must be square")
    if A.shape[0] != b.size:
        raise NumericalError("A and b have incompatible sizes")
    dec = lu_decompose(A)
    pb = dec["P"] @ b
    y = _forward_substitution(dec["L"], pb)
    x = _back_substitution(dec["U"], y)
    return {"solution": x, "L": dec["L"], "U": dec["U"], "P": dec["P"],
            "det": dec["det"], "y": y, "swaps": dec["swaps"],
            "residual": float(np.linalg.norm(A @ x - b, np.inf))}


# ===========================================================================
# 7. CURVE FITTING
# ===========================================================================

CURVE_MODELS = {
    "linear": {
        "formula": "y = a + b x",
        "params": ("a", "b"),
        "description": "straight-line least squares (the model used for linearisation)",
    },
    "exponential": {
        "formula": "y = a * exp(b x)",
        "params": ("a", "b"),
        "description": "linearised as ln y = ln a + b x  (needs y > 0)",
    },
    "power": {
        "formula": "y = a * x^b",
        "params": ("a", "b"),
        "description": "linearised as ln y = ln a + b ln x  (needs x > 0, y > 0)",
    },
    "logarithmic": {
        "formula": "y = a + b ln x",
        "params": ("a", "b"),
        "description": "linearised as y = a + b ln x  (needs x > 0)",
    },
    "saturation": {
        "formula": "y = a x / (b + x)",
        "params": ("a", "b"),
        "description": "linearised as 1/y = 1/a + (b/a)(1/x)  (needs x, y != 0)",
    },
}


def _r2(y, y_hat):
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def _rmse(y, y_hat):
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def linear_least_squares(x, y):
    """Fit y = a + b x by minimising the sum of squared residuals.

    Closed form:
        b = (n*sum(xy) - sum(x)*sum(y)) / (n*sum(x^2) - sum(x)^2)
        a = mean(y) - b*mean(x)
    """
    x = _as_float_array(x, "x values")
    y = _as_float_array(y, "y values")
    if x.size != y.size:
        raise NumericalError("x and y must have the same number of values")
    if x.size < 2:
        raise NumericalError("at least two data points are required")
    n = x.size
    sxx = n * float(np.sum(x * x)) - float(np.sum(x)) ** 2
    if abs(sxx) < 1e-300:
        raise NumericalError("all x values are identical: no line can be fitted")
    b = (n * float(np.sum(x * y)) - float(np.sum(x)) * float(np.sum(y))) / sxx
    a = float(np.mean(y)) - b * float(np.mean(x))
    y_hat = a + b * x
    return {"params": {"a": a, "b": b}, "model": "linear",
            "formula": CURVE_MODELS["linear"]["formula"],
            "r2": _r2(y, y_hat), "rmse": _rmse(y, y_hat),
            "y_hat": y_hat, "x": x, "y": y,
            "slope": b, "intercept": a,
            "note": "closed-form least squares"}


def nonlinear_fit(x, y, model="exponential"):
    """Fit a nonlinear model by linearising it, then least squares.

    exponential: ln y = ln a + b x
    power:       ln y = ln a + b ln x
    logarithmic: y     = a + b ln x
    saturation:  1/y   = 1/a + (b/a)(1/x)

    The fit is done on the transformed data; R^2 and RMSE are reported on the
    original scale so different models stay comparable.
    """
    x = _as_float_array(x, "x values")
    y = _as_float_array(y, "y values")
    if x.size != y.size:
        raise NumericalError("x and y must have the same number of values")
    if x.size < 3:
        raise NumericalError("at least three data points are required")
    model = str(model).lower()
    if model not in CURVE_MODELS:
        raise NumericalError(f"unknown model '{model}'")
    if model == "linear":
        return linear_least_squares(x, y)

    notes = []
    if model in ("exponential", "power") and np.any(y <= 0):
        raise NumericalError(f"the {model} model needs every y value to be positive")
    if model in ("power", "logarithmic") and np.any(x <= 0):
        raise NumericalError(f"the {model} model needs every x value to be positive")
    if model == "saturation" and (np.any(x == 0) or np.any(y == 0)):
        raise NumericalError("the saturation model needs x != 0 and y != 0")

    if model == "exponential":
        u, v = x, np.log(y)
    elif model == "power":
        u, v = np.log(x), np.log(y)
    elif model == "logarithmic":
        u, v = np.log(x), y
    else:  # saturation
        u, v = 1.0 / x, 1.0 / y

    lin = linear_least_squares(u, v)
    slope, intercept = lin["slope"], lin["intercept"]
    if model == "exponential":
        a, b = math.exp(intercept), slope
        y_hat = a * np.exp(b * x)
    elif model == "power":
        a, b = math.exp(intercept), slope
        y_hat = a * np.power(x, b)
    elif model == "logarithmic":
        a, b = intercept, slope
        y_hat = a + b * np.log(x)
    else:
        if intercept == 0:
            raise NumericalError("the linearised saturation fit failed (1/a = 0)")
        a = 1.0 / intercept
        b = slope * a
        y_hat = a * x / (b + x)
    notes.append("parameters found by least squares on the linearised data")
    notes.append(f"linearised fit R^2 = {lin['r2']:.6f}")
    return {"params": {"a": a, "b": b}, "model": model,
            "formula": CURVE_MODELS[model]["formula"],
            "r2": _r2(y, y_hat), "rmse": _rmse(y, y_hat),
            "y_hat": y_hat, "x": x, "y": y,
            "linearised": {"u": u, "v": v, "slope": slope,
                           "intercept": intercept, "r2": lin["r2"]},
            "note": "; ".join(notes)}


def fit_curve(x, y, model="linear"):
    """Dispatch to the linear or the linearised nonlinear fit."""
    if str(model).lower() == "linear":
        return linear_least_squares(x, y)
    return nonlinear_fit(x, y, model)


# ---------------------------------------------------------------------------
# convenience: a short description used by the GUI "theory" boxes
# ---------------------------------------------------------------------------

TOPIC_INFO = {
    "interpolation": "Newton divided differences and Lagrange build the same "
                     "polynomial through n+1 points; Newton's form is cheaper to "
                     "extend and O(n) per evaluation with Horner.",
    "bisection": "Bisection halves a bracketing interval every step: always "
                 "converges, linear order, error ~ (b-a)/2^k.",
    "open": "Secant and Newton-Raphson use local slope information: much faster "
            "than bisection but they need a good starting point.",
    "integration": "Trapezoidal rule is O(h^2); Simpson's rules are O(h^4) "
                   "because they fit a parabola (or cubic) on each panel.",
    "linear_systems": "Jacobi uses the previous iterate for every unknown, "
                      "Gauss-Seidel uses the newest values immediately, so it "
                      "usually needs fewer iterations.",
    "lu": "Doolittle LU with partial pivoting factors P A = L U once, then each "
          "right-hand side costs only two triangular solves.",
    "curve_fitting": "Least squares minimises the sum of squared residuals; a "
                     "nonlinear model is fitted by linearising it first.",
}
