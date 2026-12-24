"""
tests/test_methods.py
=====================
Unit tests with known answers for every method in methods.py.

Run with:   python -m unittest discover -s tests -v
(or simply: python tests/test_methods.py)
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import expr
import methods


class TestInterpolation(unittest.TestCase):
    def test_lagrange_reproduces_a_cubic_exactly(self):
        # f(x) = x^3 - 2x + 1 sampled at four points; the interpolating
        # polynomial of degree 3 must reproduce it exactly.
        f = lambda t: t ** 3 - 2 * t + 1
        xs = [-1.0, 0.0, 1.0, 2.0]
        ys = [f(t) for t in xs]
        P = methods.lagrange_interpolate(xs, ys)
        for t in [-0.5, 0.25, 1.5, 1.999]:
            self.assertAlmostEqual(float(P(t)), f(t), places=12)

    def test_newton_matches_lagrange(self):
        xs = [0.0, 0.5, 1.0, 1.5, 2.0]
        ys = [math.exp(t) for t in xs]
        Pn = methods.newton_interpolate(xs, ys)
        for t in [0.1, 0.77, 1.9]:
            self.assertAlmostEqual(float(Pn(t)),
                                   float(methods.lagrange_eval(xs, ys, t)), places=12)

    def test_divided_difference_table(self):
        # For y = x^2 on 0,1,2,3 the coefficients are 0, 1, 1, 0
        data = methods.newton_divided_differences([0, 1, 2, 3], [0, 1, 4, 9])
        np.testing.assert_allclose(data["coefficients"], [0, 1, 1, 0], atol=1e-12)

    def test_quadratic_exact_value(self):
        P = methods.newton_interpolate([0, 1, 2], [1, 2, 5])
        self.assertAlmostEqual(float(P(1.5)), 3.25, places=12)

    def test_duplicate_x_is_rejected(self):
        with self.assertRaises(methods.NumericalError):
            methods.newton_divided_differences([0, 1, 1], [1, 2, 3])


class TestBisection(unittest.TestCase):
    def test_cubic_root(self):
        res = methods.bisection(lambda x: x ** 3 - x - 2, 1, 2, tol=1e-8)
        self.assertTrue(res["converged"])
        self.assertAlmostEqual(res["root"], 1.5213797068045676, places=7)
        self.assertLess(abs(res["root"] - 1.5213797068045676), 1e-8)
        self.assertLess(abs(res["f_root"]), 1e-7)
        # error halves every step: (2-1)/2^k < 1e-8  =>  k > 26.5
        self.assertGreaterEqual(res["iterations"], 27)
        self.assertLessEqual(res["iterations"], 28)

    def test_no_bracket_raises(self):
        with self.assertRaises(methods.NumericalError):
            methods.bisection(lambda x: x ** 2 + 1, -1, 1)

    def test_exact_root_at_endpoint(self):
        res = methods.bisection(lambda x: x, 0, 2)
        self.assertEqual(res["root"], 0.0)
        self.assertTrue(res["converged"])


class TestOpenMethods(unittest.TestCase):
    def test_newton_cubic(self):
        f = lambda x: x ** 3 - x - 2
        df = lambda x: 3 * x ** 2 - 1
        res = methods.newton_raphson(f, df, 1.5, tol=1e-10)
        self.assertTrue(res["converged"])
        self.assertAlmostEqual(res["root"], 1.5213797068045676, places=10)
        self.assertLessEqual(res["iterations"], 5)

    def test_newton_with_numerical_derivative(self):
        res = methods.newton_raphson(lambda x: x ** 3 - x - 2, None, 1.5, tol=1e-9)
        self.assertAlmostEqual(res["root"], 1.5213797068045676, places=7)

    def test_secant_cubic(self):
        res = methods.secant(lambda x: x ** 3 - x - 2, 1, 2, tol=1e-10)
        self.assertTrue(res["converged"])
        self.assertAlmostEqual(res["root"], 1.5213797068045676, places=9)
        self.assertLessEqual(res["iterations"], 10)

    def test_newton_faster_than_bisection(self):
        f = lambda x: x ** 3 - x - 2
        n = methods.newton_raphson(f, lambda x: 3 * x ** 2 - 1, 1.5, tol=1e-8)
        b = methods.bisection(f, 1, 2, tol=1e-8)
        self.assertLess(n["iterations"], b["iterations"])

    def test_flat_derivative_raises(self):
        with self.assertRaises(methods.NumericalError):
            methods.newton_raphson(lambda x: x ** 2 + 1, lambda x: 2 * x, 0.0)


class TestIntegration(unittest.TestCase):
    def test_simpson_sin(self):
        res = methods.simpson_13(math.sin, 0, math.pi, 100)
        # O(h^4): with n = 100 the error is about 1e-8
        self.assertAlmostEqual(res["value"], 2.0, places=7)

    def test_simpson_38_sin(self):
        res = methods.simpson_38(math.sin, 0, math.pi, 99)
        self.assertAlmostEqual(res["value"], 2.0, places=7)

    def test_trapezoidal_sin(self):
        res = methods.trapezoidal(math.sin, 0, math.pi, 1000)
        self.assertAlmostEqual(res["value"], 2.0, places=4)

    def test_simpson_beats_trapezoidal(self):
        n = 20
        t = methods.trapezoidal(math.sin, 0, math.pi, n)["value"]
        s = methods.simpson_13(math.sin, 0, math.pi, n)["value"]
        self.assertLess(abs(s - 2.0), abs(t - 2.0) / 100)

    def test_simpson_adjusts_odd_n(self):
        res = methods.simpson_13(math.sin, 0, math.pi, 21)
        self.assertEqual(res["n"], 22)
        self.assertIn("odd", res["note"])

    def test_polynomial_exact_with_simpson(self):
        # Simpson 1/3 integrates cubics exactly
        f = lambda x: x ** 3 - 2 * x + 1
        exact = (2 ** 4 / 4) - (2 ** 2) + 2  # = 2
        res = methods.simpson_13(f, 0, 2, 2)
        self.assertAlmostEqual(res["value"], exact, places=12)


class TestLinearSystems(unittest.TestCase):
    A = [[10, -1, 2, 0],
         [-1, 11, -1, 3],
         [2, -1, 10, -1],
         [0, 3, -1, 8]]
    b = [6, 25, -11, 15]
    expected = np.array([1.0, 2.0, -1.0, 1.0])

    def test_jacobi(self):
        res = methods.jacobi(self.A, self.b, tol=1e-12, max_iter=2000)
        self.assertTrue(res["converged"])
        np.testing.assert_allclose(res["solution"], self.expected, atol=1e-8)

    def test_gauss_seidel(self):
        res = methods.gauss_seidel(self.A, self.b, tol=1e-12, max_iter=2000)
        self.assertTrue(res["converged"])
        np.testing.assert_allclose(res["solution"], self.expected, atol=1e-8)

    def test_gauss_seidel_needs_fewer_iterations(self):
        j = methods.jacobi(self.A, self.b, tol=1e-10)
        g = methods.gauss_seidel(self.A, self.b, tol=1e-10)
        self.assertLess(g["iterations"], j["iterations"])

    def test_diagonally_dominant_detected(self):
        self.assertTrue(methods.is_diagonally_dominant(self.A))
        self.assertFalse(methods.is_diagonally_dominant([[1, 2], [3, 1]]))

    def test_zero_diagonal_rejected(self):
        with self.assertRaises(methods.NumericalError):
            methods.jacobi([[0, 1], [1, 0]], [1, 1])


class TestLU(unittest.TestCase):
    def test_known_3x3_system(self):
        A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]
        b = [8, -11, -3]
        res = methods.lu_solve(A, b)
        np.testing.assert_allclose(res["solution"], [2, 3, -1], atol=1e-12)
        self.assertAlmostEqual(res["det"], -1.0, places=10)
        self.assertLess(res["residual"], 1e-12)

    def test_factorisation_identity(self):
        rng = np.random.default_rng(7)
        A = rng.normal(size=(6, 6))
        res = methods.lu_solve(A, rng.normal(size=6))
        np.testing.assert_allclose(res["P"] @ A, res["L"] @ res["U"], atol=1e-10)
        np.testing.assert_allclose(np.diag(res["L"]), np.ones(6), atol=1e-12)
        np.testing.assert_allclose(np.triu(res["L"], 1), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.tril(res["U"], -1), 0.0, atol=1e-12)
        self.assertLess(res["residual"], 1e-9)
        self.assertAlmostEqual(res["det"], float(np.linalg.det(A)), places=6)

    def test_pivoting_needed(self):
        # zero in the first pivot position: needs a row swap
        A = [[0, 2], [1, 3]]
        res = methods.lu_solve(A, [4, 7])
        np.testing.assert_allclose(res["solution"], [1.0, 2.0], atol=1e-12)

    def test_singular_matrix_rejected(self):
        with self.assertRaises(methods.NumericalError):
            methods.lu_decompose([[1, 2], [2, 4]])


class TestCurveFitting(unittest.TestCase):
    def test_linear_exact(self):
        x = [0, 1, 2, 3, 4]
        y = [3 * t + 2 for t in x]
        res = methods.linear_least_squares(x, y)
        self.assertAlmostEqual(res["params"]["a"], 2.0, places=10)
        self.assertAlmostEqual(res["params"]["b"], 3.0, places=10)
        self.assertAlmostEqual(res["r2"], 1.0, places=12)

    def test_linear_r2_on_noisy_data(self):
        x = [1, 2, 3, 4, 5]
        y = [2.1, 3.9, 6.2, 7.8, 10.1]
        res = methods.linear_least_squares(x, y)
        self.assertGreater(res["r2"], 0.99)
        self.assertLess(res["rmse"], 0.2)

    def test_exponential_linearisation(self):
        x = [0, 1, 2, 3, 4]
        y = [2 * math.exp(0.5 * t) for t in x]
        res = methods.nonlinear_fit(x, y, "exponential")
        self.assertAlmostEqual(res["params"]["a"], 2.0, places=8)
        self.assertAlmostEqual(res["params"]["b"], 0.5, places=8)
        self.assertAlmostEqual(res["r2"], 1.0, places=10)

    def test_power_linearisation(self):
        x = [1, 2, 3, 4, 5]
        y = [3 * t ** 1.7 for t in x]
        res = methods.nonlinear_fit(x, y, "power")
        self.assertAlmostEqual(res["params"]["a"], 3.0, places=6)
        self.assertAlmostEqual(res["params"]["b"], 1.7, places=6)

    def test_saturation(self):
        x = [1, 2, 4, 8, 16]
        y = [10 * t / (5 + t) for t in x]
        res = methods.nonlinear_fit(x, y, "saturation")
        self.assertAlmostEqual(res["params"]["a"], 10.0, places=6)
        self.assertAlmostEqual(res["params"]["b"], 5.0, places=6)

    def test_negative_y_rejected_for_exponential(self):
        with self.assertRaises(methods.NumericalError):
            methods.nonlinear_fit([1, 2, 3], [1, -2, 3], "exponential")


class TestExpressionParser(unittest.TestCase):
    def test_basic_formula(self):
        f = expr.compile_expression("x**3 - x - 2")
        self.assertAlmostEqual(f(2.0), 4.0)
        self.assertAlmostEqual(float(f(np.array([1.0, 2.0]))[1]), 4.0)

    def test_functions_and_constants(self):
        f = expr.compile_expression("sin(pi*x) + exp(0) + sqrt(4)")
        self.assertAlmostEqual(f(0.5), 1.0 + 1.0 + 2.0, places=12)

    def test_derivative(self):
        df = expr.derivative("x**2")
        self.assertAlmostEqual(df(3.0), 6.0, places=5)

    def test_code_injection_rejected(self):
        for bad in ["__import__('os').system('ls')",
                    "open('/etc/passwd').read()",
                    "x.__class__",
                    "eval('1+1')",
                    "lambda x: x",
                    "x if x else 1",
                    "os.system('ls')",
                    "[1,2,3]",
                    "'abc'",
                    "x**99999"]:
            with self.assertRaises(expr.FunctionError, msg=bad):
                expr.compile_expression(bad)

    def test_caret_hint(self):
        with self.assertRaises(expr.FunctionError):
            expr.compile_expression("x^2")

    def test_parse_numbers_and_matrix(self):
        self.assertEqual(expr.parse_numbers("1, 2, 3"), [1.0, 2.0, 3.0])
        self.assertEqual(expr.parse_numbers("1 2\n3 4"), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(expr.parse_matrix("1 2; 3 4"), [[1.0, 2.0], [3.0, 4.0]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
