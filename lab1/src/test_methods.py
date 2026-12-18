import unittest
from math import radians, sqrt

from methods import bisect, newton
from model import H, L, check, df, f, flow, g


class SolverTests(unittest.TestCase):
    def test_newton_exact_start(self):
        for fun, derivative, x in [
            (lambda t: t**2, lambda t: 2 * t, 0),
            (lambda t: t - 1, lambda t: 1, 1),
        ]:
            with self.subTest(x=x):
                r = newton(fun, derivative, -1, 1, x, 1e-8, trace=True)
                self.assertEqual(
                    (r.root, r.residual, r.steps, r.reason), (x, 0, 0, "точный ноль")
                )
                self.assertEqual(r.history, [(0, x, 0, None, None)])

    def test_newton_hits_root_on_last_step(self):
        def derivative(x):
            self.assertNotEqual(x, 1)
            return 1

        r = newton(lambda x: x - 1, derivative, 0, 2, 0, 1e-8, trace=True, limit=1)
        self.assertEqual(
            (r.root, r.residual, r.steps, r.reason), (1, 0, 1, "точный ноль")
        )
        self.assertEqual(r.history[-1], (1, 1, 0, None, 1))

    def test_invalid_inputs(self):
        for a, b, eps in [(0, 0, 1e-8), (1, 0, 1e-8), (-1, 1, 0), (-1, 1, -1)]:
            with self.subTest(a=a, b=b, eps=eps):
                with self.assertRaises(ValueError):
                    newton(lambda x: x, lambda x: 1, a, b, 0, eps)
                with self.assertRaises(ValueError):
                    bisect(lambda x: x, a, b, eps)

    def test_simple_root(self):
        def f(x):
            return x * x - 2

        eps = 1e-8
        for result in (newton(f, lambda x: 2 * x, 1, 2, 2, eps), bisect(f, 1, 2, eps)):
            self.assertLess(abs(result.root - sqrt(2)), eps)

    def test_exact_roots(self):
        self.assertEqual(bisect(lambda x: x, 0, 1, 1e-8).steps, 0)
        self.assertEqual(bisect(lambda x: x, -1, 1, 1e-8).steps, 1)

    def test_strict_tolerance(self):
        result = bisect(lambda x: x - 0.3, 0, 2, 0.5)
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.radius, 0.25)

    def test_errors(self):
        with self.assertRaises(ValueError):
            bisect(lambda x: x * x + 1, -1, 1, 1e-8)
        with self.assertRaises(ArithmeticError):
            newton(lambda x: x * x - 1, lambda x: 2 * x, -2, 2, 0, 1e-8)
        with self.assertRaises(RuntimeError):
            bisect(lambda x: x - 0.3, 0, 1, 1e-8, limit=1)


class Variant14Tests(unittest.TestCase):
    def test_shock_angle(self):
        for result, steps in [
            (newton(f, df, L, H, L, 1e-8), 3),
            (bisect(f, L, H, 1e-8), 20),
        ]:
            self.assertEqual(result.steps, steps)
            self.assertLess(abs(result.root - 0.7893090326064132), 1e-8)

    def test_second_equation(self):
        result = bisect(g, 0, 2, 1e-8)
        self.assertEqual(result.steps, 27)
        self.assertEqual(result.radius, 2**-27)
        self.assertLessEqual(abs(result.root - 1.0181718302987743), result.radius)

    def test_flow(self):
        gas = flow(newton(f, df, L, H, L, 1e-8).root)
        self.assertAlmostEqual(gas["p2"], 516497.49, places=2)
        self.assertAlmostEqual(gas["T2"], 848.28, places=2)
        self.assertAlmostEqual(gas["rho2"], 2.12152, places=5)
        self.assertAlmostEqual(gas["M2"], 1.84852, places=5)

    def test_convergence(self):
        values = check()
        self.assertLess(values["left"], 0)
        self.assertGreater(values["right"], 0)
        self.assertGreater(values["m"], 0.437)
        self.assertLess(values["bound"], 0.013)

    def test_initial_radius_sufficient(self):
        result = bisect(f, L, H, 1e-2)
        self.assertEqual(result.steps, 0)
        self.assertAlmostEqual(result.root, radians(45.5))
