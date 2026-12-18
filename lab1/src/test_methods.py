import unittest
from math import sqrt

from methods import bisect, newton


class SolverTests(unittest.TestCase):
    def test_simple_root(self):
        def f(x):
            return x*x - 2

        eps = 1e-8
        for result in (newton(f, lambda x: 2*x, 1, 2, 2, eps),
                       bisect(f, 1, 2, eps)):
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
            bisect(lambda x: x*x + 1, -1, 1, 1e-8)
        with self.assertRaises(ArithmeticError):
            newton(lambda x: x*x - 1, lambda x: 2*x, -2, 2, 0, 1e-8)
        with self.assertRaises(RuntimeError):
            bisect(lambda x: x - 0.3, 0, 1, 1e-8, limit=1)
