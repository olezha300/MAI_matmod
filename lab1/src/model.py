from math import cos, degrees, pi, radians, sin, sqrt

import numpy as np
import sympy as sp

P, T, M, K, R = 55900, 340, 4, 1.4, 287
B, L, H = map(radians, (30, 45, 46))
C = (K + 1) * sin(B) / 2
A = C * cos(B)


def f(t):
    return sin(t) ** 2 - C * sin(t) / cos(t - B) - 1 / M**2


def df(t):
    return sin(2 * t) - A / cos(t - B) ** 2


def ddf(t):
    return 2 * cos(2 * t) - 2 * A * sin(t - B) / cos(t - B) ** 3


def q(t):
    return abs(f(t) * ddf(t)) / df(t) ** 2


def g(x):
    return 2 * x - 4 * cos(x * x)


def check():
    # На [45 градусов, 46 градусов] f' убывает, |f''| возрастает
    m = sin(2 * H) - A / cos(H - B) ** 2
    bound = max(abs(f(L)), abs(f(H))) * abs(ddf(H)) / m**2
    grid = np.linspace(L, H, 10001)
    peak = max(map(q, grid))
    split = sqrt(pi / 2)
    if not (
        0 < L - B < H - B < pi / 2
        and f(L) < 0 < f(H)
        and m > 0
        and f(L) * ddf(L) > 0
        and peak <= bound < 1
        and g(0) < 0 < g(split)
        and g(2) > 0
        and 4 < 3 * pi / 2
    ):
        raise ValueError("Условия сходимости не подтверждены")
    t = sp.Symbol("t")
    expr = sp.sin(t) ** 2 - C * sp.sin(t) / sp.cos(t - B) - 1 / M**2
    for n, derivative in enumerate((df, ddf), 1):
        exact = sp.lambdify(t, sp.diff(expr, t, n), "numpy")
        np.testing.assert_allclose(
            exact(grid), list(map(derivative, grid)), rtol=1e-13, atol=1e-14
        )
    return {
        "left": f(L),
        "right": f(H),
        "m": m,
        "second": ddf(H),
        "bound": bound,
        "peak": float(peak),
        "start": g(0),
        "split": g(split),
        "end": g(2),
    }


def flow(t):
    rho = P / (R * T)
    a = sqrt(K * R * T)
    v = M * a
    vn = v * sin(t)
    u = 1 - sin(t - B) * cos(t) / (sin(t) * cos(t - B))
    rho2 = rho / (1 - u)
    p2 = P + rho * u * vn**2
    t2 = p2 / (rho2 * R)
    v2 = v * cos(t) / cos(t - B)
    a2 = sqrt(K * R * t2)
    mach = v2 / a2
    vn2 = v2 * sin(t - B)
    cp = K * R / (K - 1)
    mass = abs(rho * vn - rho2 * vn2) / (rho * vn)
    energy = cp * T + v * v / 2
    error = abs(energy - (cp * t2 + v2 * v2 / 2)) / energy
    if not (p2 > P and t2 > T and rho2 > rho and mach < M and max(mass, error) < 1e-8):
        raise ArithmeticError("Нарушены условия на скачке")
    return {
        "angle": degrees(t),
        "rho1": rho,
        "a1": a,
        "v1": v,
        "vn1": vn,
        "u": u,
        "rho2": rho2,
        "p2": p2,
        "T2": t2,
        "v2": v2,
        "a2": a2,
        "vn2": vn2,
        "M2": mach,
        "mass_error": mass,
        "energy_error": error,
    }
