from dataclasses import dataclass
from math import isfinite


@dataclass
class Result:
    root: float
    residual: float
    steps: int
    reason: str
    history: list
    radius: float | None = None


def finite(x):
    if not isfinite(x):
        raise ArithmeticError("Неконечное значение")
    return x


def validate(a, b, eps):
    if finite(a) >= finite(b) or finite(eps) <= 0:
        raise ValueError("Проверьте границы и допуск")


def newton(f, df, a, b, x, eps, trace=False, limit=100):
    validate(a, b, eps)
    if not a <= x <= b:
        raise ValueError("Начальная точка вне отрезка")
    log = []
    fx = finite(f(x))
    if fx == 0:
        if trace:
            log.append((0, x, fx, None, None))
        return Result(x, fx, 0, "точный ноль", log)
    for k in range(limit):
        slope = finite(df(x))
        if abs(slope) < 1e-14:
            raise ArithmeticError("Слишком малая производная")
        if trace and k == 0:
            log.append((0, x, fx, slope, None))
        y = finite(x - fx / slope)
        if not a <= y <= b:
            raise ArithmeticError("Выход за границы")
        step = abs(y - x)
        x, fx = y, finite(f(y))
        if trace:
            slope = None if fx == 0 else finite(df(x))
            log.append((k + 1, x, fx, slope, step))
        if fx == 0:
            return Result(x, fx, k + 1, "точный ноль", log)
        if step < eps and abs(fx) < eps:
            return Result(x, fx, k + 1, "шаг и невязка", log)
    raise RuntimeError("Исчерпан лимит итераций Ньютона")


def bisect(f, a, b, eps, trace=False, limit=100):
    validate(a, b, eps)
    log = []
    fa, fb = finite(f(a)), finite(f(b))
    for x, fx in ((a, fa), (b, fb)):
        if fx == 0:
            return Result(x, fx, 0, "корень на границе", log, 0)
    if (fa < 0) == (fb < 0):
        raise ValueError("Нет смены знака")
    k = 0
    while (b - a) / 2 >= eps:
        if k >= limit:
            raise RuntimeError("Исчерпан лимит делений")
        c = (a + b) / 2
        fc = finite(f(c))
        k += 1
        if trace:
            log.append((k, a, b, c, fc, b - a))
        if fc == 0:
            return Result(c, fc, k, "точный ноль", log, 0)
        if (fa < 0) == (fc < 0):
            a, fa = c, fc
        else:
            b = c
    c = (a + b) / 2
    return Result(c, finite(f(c)), k, "полуширина", log, (b - a) / 2)
