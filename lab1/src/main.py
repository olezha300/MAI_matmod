import csv
import json
from math import degrees, radians
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from methods import bisect, newton
from model import H, L, check, df, f, flow, g
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parents[1] / "results"
EPS = 1e-8


def table(name, header, rows):
    with (OUT / "tables" / (name + ".csv")).open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(header.split())
        writer.writerows(rows)


def solve_n(eps):
    return newton(f, df, L, H, L, eps)


def solve_b(eps):
    return bisect(f, L, H, eps)


def experiment(ref):
    summary, raw = [], []
    repeat = 10000
    for power in range(2, 13, 2):
        eps = 10.0 ** (-power)
        methods = [solve_n, solve_b]
        times = {fn: [] for fn in methods}
        for fn in methods:
            for _ in range(100):
                fn(eps)
        for i in range(10):
            for fn in methods:
                start = perf_counter_ns()
                for _ in range(repeat):
                    fn(eps)
                us = (perf_counter_ns() - start) / (1000 * repeat)
                times[fn].append(us)
                raw.append((eps, i + 1, fn.__name__, us))
            methods.reverse()
        n, b = solve_n(eps), solve_b(eps)
        summary.append(
            (
                power,
                n.steps,
                b.steps,
                median(times[solve_n]),
                median(times[solve_b]),
                abs(n.root - ref),
                abs(b.root - ref),
            )
        )
    table("timings", "eps series method us", raw)
    table("comparison", "minus_log_eps N_steps B_steps N_us B_us N_err B_err", summary)
    return summary


def main():
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    data = {"checks": check()}
    n = newton(f, df, L, H, L, EPS, True)
    x = bisect(g, 0, 2, EPS, True)
    b = bisect(f, L, H, EPS, True)
    ref = brentq(f, L, H, xtol=1e-15)
    xref = brentq(g, 0, 2, xtol=1e-15)
    strong = brentq(f, radians(79), radians(80), xtol=1e-15)
    data["strong_deg"] = degrees(strong)
    for name, r, target in (
        ("newton", n, ref),
        ("equation", x, xref),
        ("bisection", b, ref),
    ):
        err = abs(r.root - target)
        if err >= EPS:
            raise ArithmeticError(name)
        data[name] = {
            "root": r.root,
            "residual": r.residual,
            "steps": r.steps,
            "reason": r.reason,
            "radius": r.radius,
            "error": err,
            "ref": target,
        }
        if r is not x:
            data[name].update(flow(r.root))
        header = "k theta f df step" if r is n else "k a b c value width"
        table(name, header, r.history)
    result = json.dumps(data, ensure_ascii=False, indent=2)
    (OUT / "results.json").write_text(result, encoding="utf8")
    print(result)
    summary = experiment(ref)
    print(*summary, sep="\n")
    from plots import draw

    draw(OUT / "graphs", n, b, x, degrees(strong), summary)


if __name__ == "__main__":
    main()
