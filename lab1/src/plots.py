from math import degrees, pi, radians, sqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from model import ddf, df, f, g, q


def draw(folder, n, b, x, strong, summary):
    folder.mkdir(exist_ok=True)
    red = "#b74620"
    blue = "#155780"
    weak = degrees(n.root)

    def axes(count=2):
        fig, ax = plt.subplots(
            1, count, figsize=(9, 3.45), squeeze=False, layout="constrained"
        )
        for a in ax[0]:
            a.grid(alpha=0.23)
            a.spines[["right", "top"]].set_visible(False)
        return fig, ax[0]

    def save(fig, name):
        for a in fig.axes:
            a.legend(fontsize=9)
        fig.savefig(folder / (name + ".png"), dpi=220)
        plt.close(fig)

    fig, pair = axes()
    for a, bounds in zip(pair, [(0, 90), (45, 46)]):
        t = np.linspace(*bounds, 901)
        a.plot(t, list(map(f, np.radians(t))), color=blue, label="f(θ)")
        a.axhline(0, color="black", lw=0.8)
        a.scatter(weak, 0, color=red, zorder=5, label=f"Слабый {weak:.3f}°")
        a.set(xlabel="Угол θ, °", ylabel="f(θ)", xlim=bounds)
    pair[0].axvspan(45, 46, color=red, alpha=0.2, label="Поиск 45–46°")
    pair[0].scatter(
        strong, 0, marker="D", color="black", zorder=5, label=f"Сильный {strong:.3f}°"
    )
    save(fig, "angle")

    fig, (a, c) = axes()
    for fn, label, color in [(df, "f′", blue), (ddf, "f″", red)]:
        a.plot(t, list(map(fn, np.radians(t))), label=label, color=color)
    a.set(xlabel="Угол θ, °", ylabel="Производные по углу в радианах")
    c.plot(t, list(map(q, np.radians(t))), color=blue, label="q(θ)")
    c.axhline(0.013, color=red, ls="--", label="Оценка 0,013")
    c.set(xlabel="Угол θ, °", ylabel="Модуль производной итерации")
    save(fig, "checks")

    fig, (a,) = axes(1)
    z = np.linspace(0, 2, 501)
    a.plot(z, list(map(g, z)), color=blue, label="g(x)")
    a.axhline(0, color="black", lw=0.8)
    a.axvline(sqrt(pi / 2), ls="--", color="gray", label="√(π/2)")
    a.scatter(x.root, 0, color=red, zorder=5, label=f"x ≈ {x.root:.8f}")
    a.set(xlabel="x", ylabel="g(x)", xlim=(0, 2))
    save(fig, "equation")

    fig, (a,) = axes(1)
    for r, color, name in [(b, blue, "Дихотомия"), (n, red, "Ньютон")]:
        vals = (
            [abs(row[2]) for row in n.history]
            if r is n
            else [abs(f(radians(45.5)))]
            + [abs(f((row[1] + row[2]) / 2)) for row in b.history[1:]]
            + [abs(b.residual)]
        )
        y = np.array(vals)
        a.semilogy(np.where(y > 0, y, np.nan), "o-", color=color, label=name)
        for k in np.flatnonzero(y == 0):
            a.text(k, 0.02, "Нуль", transform=a.get_xaxis_transform(), color=color)
    a.set(xlabel="Число выполненных шагов", ylabel="|f(θ)|")
    save(fig, "residual")

    fig, pair = axes()
    p, ns, bs, nt, bt, *_ = np.array(summary).T
    for a, left, right, label in zip(
        pair, (ns, nt), (bs, bt), ("Число шагов", "Время, мкс")
    ):
        a.plot(p, left, "o-", color=red, label="Ньютон")
        a.plot(p, right, "s-", color=blue, label="Дихотомия")
        a.set(xlabel="−lg ε  (ε в радианах)", ylabel=label, xticks=p)
    save(fig, "comparison")
