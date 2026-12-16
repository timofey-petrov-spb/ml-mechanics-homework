"""Диаграммы проверки регрессий мощности на одних и тех же временных блоках."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.18, "legend.frameon": False,
})
BLUE, RED = "#255c85", "#ad4933"
CHANNELS = [("electric", "Электрическая"), ("shaft", "На валу")]


def export(fig, destination):
    fig.savefig(destination, dpi=220, bbox_inches="tight", facecolor="white", pad_inches=0.1)
    plt.close(fig)


def plot_regularization(curves, folder):
    fig, grid = plt.subplots(2, 3, figsize=(7.1, 3.25), sharex="col", sharey="row",
                             constrained_layout=True)
    for (channel, label), axes in zip(CHANNELS, grid):
        for (model, name), ax in zip([("ridge","Ridge"), ("lasso","Lasso"),
                                      ("elastic_net","Elastic Net")], axes):
            frame = curves[(curves.model == model) & (curves.target == channel)]
            ax.semilogx(frame.alpha, frame.rmse, "o-", color=BLUE, ms=3, lw=1.1)
            opt = frame.loc[frame.rmse.idxmin()]
            ax.scatter(opt.alpha, opt.rmse, color=RED, marker="s", s=20, zorder=3)
            if channel == "electric":
                ax.set_title(name, fontsize=10)
            else:
                ax.set_xlabel(r"$\alpha$")
        axes[0].set_ylabel(label + "\nRMSE, кВт")
    export(fig, folder / "regularization.png")


def plot_diagnostics(table, binned, folder):
    fig, grid = plt.subplots(2, 2, figsize=(7.35, 4.55), constrained_layout=True)
    for (channel, label), (a, b) in zip(CHANNELS, grid):
        p = table[table.target == channel]
        lo = min(p.target_kw.min(), p.prediction.min())
        hi = max(p.target_kw.max(), p.prediction.max())
        a.plot([lo,hi], [lo,hi], "--", color="#3a3937", lw=1)
        b.axhline(0, ls="--", c="#3a3937", lw=1)
        last = p.run.eq(p.run.max())
        for part, color, name in [(p[~last], BLUE, "2–10 марта"), (p[last], RED, "11 марта")]:
            a.scatter(part.target_kw, part.prediction, s=12, alpha=0.72,
                      color=color, lw=0, label=name)
            b.scatter(part.wind_ms, part.residual, s=12, alpha=0.72, color=color, lw=0)
        groups = binned[(binned.target == channel) & (binned.n >= 3)]
        b.plot(groups.wind, groups.bias, "o-", c="#1a1918", ms=2.5, lw=1)
        a.set_ylabel(label + "\nПрогноз, кВт")
        b.set_ylabel("Остаток, кВт")
    grid[0,0].legend(fontsize=8, loc="upper left")
    grid[1,0].set_xlabel("Наблюдаемая мощность, кВт")
    grid[1,1].set_xlabel("Скорость ветра, м/с")
    export(fig, folder / "diagnostics.png")


def plot_regimes(data, masks, summary, folder):
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.85), constrained_layout=True)
    pc, regulated = masks["partial"], masks["above_pitch"]
    for ax, (channel, label), field in zip(axes, CHANNELS, ["power_kw", "shaft_power_kw"]):
        rest = ~(pc | regulated)
        ax.scatter(data.wind_ms[rest], data[field][rest], color="#949797",
                   s=9, alpha=0.50, lw=0, label="Прочие состояния")
        for mask, name, colour in [(pc, "Частичная нагрузка", BLUE),
                                   (regulated, "Регулирование углом", RED)]:
            ax.scatter(data.wind_ms[mask], data[field][mask], s=11,
                       color=colour, alpha=0.7, lw=0, label=name)
        v = np.linspace(3, 5.75, 120)
        params = summary[channel]
        curve = params["cube_intercept_partial"] + params["cube_slope_partial"] * v**3
        ax.plot(v, curve, color="#161618", lw=1.5, label=r"$a+bv^3$ по обучению")
        ax.axvline(5.75, lw=0.9, ls=":", color="#333333")
        ax.set(xlabel="Скорость ветра, м/с", ylabel="Мощность, кВт")
        ax.set_title(label, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8)
    export(fig, folder / "regimes.png")
