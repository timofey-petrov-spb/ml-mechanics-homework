"""Графики проверки регрессии. Единицы мощности — кВт, скорости ветра — м/с."""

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


def export(fig, destination):
    fig.savefig(destination, dpi=220, bbox_inches="tight", facecolor="white", pad_inches=0.1)
    plt.close(fig)


def plot_regularization(curves, folder):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), constrained_layout=True)
    for (model, label), ax in zip([("ridge","Ridge"), ("lasso","Lasso"),
                                  ("elastic_net","Elastic Net")], axes):
        frame = curves[curves.model == model]
        ax.semilogx(frame.alpha, frame.rmse, "o-", color=BLUE, ms=3, lw=1.1)
        opt = frame.loc[frame.rmse.idxmin()]
        ax.scatter(opt.alpha, opt.rmse, color=RED, marker="s", s=22, zorder=3)
        ax.set(xlabel=r"$\alpha$", title=label)
    axes[0].set_ylabel("RMSE, кВт")
    export(fig, folder / "regularization.png")


def plot_diagnostics(table, binned, folder):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.35, 2.95), constrained_layout=True)
    a.scatter(table.power_kw, table.prediction, s=9, alpha=0.45, color=BLUE, linewidths=0)
    lo = min(table.power_kw.min(), table.prediction.min())
    hi = max(table.power_kw.max(), table.prediction.max())
    a.plot([lo,hi], [lo,hi], "--", color="#3a3937", lw=1)
    a.set(xlabel="Измеренная мощность, кВт", ylabel="Прогноз, кВт")
    b.axhline(0, ls="--", c="#3a3937", lw=1)
    b.scatter(table.wind_ms, table.residual, s=9, alpha=0.4, color=BLUE, linewidths=0)
    groups = binned[binned.n >= 3]
    b.plot(groups.wind, groups.bias, "o-", c=RED, ms=3, lw=1.1, label="Среднее по интервалу")
    b.legend(fontsize=8, loc="best")
    b.set(xlabel="Скорость ветра, м/с", ylabel="Измерение − прогноз, кВт")
    export(fig, folder / "diagnostics.png")


def plot_regimes(data, train, test, pc, regulated, coeff, intercept, folder):
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.85), constrained_layout=True)
    for ax, indices, title in zip(axes, (train, test), ("Обучение", "Отложенный интервал")):
        rest = indices[~(pc[indices] | regulated[indices])]
        ax.scatter(data.wind_ms.iloc[rest], data.power_kw.iloc[rest], color="#949797",
                   s=9, alpha=0.50, lw=0, label="Прочие состояния")
        for mask, label, colour in [(pc, "Частичная нагрузка", BLUE),
                                    (regulated, "Верхний диапазон, шаг увеличен", RED)]:
            ids = indices[mask[indices]]
            ax.scatter(data.wind_ms.iloc[ids], data.power_kw.iloc[ids], s=11,
                       color=colour, alpha=0.7, lw=0, label=label)
        v = np.linspace(3, 5.75, 120)
        ax.plot(v, intercept + coeff*v**3, color="#161618", lw=1.3,
                label=r"$a+bv^3$ по обучению")
        ax.axvline(5.75, lw=0.9, ls=":", color="#333333")
        ax.set(title=title, xlabel="Скорость ветра, м/с")
    axes[0].set_ylabel("Электрическая мощность, кВт")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8)
    export(fig, folder / "regimes.png")
