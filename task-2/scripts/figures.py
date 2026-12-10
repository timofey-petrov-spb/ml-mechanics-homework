"""Рисунки отчёта о классификации отражений, по исходным и расчётным данным."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import precision_recall_curve, roc_curve


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NAMES = {
    "dummy": "Базовая",
    "logit": "Логит",
    "knn": "kNN",
    "svm": "SVM",
    "tree": "Дерево",
    "forest": "Лес",
    "boost": "Бустинг",
}
COLORS = {
    "dummy": "#666666", "logit": "#4477aa", "knn": "#228833", "svm": "#aa3377",
    "tree": "#bb6611", "forest": "#332288", "boost": "#118899",
}
STYLES = {
    "dummy": "--", "logit": "-", "knn": "--", "svm": "-", "tree": "-.",
    "forest": ":", "boost": "-.",
}
BLUE, RUST = "#275d87", "#a04630"
plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 9.5,
    "axes.titlesize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
    "lines.linewidth": 1.4, "legend.fontsize": 8.3, "legend.frameon": False,
    "axes.unicode_minus": True, "savefig.facecolor": "white",
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=270, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def data_overview():
    from models import load_split

    X, y, train, _ = load_split()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.85),
                               width_ratios=(0.82, 1.18), layout="constrained")
    counts = np.bincount(y, minlength=2)
    bars = a.bar(["bad", "good"], counts, color=[RUST, BLUE], width=0.55)
    for bar, count in zip(bars, counts):
        a.annotate(f"{count} ({decimal(100 * count / len(y), 1)} %)",
                   (bar.get_x() + bar.get_width() / 2, count),
                   xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    a.set(ylabel="Число наблюдений", ylim=(0, max(counts) * 1.22), xlabel="Класс")
    a.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    for code, label, colour, marker in ((0, "bad", RUST, "x"), (1, "good", BLUE, "o")):
        rows = train[y[train] == code]
        b.scatter(X[rows, 2], X[rows, 3], marker=marker, s=14,
                  c=colour, alpha=0.63, linewidths=0.6, label=label)
    b.axhline(0, color="0.82", lw=0.55, zorder=-1)
    b.axvline(0, color="0.82", lw=0.55, zorder=-1)
    b.set(xlabel=r"Компонента автокорреляции $x_3$",
          ylabel=r"Компонента автокорреляции $x_4$", xlim=(-1.08, 1.08), ylim=(-1.08, 1.08))
    b.legend(loc="lower left", ncol=2, handletextpad=0.3, columnspacing=0.8,
             frameon=True, edgecolor="none", facecolor="white", framealpha=0.88)
    save(fig, "data_overview.png")


def cv_comparison(folds, order):
    samples = [folds.loc[folds.model == model, "roc_auc"].to_numpy() for model in order]
    means = [v.mean() for v in samples]
    deviations = [v.std(ddof=1) for v in samples]
    y = np.arange(len(order))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.2), layout="constrained")
    a.barh(y, means, xerr=deviations, height=0.57,
           color=[COLORS[model] for model in order], alpha=0.81,
           error_kw={"lw": 0.9, "capsize": 2.5, "ecolor": "#272727"})
    a.set_yticks(y, [NAMES[model] for model in order])
    a.invert_yaxis()
    a.set(xlim=(0, 1.04), xlabel="Среднее ROC-AUC ± SD")
    a.set_xticks(np.arange(0, 1.01, 0.25))
    bp = b.boxplot(samples, positions=y, orientation="horizontal", widths=0.54,
                   patch_artist=True, manage_ticks=False,
                   medianprops={"color": "#111111", "lw": 1.2},
                   flierprops={"marker": "o", "markersize": 3.0, "markerfacecolor": "none"})
    for patch, model in zip(bp["boxes"], order):
        patch.set(facecolor=COLORS[model], alpha=0.53)
    b.set_yticks(y, [NAMES[model] for model in order])
    b.invert_yaxis()
    b.set(xlabel="ROC-AUC на отдельных разбиениях", xlim=(0.46, 1.015))
    for ax in (a, b):
        ax.grid(axis="x", alpha=0.16)
        ax.set_axisbelow(True)
    save(fig, "cv_comparison.png")


def search_heatmap(search, params):
    search = search[search.model.eq("svm")].copy()
    parsed = [json.loads(p) for p in search.params]
    search["C"] = [p["C"] for p in parsed]
    search["gamma"] = [p["gamma"] for p in parsed]
    matrix = search.pivot(index="gamma", columns="C", values="mean_auc").sort_index()
    values = matrix.to_numpy()
    fig, a = plt.subplots(figsize=(4.8, 2.42), layout="constrained")
    img = a.imshow(values, aspect="auto", cmap="Blues", origin="lower")
    for row, gamma in enumerate(matrix.index):
        for col, c in enumerate(matrix.columns):
            v = values[row, col]
            colour = "white" if img.norm(v) >= 0.60 else "#151515"
            a.text(col, row, decimal(v, 4), ha="center", va="center", color=colour,
                   fontweight="bold" if c == params["C"] and gamma == params["gamma"] else "normal")
            if c == params["C"] and gamma == params["gamma"]:
                a.add_patch(plt.Rectangle((col-0.48, row-0.47), 0.96, 0.94,
                                          fill=False, lw=1.5, edgecolor="#e79d36"))
    a.set_xticks(range(len(matrix.columns)), [f"{v:g}" for v in matrix.columns])
    a.set_yticks(range(len(matrix.index)), [f"{v:g}" for v in matrix.index])
    a.set(xlabel=r"Штраф $C$", ylabel=r"Параметр ядра $\gamma$")
    bar = fig.colorbar(img, ax=a, fraction=0.065, pad=0.05)
    bar.set_label("Среднее ROC-AUC")
    save(fig, "search_svm.png")


def test_curves(scores, metrics, order):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.6))
    fig.subplots_adjust(bottom=0.31, top=0.98, left=0.095, right=0.985, wspace=0.34)
    handles = []
    for model in order:
        group = scores[scores.model.eq(model)]
        fpr, tpr, _ = roc_curve(group.y, group.score)
        precision, recall, _ = precision_recall_curve(group.y, group.score)
        sty = {"color": COLORS[model], "linestyle": STYLES[model]}
        a.plot(fpr, tpr, **sty)
        b.step(recall, precision, where="post", **sty)
        metric = metrics.loc[model]
        label = f"{NAMES[model]}  {decimal(metric.roc_auc)} / {decimal(metric.average_precision)}"
        handles.append(Line2D([], [], label=label, **sty))
    a.set(xlabel="Доля ложных срабатываний", ylabel="Доля верных обнаружений")
    b.set(xlabel="Полнота", ylabel="Точность")
    for ax in (a, b):
        ax.set(xlim=(-0.025, 1.025), ylim=(-0.025, 1.035))
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.grid(alpha=0.17)
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
               title="ROC-AUC / AP", title_fontsize=8.5, handlelength=2.1, columnspacing=1.0,
               handletextpad=0.5, labelspacing=0.28)
    save(fig, "test_curves.png")


def threshold_and_confusion(thresholds, confusion, metrics, winner, operating_point):
    frame = thresholds[thresholds.model.eq(winner)].sort_values("threshold")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.95),
                               width_ratios=(1.35, 1.0), layout="constrained")
    for key, label, color, style in (
        ("precision", "Точность", BLUE, "-"),
        ("recall", "Полнота", RUST, "--"),
        ("f1", "F1", "#222222", "-."),
    ):
        a.plot(frame.threshold, frame[key], label=label, color=color, ls=style, lw=1.15)
    a.axvline(operating_point, ls=":", lw=1.1, color="#454545")
    a.set(xlabel="Порог решающей оценки", ylabel="Значение метрики", ylim=(-0.035, 1.045))
    a.grid(alpha=0.16)
    a.legend(loc="lower left", ncol=2, fontsize=8.0, handlelength=1.7, columnspacing=0.6,
             frameon=True, edgecolor="none", facecolor="white", framealpha=0.90)
    row = confusion.loc[winner]
    counts = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
    fractions = counts / counts.sum(axis=1, keepdims=True)
    b.imshow(fractions, vmin=0.0, vmax=1.0, cmap="Blues", aspect="equal")
    for i, j in np.ndindex(2, 2):
        txt = f"{decimal(fractions[i,j] * 100, 1)} %\n({counts[i,j]})"
        b.text(j, i, txt, ha="center", va="center",
               color="white" if fractions[i,j] > 0.58 else "#222222")
    b.set_xticks([0, 1], ["bad", "good"])
    b.set_yticks([0, 1], ["bad", "good"])
    b.set(xlabel="Предсказанный класс", ylabel="Истинный класс",
          title=f"{NAMES[winner]}, F1 = {decimal(metrics.loc[winner, 'f1'])}")
    save(fig, "threshold_confusion.png")


def feature_importance(table):
    top = table.nlargest(10, "mean").sort_values("mean")
    fig, ax = plt.subplots(figsize=(5.65, 2.9), layout="constrained")
    y = np.arange(len(top))
    ax.errorbar(top["mean"], y, xerr=top["std"], fmt="o", ms=4, color=BLUE,
                ecolor=BLUE, elinewidth=1.1, capsize=2)
    ax.set_yticks(y, top.feature)
    ax.axvline(0, ls="--", lw=0.7, color="#414141")
    ax.set(xlabel="Уменьшение ROC-AUC при перестановке")
    ax.grid(axis="x", alpha=0.16)
    save(fig, "importance.png")


def model_results():
    info = json.loads((RESULTS / "models.json").read_text(encoding="utf-8"))
    order, winner = info["model_order"], info["winner"]
    table = pd.read_csv(RESULTS / "metrics.csv")
    metrics = table[table.split.eq("test")].set_index("model")
    cv_comparison(pd.read_csv(RESULTS / "cv_scores.csv"), order)
    search_heatmap(pd.read_csv(RESULTS / "search.csv"), info["params"]["svm"])
    test_curves(pd.read_csv(RESULTS / "test_scores.csv"), metrics, order)
    threshold_and_confusion(pd.read_csv(RESULTS / "threshold.csv"),
                            pd.read_csv(RESULTS / "confusion.csv").set_index("model"),
                            metrics, winner, info["thresholds"][winner])
    feature_importance(pd.read_csv(RESULTS / "importance.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data-only", action="store_true")
    group.add_argument("--results-only", action="store_true")
    args = parser.parse_args()
    if args.data_only:
        data_overview()
    else:
        model_results()


if __name__ == "__main__":
    main()
