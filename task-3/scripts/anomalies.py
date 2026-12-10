"""Проверка трёх геометрических оценок сбоя на независимой серии POP2."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from dataset import FEATURES, SEED, TEST_STUDY, load_data


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
QUANTILE = 0.95
PERMUTATIONS = 9999
METHODS = ["pca_q", "pca_t2", "isolation"]
SUCCESS_COLOR = "#316592"
FAILURE_COLOR = "#af3f25"


def outcome_summary(y):
    return {"n": len(y), "failures": int(y.sum()), "failure_rate": float(y.mean())}


def permutation_reference(y, score_matrix):
    """Нулевая модель: индексы сбоев равновероятны при известном числе сбоев."""
    m = int(y.sum())
    n = len(y)
    ranks = rankdata(score_matrix, axis=0, method="average")
    rng = np.random.default_rng(SEED)
    reference = np.empty((PERMUTATIONS, score_matrix.shape[1]))
    for i in range(PERMUTATIONS):
        indices = rng.choice(n, m, replace=False)
        reference[i] = (ranks[indices].sum(axis=0) - m * (m + 1) / 2) / (m * (n - m))
    return reference


def evaluate(y, test_scores, thresholds):
    reference = permutation_reference(y, test_scores[METHODS].to_numpy())
    largest = reference.max(axis=1)
    summary = {}
    for j, name in enumerate(METHODS):
        s = test_scores[name].to_numpy()
        threshold = float(thresholds[name])
        tn, fp, fn, tp = confusion_matrix(y, s >= threshold, labels=[0, 1]).ravel()
        auc = float(roc_auc_score(y, s))
        # Допуск обеспечивает одинаковый учёт ничьих при двух алгоритмах ROC-AUC.
        upper = reference[:, j] >= auc - 1e-12
        upper_joint = largest >= auc - 1e-12
        summary[name] = dict(
            threshold=threshold, roc_auc=auc, ap=float(average_precision_score(y, s)),
            tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), n_alarm=int(tp + fp),
            recall=float(tp / (tp + fn)), precision=float(tp / (tp + fp)) if tp + fp else None,
            median_failure=float(np.median(s[y])), median_success=float(np.median(s[~y])),
            auc_p_upper=float((1 + upper.sum()) / (1 + PERMUTATIONS)),
            auc_p_adjusted=float((1 + upper_joint.sum()) / (1 + PERMUTATIONS)),
            auc_null_q025_q975=np.quantile(reference[:, j], [0.025, 0.975]).tolist(),
        )
    return summary


def plot_plane(pca, train, failed):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35), sharex=True, sharey=True,
                             layout="constrained")
    for ax, mask, title in zip(axes, [train, ~train],
                               ["Серии обучения", "Отложенная серия"]):
        success = mask & ~failed
        failure = mask & failed
        ax.scatter(pca.pc1[success], pca.pc2[success], s=12, color=SUCCESS_COLOR,
                   alpha=0.46, linewidth=0, label=f"Успех ({success.sum()})")
        ax.scatter(pca.pc1[failure], pca.pc2[failure], marker="x", s=29, zorder=3,
                   color=FAILURE_COLOR, linewidth=1.1, label=f"Сбой ({failure.sum()})")
        ax.set(title=title, xlabel="ГК 1, отн. ед.")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper left", framealpha=0.9, fontsize=8,
                  facecolor="white", edgecolor="none")
    axes[0].set_ylabel("ГК 2, отн. ед.")
    fig.savefig(FIGURES / "failures_plane.png", dpi=250, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_distributions(test_scores, failed, thresholds):
    labels = [r"$Q_2$, отн. ед.$^2$", r"$T^2_2$, безразм.", r"$s_{\mathrm{IF}}$, безразм."]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.85), sharey=True, layout="constrained")
    for ax, method, label in zip(axes, METHODS, labels):
        scores = test_scores[method].to_numpy()
        for selected, color, name, style in [(~failed, SUCCESS_COLOR, "Успех", "-"),
                                               (failed, FAILURE_COLOR, "Сбой", "--")]:
            ordered = np.sort(scores[selected])
            # Рисуем ЭФР до обеих границ видимого интервала, включая 0 и 1.
            x = np.r_[min(scores.min(), thresholds[method]), ordered,
                      max(scores.max(), thresholds[method])]
            p = np.r_[0, np.arange(1, len(ordered) + 1) / len(ordered), 1]
            ax.step(x, p, where="post", c=color, ls=style, lw=1.4, label=name)
        ax.axvline(thresholds[method], color="#343434", lw=1.1, ls=":",
                   label="Порог обучения")
        ax.set(xlabel=label, ylim=(-0.025, 1.035))
    axes[0].set_ylabel("Накопленная доля")
    axes[2].legend(loc="lower right", fontsize=7.6, framealpha=0.92,
                   facecolor="white", edgecolor="none")
    fig.savefig(FIGURES / "failures_scores.png", dpi=250, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    df = load_data()
    pca = pd.read_csv(RESULTS / "pca_scores.csv")
    if not np.array_equal(df[["Study", "Run"]], pca[["Study", "Run"]]):
        raise ValueError("Ключи Study, Run в исходных данных и координатах PCA различаются.")
    train = df.Study.ne(TEST_STUDY).to_numpy()
    X = df.loc[:, FEATURES].to_numpy(dtype=float)

    forest = IsolationForest(n_estimators=300, max_samples=256, contamination="auto",
                             random_state=SEED, n_jobs=1).fit(X[train])
    coords = pca[["pc1", "pc2"]].to_numpy()
    means = coords[train].mean(axis=0)
    variances = coords[train].var(axis=0, ddof=1)
    scores = pd.DataFrame({
        "pca_q": pca.recon_q2,
        "pca_t2": np.sum((coords - means)**2 / variances, axis=1),
        "isolation": -forest.score_samples(X),
    })
    thresholds = scores.loc[train].quantile(QUANTILE, interpolation="linear")
    # К этому месту все оценки и пороги уже зафиксированы.
    failed = df.outcome.eq(0).to_numpy()
    metrics = evaluate(failed[~train], scores.loc[~train], thresholds)
    summary = dict(quantile=QUANTILE, permutations=PERMUTATIONS, forest_trees=forest.n_estimators,
                   forest_max_samples=forest.max_samples_, overall=outcome_summary(failed),
                   train=outcome_summary(failed[train]), test=outcome_summary(failed[~train]),
                   methods=metrics)
    records = df[["Study", "Run", "outcome"]].join(scores)
    for name in METHODS:
        records[f"flag_{name}"] = (scores[name] >= thresholds[name]).astype(int)
    records.to_csv(RESULTS / "anomaly_scores.csv", index=False)
    (RESULTS / "anomalies.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                            encoding="utf-8")
    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 9,
                         "axes.titlesize": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.grid": True, "grid.alpha": 0.15}):
        plot_plane(pca, train, failed)
        plot_distributions(scores.loc[~train], failed[~train], thresholds)


if __name__ == "__main__":
    main()
