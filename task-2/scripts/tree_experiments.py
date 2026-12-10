"""Контрольные опыты с деревьями на пяти разбиениях обучающей выборки."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from models import load_split, outer_folds


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 123067
FOREST_SEEDS = [SEED + 1009 * i for i in range(5)]
COUNTS = [1, 4, 16, 64, 128]
DEPTHS = [1, 2, 3, 5, 8, None]
LEAF_SIZES = [1, 4, 12]
LEARNING_RATES = [0.05, 0.2]


def pipeline(estimator, scaled=False):
    steps = [VarianceThreshold()]
    if scaled:
        steps.append(StandardScaler())
    return make_pipeline(*steps, estimator)


def ranking_error(target, score):
    return 1.0 - roc_auc_score(target, score)


def make_forest(count, seed, features="sqrt", leaf=1):
    return RandomForestClassifier(n_estimators=count, max_features=features,
                                  min_samples_leaf=leaf, random_state=seed, n_jobs=1)


def tree_depth_experiment(X, y, folds):
    rows = []
    for depth in DEPTHS:
        for leaf in LEAF_SIZES:
            for fold, (train, valid) in enumerate(folds, start=1):
                tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                              random_state=SEED)
                clf = pipeline(tree).fit(X[train], y[train])
                for part, idx in [("train", train), ("valid", valid)]:
                    probability = clf.predict_proba(X[idx])[:, 1]
                    rows.append(dict(depth="all" if depth is None else str(depth),
                                     min_leaf=leaf, fold=fold, part=part,
                                     error=ranking_error(y[idx], probability),
                                     misclassification=np.mean(clf.predict(X[idx]) != y[idx])))
    return pd.DataFrame(rows)


def forest_experiments(X, y, folds):
    sizes, conditions = [], []
    for fold, (train, valid) in enumerate(folds, start=1):
        for seed in FOREST_SEEDS:
            # Первые k деревьев имеют те же начальные состояния, что и отдельный
            # RandomForestClassifier с n_estimators=k и тем же random_state.
            clf = pipeline(make_forest(max(COUNTS), seed)).fit(X[train], y[train])
            transformed = clf[:-1].transform(X[valid])
            score_sum = np.zeros(len(valid))
            for k, tree in enumerate(clf[-1].estimators_, start=1):
                score_sum += tree.predict_proba(transformed)[:, 1]
                if k in COUNTS:
                    sizes.append(dict(kind="forest", trees=k, seed=seed, fold=fold,
                                      error=ranking_error(y[valid], score_sum / k)))

            ordinary = pipeline(DecisionTreeClassifier(random_state=seed))
            ordinary.fit(X[train], y[train])
            score = ordinary.predict_proba(X[valid])[:, 1]
            sizes.append(dict(kind="cart", trees=1, seed=seed, fold=fold,
                              error=ranking_error(y[valid], score)))

        for features in ["sqrt", 0.5, 1.0]:
            for leaf in LEAF_SIZES:
                clf = pipeline(make_forest(64, SEED, features, leaf)).fit(X[train], y[train])
                score = clf.predict_proba(X[valid])[:, 1]
                conditions.append(dict(max_features=str(features), min_leaf=leaf,
                                       fold=fold, error=ranking_error(y[valid], score)))
    return pd.DataFrame(sizes), pd.DataFrame(conditions)


def boosting_experiments(X, y, folds):
    stages, conditions = [], []
    for fold, (train, valid) in enumerate(folds, start=1):
        for rate in LEARNING_RATES:
            estimator = HistGradientBoostingClassifier(
                learning_rate=rate, max_iter=160, max_leaf_nodes=7, min_samples_leaf=10,
                early_stopping=False, random_state=SEED)
            clf = pipeline(estimator).fit(X[train], y[train])
            transformed = clf[:-1].transform(X[valid])
            for k, prob in enumerate(clf[-1].staged_predict_proba(transformed), start=1):
                if k == 1 or k % 5 == 0:
                    stages.append(dict(iteration=k, learning_rate=rate, fold=fold,
                                       error=ranking_error(y[valid], prob[:, 1])))

        for nodes in [3, 7, 15]:
            for leaf in [5, 10, 20]:
                estimator = HistGradientBoostingClassifier(
                    learning_rate=0.1, max_iter=80, max_leaf_nodes=nodes, min_samples_leaf=leaf,
                    early_stopping=False, random_state=SEED)
                clf = pipeline(estimator).fit(X[train], y[train])
                score = clf.predict_proba(X[valid])[:, 1]
                conditions.append(dict(max_nodes=nodes, min_leaf=leaf, fold=fold,
                                       error=ranking_error(y[valid], score)))
    return pd.DataFrame(stages), pd.DataFrame(conditions)


def scaling_experiment(X, y, folds):
    rows = []
    for name in ["CART", "RF"]:
        for fold, (train, valid) in enumerate(folds, start=1):
            scores = []
            labels = []
            for scaled in [False, True]:
                estimator = (DecisionTreeClassifier(random_state=SEED) if name == "CART"
                             else make_forest(64, SEED))
                clf = pipeline(estimator, scaled).fit(X[train], y[train])
                scores.append(clf.predict_proba(X[valid])[:, 1])
                labels.append(clf.predict(X[valid]))
            rows.append(dict(model=name, fold=fold, n=len(valid),
                             raw_error=ranking_error(y[valid], scores[0]),
                             scaled_error=ranking_error(y[valid], scores[1]),
                             changed_labels=int(np.count_nonzero(labels[0] != labels[1]))))
    return pd.DataFrame(rows)


def heatmap(ax, values, xticks, yticks, xlabel, ylabel, title, low, high, decimals=3):
    ax.imshow(values, cmap="Blues", vmin=low, vmax=high, aspect="auto")
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        color = "white" if value > low + (high - low) * 0.59 else "#0a192a"
        ax.text(col, row, f"{value:.{decimals}f}".replace(".", ","), color=color,
                ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(xticks)), xticks)
    ax.set_yticks(range(len(yticks)), yticks)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.tick_params(length=0)


def save_figure(fig, filename):
    fig.savefig(FIGURES / filename, dpi=230, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def annotated_matrix(frame, row, column, order, columns):
    return (frame.pivot_table(index=row, columns=column, values="error")
            .reindex(index=order, columns=columns).to_numpy())


def plot_cart(depth):
    columns = ["all" if d is None else str(d) for d in DEPTHS]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained")
    matrices = [annotated_matrix(depth[depth.part == part], "min_leaf", "depth", LEAF_SIZES, columns)
                for part in ["train", "valid"]]
    for ax, values, title in zip(axes, matrices, ["Обучение", "Проверка"]):
        heatmap(ax, values, [1, 2, 3, 5, 8, "∞"], LEAF_SIZES, "Предельная глубина",
                "Минимум в листе", title, 0.0, max(m.max() for m in matrices))
    save_figure(fig, "tree_complexity.png")


def summarize_forest(sizes):
    # Сначала усредняем пять разбиений для каждого начального состояния,
    # затем считаем выборочное стандартное отклонение между инициализациями.
    by_seed = sizes.groupby(["kind", "trees", "seed"], as_index=False).error.mean()
    return by_seed.groupby(["kind", "trees"]).error.agg(["mean", "std"]).reset_index()


def plot_forest(sizes, conditions):
    quality = summarize_forest(sizes)
    rf = quality[quality.kind == "forest"]
    cart_mean = quality.loc[quality.kind == "cart", "mean"].iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    a.errorbar(rf.trees, rf["mean"], yerr=rf["std"], fmt="o-", color="#215c87",
               markersize=4, capsize=3, label="Лес, среднее ± SD")
    a.axhline(cart_mean, color="#a34536", ls="--", label="Одиночное CART")
    a.set_xscale("log", base=2)
    a.set_xticks(COUNTS, [str(k) for k in COUNTS])
    a.set(xlabel="Число деревьев", ylabel="1 − ROC-AUC", title="Разброс по инициализациям")
    a.legend(fontsize=8, loc="best")
    values = annotated_matrix(conditions, "min_leaf", "max_features", LEAF_SIZES,
                              ["sqrt", "0.5", "1.0"])
    heatmap(b, values, ["√p", "p/2", "p"], LEAF_SIZES, "Признаков на узел",
            "Минимум в листе", "Лес из 64 деревьев", values.min(), values.max())
    save_figure(fig, "tree_forest.png")


def plot_boost(stages, conditions):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    for rate, color, line in zip(LEARNING_RATES, ["#205f87", "#a34536"], ["-", "--"]):
        mean = stages[stages.learning_rate == rate].groupby("iteration").error.mean()
        a.plot(mean.index, mean, color=color, ls=line, label=f"η = {rate:g}".replace(".", ","))
    a.set(xlabel="Число итераций", ylabel="1 − ROC-AUC", title="Шаг градиентного бустинга")
    a.legend(fontsize=8)
    values = annotated_matrix(conditions, "min_leaf", "max_nodes", [5, 10, 20], [3, 7, 15])
    heatmap(b, values, [3, 7, 15], [5, 10, 20], "Предельное число листьев",
            "Минимум в листе", "80 итераций, η = 0,1", values.min(), values.max())
    save_figure(fig, "tree_boost.png")


def main():
    X, y, train_idx, _ = load_split()
    X, y = np.asarray(X)[train_idx], np.asarray(y)[train_idx]
    folds = list(outer_folds(X, y))[:5]
    if len(folds) != 5 or not np.array_equal(np.sort(np.concatenate([v for _, v in folds])),
                                              np.arange(len(y))):
        raise ValueError("Разбиения первой повторности не образуют полного цикла проверки.")
    RESULTS.mkdir(exist_ok=True, parents=True)
    FIGURES.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        depth = tree_depth_experiment(X, y, folds)
        sizes, forest = forest_experiments(X, y, folds)
        stages, boosting = boosting_experiments(X, y, folds)
        scaling = scaling_experiment(X, y, folds)
    for frame, tag in [(depth, "depth"), (sizes, "forest_seeds"), (forest, "forest_grid"),
                       (stages, "boost_stages"), (boosting, "boost_grid"), (scaling, "scaling")]:
        frame.to_csv(RESULTS / f"tree_{tag}.csv", index=False)
    records = lambda f: f.to_dict(orient="records")
    summary = dict(
        experiment=dict(folds=5, seeds=FOREST_SEEDS, n_train=len(y), error="1 - ROC-AUC"),
        cart=records(depth.groupby(["depth","min_leaf","part"], as_index=False)
                     [["error","misclassification"]].mean()),
        forest=dict(sizes=records(summarize_forest(sizes)),
                    grid=records(forest.groupby(["max_features","min_leaf"], as_index=False).error.mean())),
        boost=dict(stages=records(stages.groupby(["learning_rate","iteration"], as_index=False).error.mean()),
                   grid=records(boosting.groupby(["max_nodes","min_leaf"], as_index=False).error.mean())),
        scaling=records(scaling.groupby("model", as_index=False).agg(
            raw_error=("raw_error","mean"), scaled_error=("scaled_error","mean"),
            changed_labels=("changed_labels","sum"), n=("n","sum"))))
    (RESULTS / "tree_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                               encoding="utf-8")
    with plt.rc_context({"font.family":"DejaVu Serif", "font.size":9, "axes.titlesize":10,
                         "axes.spines.top":False, "axes.spines.right":False}):
        plot_cart(depth)
        plot_forest(sizes, forest)
        plot_boost(stages, boosting)


if __name__ == "__main__":
    main()
