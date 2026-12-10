"""Базовые классификаторы и два контрольных опыта с общим циклом обучения MLP."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import hypergeom
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data import load_split


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 123067


def write_json(name, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    (RESULTS / name).write_text(text, encoding="utf-8")


def metrics(y, proba):
    labels = np.arange(proba.shape[1])
    predicted = proba.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=labels, zero_division=0)
    return {
        "ba": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro")),
        "roc_auc_ovr": float(roc_auc_score(y, proba, labels=labels,
                                           multi_class="ovr", average="macro")),
        "log_loss": float(log_loss(y, proba, labels=labels)),
        "per_class_f1": f1.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_precision": precision.tolist(),
        "per_class_support": support.tolist(),
        "confusion_matrix": confusion_matrix(y, predicted, labels=labels).tolist(),
    }


def candidate(name, value):
    if name == "logistic":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=value, solver="lbfgs", max_iter=3000,
                                                tol=1e-5, random_state=SEED))
    return HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=value, learning_rate=.1, l2_regularization=1.0,
        max_bins=127, early_stopping=False, random_state=SEED)


def fit_benchmarks():
    data = load_split()
    grid, chosen, probabilities = [], {}, {"y_test": data["y_test"]}
    begun = perf_counter()
    for name, candidates in (("logistic", [.1, 1., 10.]), ("boosting", [15, 31])):
        best_score = -np.inf
        for value in candidates:
            model = candidate(name, value)
            start = perf_counter()
            model.fit(data["X_train"], data["y_train"])
            fit_seconds = perf_counter() - start
            val = metrics(data["y_val"], model.predict_proba(data["X_val"]))
            row = dict(method=name, value=value, fit_seconds=fit_seconds,
                       val_macro_f1=val["macro_f1"], val_ba=val["ba"],
                       val_auc=val["roc_auc_ovr"], val_loss=val["log_loss"])
            grid.append(row)
            print(name, value, f'F1={row["val_macro_f1"]:.5f} ({fit_seconds:.2f} s)', flush=True)
            if val["macro_f1"] > best_score:
                best_score, best_model, best_row = val["macro_f1"], model, row
        report = {"value": best_row["value"], "fit_seconds": best_row["fit_seconds"]}
        if name == "logistic":
            layer = best_model.steps[-1][1]
            report.update(n_parameters=int(layer.coef_.size + layer.intercept_.size),
                          n_iterations=int(layer.n_iter_.max()))
        else:
            report.update(n_iterations=int(best_model.n_iter_),
                          n_trees=int(best_model.n_iter_ * best_model.n_trees_per_iteration_))
        for split in ("train", "val", "test"):
            proba = best_model.predict_proba(data[f"X_{split}"])
            report[split] = metrics(data[f"y_{split}"], proba)
            if split == "test":
                probabilities[name] = proba
        chosen[name] = report
    np.savez_compressed(RESULTS / "bench_predictions.npz", **probabilities)
    write_json("bench_models.json", {"grid": grid, "chosen": chosen, "selection": "val_macro_f1",
                                     "fit_seconds_total": sum(r["fit_seconds"] for r in grid),
                                     "wall_seconds": perf_counter() - begun})


def synthetic_data():
    rng = np.random.default_rng(SEED)
    X = rng.uniform(-1, 1, size=(16000, 2))
    y = (np.square(X).sum(axis=1) <= 2 / np.pi).astype(int)
    dev, test = train_test_split(np.arange(len(y)), train_size=6000,
                                 random_state=SEED, stratify=y)
    train, val = train_test_split(dev, train_size=4800, random_state=SEED+1, stratify=y[dev])
    return X, y, (train, val, test)


def synthetic_metrics(y, probability):
    predicted = probability.argmax(axis=1)
    n_pos = int((y == 1).sum())
    n_pred_pos = int((predicted == 1).sum())
    tp = int(((predicted == 1) & (y == 1)).sum())
    # При случайной связи и фиксированных полях таблицы TP гипергеометрично.
    p = float(hypergeom.sf(tp-1, len(y), n_pos, n_pred_pos))
    return dict(ba=float(balanced_accuracy_score(y, predicted)),
                log_loss=float(log_loss(y, probability, labels=[0, 1])),
                p_upper=p, predicted_positive=n_pred_pos, true_positive=tp)


def fit_controls():
    from dataclasses import asdict
    from networks import Config, fit, predict_proba

    X, y, parts = synthetic_data()
    train, val, test = parts
    rng = np.random.default_rng(SEED+2)
    shuffled = y.copy()
    for part in parts:
        shuffled[part] = rng.permutation(y[part])
    config = Config(width=32, depth=2, activation="relu", lr=.003, batch=256,
                    decay=.0001, optim="adamw")
    result = {"n_train": len(train), "n_val": len(val), "n_test": len(test),
              "config": asdict(config), "seed": SEED, "positive_test": int(y[test].sum())}
    grid = np.linspace(-1, 1, 201)
    xx, yy = np.meshgrid(grid, grid)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.1, 3.4),
                             layout="constrained")
    show = rng.choice(test, 260, replace=False)
    for (name, target, title), ax in zip((("clean", y, "Круговая граница"),
                                          ("shuffled", shuffled, "Переставленные метки")), axes):
        trained = fit(X[train], target[train], X[val], target[val], config, SEED,
                      max_epochs=90, patience=12)
        test_proba = predict_proba(trained, X[test])
        prior = np.bincount(target[train], minlength=2) / len(train)
        prior_proba = np.tile(prior, (len(test), 1))
        result[name] = {"network": synthetic_metrics(target[test], test_proba),
                        "constant": synthetic_metrics(target[test], prior_proba),
                        "best_epoch": trained["best_epoch"], "stop_epoch": trained["stop_epoch"],
                        "fit_seconds": trained["seconds"]}
        pred = predict_proba(trained, points)[:, 1].reshape(xx.shape)
        layer = ax.contourf(xx, yy, pred, np.linspace(0, 1, 21), cmap="RdBu_r", vmin=0, vmax=1)
        if pred.min() < .5 < pred.max():
            ax.contour(xx, yy, pred, [.5], colors="#161616", linewidths=1.15)
        if name == "clean":
            ax.add_patch(plt.Circle((0, 0), np.sqrt(2/np.pi), fill=False, lw=1.2,
                                    ls="--", color="#ffd231"))
        ax.scatter(X[show, 0], X[show, 1], c=target[show], s=6, cmap="RdBu_r",
                   vmin=0, vmax=1, edgecolors="white", linewidths=.27)
        ax.set(aspect="equal", xlabel=r"$x_1$, безразм.", title=title,
               xticks=[-1, -.5, 0, .5, 1], yticks=[-1, -.5, 0, .5, 1])
    axes[0].set_ylabel(r"$x_2$, безразм.")
    fig.colorbar(layer, ax=axes, label=r"$\hat P(Y=1\mid x)$", ticks=[0, .25, .5, .75, 1],
                 fraction=.06, shrink=.84)
    fig.savefig(FIGURES / "bench_controls.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    write_json("bench_controls.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("baselines", "controls", "all"), default="all")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    with threadpool_limits(limits=1), plt.rc_context({"font.family": "DejaVu Serif", "font.size": 9}):
        if args.part != "controls":
            fit_benchmarks()
        if args.part != "baselines":
            fit_controls()


if __name__ == "__main__":
    main()

