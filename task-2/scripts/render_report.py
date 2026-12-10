"""Подстановка результатов расчёта в исходный текст отчёта LaTeX."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NAMES = {"dummy": "Базовая", "logit": "Логит", "knn": "kNN", "svm": "SVM",
         "tree": "Дерево", "forest": "Лес", "boost": "Бустинг"}
SYMBOLS = {"C": "C", "gamma": r"\gamma", "n_neighbors": "k", "weights": "w",
           "max_depth": "d", "min_samples_leaf": "m", "n_estimators": "T",
           "max_features": "p_s", "max_iter": "T", "max_leaf_nodes": "L",
           "learning_rate": r"\eta"}


def number(value, digits=3):
    return f"{value:.{digits}f}".replace(".", "{,}")


def parameter(key, value):
    if value is None:
        return r"\infty"
    if key == "max_features":
        return r"\sqrt{p}" if value == "sqrt" else f"{value:g}p".replace(".", "{,}")
    if key == "weights":
        return r"\text{равн.}" if value == "uniform" else r"1/r"
    return str(value).replace(".", "{,}")


def parameters(values, grid=False):
    parts = []
    for key, x in values.items():
        if grid:
            item = r"\{" + r";\, ".join(parameter(key, v) for v in x) + r"\}"
        else:
            item = parameter(key, x)
        parts.append("$" + SYMBOLS[key] + "=" + item + "$")
    return ", ".join(parts) if parts else "---"


def pick(rows, **conditions):
    return next(row for row in rows if all(row[k] == v for k, v in conditions.items()))


def context():
    info = json.loads((RESULTS / "models.json").read_text(encoding="utf-8"))
    trees = json.loads((RESULTS / "tree_summary.json").read_text(encoding="utf-8"))
    data = pd.read_csv(ROOT / "data/ionosphere.data", header=None)
    split = pd.read_csv(RESULTS / "split.csv")
    train_ids = split.loc[split.split == "train", "row_id"].to_numpy() - 1
    test_ids = split.loc[split.split == "test", "row_id"].to_numpy() - 1
    measured = pd.read_csv(RESULTS / "metrics.csv")
    folds = pd.read_csv(RESULTS / "cv_scores.csv")
    metrics = {key: block.set_index("model").to_dict("index") for key, block in measured.groupby("split")}
    spread = folds.groupby("model").roc_auc.agg(["std", "min", "max"]).to_dict("index")
    scores = pd.read_csv(RESULTS / "test_scores.csv")
    confusion = pd.read_csv(RESULTS / "confusion.csv").set_index("model").to_dict("index")
    thresholds = pd.read_csv(RESULTS / "threshold.csv")
    importance = pd.read_csv(RESULTS / "importance.csv").sort_values("mean", ascending=False)
    search = pd.read_csv(RESULTS / "search.csv")
    svm_grid = search.loc[search.model == "svm"]
    winner = info["winner"]
    best_test = metrics["test"][winner]
    best_cv = metrics["cv"][winner]
    tested = scores.loc[scores.model == winner].copy()
    components = data.iloc[tested.row_id.to_numpy()-1, :34].to_numpy(dtype=float)
    acf = components[:, ::2] + 1j * components[:, 1::2]
    tested["amplitude"] = np.abs(acf[:, 1:]).mean(axis=1)
    mistakes = tested.loc[tested.pred != tested.y].to_dict("records")
    good_median = tested.loc[(tested.y == 1) & (tested.pred == 1), "amplitude"].median()
    models = []
    for key in info["model_order"]:
        models.append(dict(key=key, name=NAMES[key], cv=metrics["cv"][key], test=metrics["test"][key],
                           sd=spread[key]["std"], matrix=confusion[key], threshold=info["thresholds"][key],
                           grid=parameters(info["grid"][key], True), params=parameters(info["params"][key])))
    cart = trees["cart"]
    forest = trees["forest"]
    boost = trees["boost"]
    n_good = int(data[34].eq("g").sum())
    return dict(models=models, best_name=NAMES[winner], winner=winner, best_cv=best_cv, best_test=best_test,
                best_sd=spread[winner]["std"], best_range=spread[winner], best_mat=confusion[winner],
                best_threshold=info["thresholds"][winner], best_default=metrics["test_default"][winner],
                chosen_curve=thresholds[(thresholds.model == winner) & thresholds.selected].iloc[0].to_dict(),
                ntotal=len(data), nall=len(data), n_unique=len(data.iloc[:, :34].drop_duplicates()),
                ng=n_good, nb=len(data)-n_good, ntrain=len(train_ids), ntest=len(test_ids),
                train_g=int(data.iloc[train_ids,34].eq("g").sum()), train_b=int(data.iloc[train_ids,34].eq("b").sum()),
                test_g=int(data.iloc[test_ids,34].eq("g").sum()), test_b=int(data.iloc[test_ids,34].eq("b").sum()),
                cv=metrics["cv"], test=metrics["test"], sd=spread, importance=importance.to_dict("records"),
                svm_params=info["params"]["svm"], svm_grid_max=svm_grid.mean_auc.max(),
                svm_grid_min=svm_grid.mean_auc.min(), wrong=mistakes, good_median=good_median,
                shallow=pick(cart, depth="2", min_leaf=1, part="valid"),
                deep=pick(cart, depth="all", min_leaf=1, part="valid"),
                deep_fit=pick(cart, depth="all", min_leaf=1, part="train"),
                best_cart=min((v for v in cart if v["part"] == "valid"), key=lambda v: v["error"]),
                rf_one=pick(forest["sizes"], kind="forest", trees=1),
                rf_many=pick(forest["sizes"], kind="forest", trees=128),
                cart_base=pick(forest["sizes"], kind="cart", trees=1),
                rf_sqrt=pick(forest["grid"], max_features="sqrt", min_leaf=1),
                rf_all=pick(forest["grid"], max_features="1.0", min_leaf=1),
                rf_leaf=pick(forest["grid"], max_features="sqrt", min_leaf=12),
                slow=pick(boost["stages"], learning_rate=.05, iteration=40),
                fast=pick(boost["stages"], learning_rate=.2, iteration=40),
                boost_small=pick(boost["grid"], max_nodes=3, min_leaf=10),
                boost_big=pick(boost["grid"], max_nodes=15, min_leaf=10),
                scale_cart=pick(trees["scaling"], model="CART"), scale_forest=pick(trees["scaling"], model="RF"))


def main():
    env = Environment(loader=FileSystemLoader(ROOT), undefined=StrictUndefined,
                      variable_start_string="<<", variable_end_string=">>",
                      block_start_string="<%", block_end_string="%>",
                      comment_start_string="<#", comment_end_string="#>", keep_trailing_newline=True)
    env.globals["n"] = number
    text = env.get_template("report_template.tex.j2").render(**context())
    (ROOT / "report.tex").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
