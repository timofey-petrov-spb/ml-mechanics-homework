"""Сравнение классификаторов структуры ионосферы на вложенных разбиениях."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 123067
GRIDS = {
    "dummy": {},
    "logit": {"C": [0.1, 1, 10]},
    "knn": {"n_neighbors": [3, 7, 13], "weights": ["uniform", "distance"]},
    "svm": {"C": [0.5, 2, 8], "gamma": [0.01, 0.04, 0.16]},
    "tree": {"max_depth": [3, 6, None], "min_samples_leaf": [1, 4]},
    "forest": {"n_estimators": [32, 80], "max_features": ["sqrt", 0.6],
               "min_samples_leaf": [1, 3]},
    "boost": {"max_iter": [40, 90], "learning_rate": [0.05, 0.15],
              "max_leaf_nodes": [5, 11]},
}


def representatives(X, y):
    """Первые представители точных совпадений, в порядке исходных наблюдений."""
    _, first, groups = np.unique(X, axis=0, return_index=True, return_inverse=True)
    if not np.array_equal(y[first][groups], y):
        raise ValueError("Одинаковые векторы имеют несовместимые метки.")
    return np.sort(first), groups


def expand_split(first, groups, fit, valid):
    fit_ids = np.flatnonzero(np.isin(groups, groups[first[fit]]))
    valid_ids = np.flatnonzero(np.isin(groups, groups[first[valid]]))
    return fit_ids, valid_ids


def load_split():
    df = pd.read_csv(ROOT / "data" / "ionosphere.data", header=None)
    if df.shape != (351, 35) or not set(df[34]) == {"g", "b"}:
        raise ValueError("Некорректная структура исходной таблицы UCI.")
    X = df.iloc[:, :34].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Обнаружены пропущенные или бесконечные компоненты.")
    y = (df[34] == "g").to_numpy(dtype=int)
    first, groups = representatives(X, y)
    fit, test = train_test_split(np.arange(len(first)), test_size=0.2,
                                 stratify=y[first], random_state=SEED)
    train_idx, test_idx = expand_split(first, groups, fit, test)
    return X, y, train_idx, test_idx


def grouped_folds(X, y, splitter):
    first, groups = representatives(X, y)
    splits = splitter.split(X[first], y[first])
    return [expand_split(first, groups, fit, valid) for fit, valid in splits]


def outer_folds(X, y):
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    return grouped_folds(X, y, splitter)


def inner_folds(X, y):
    return grouped_folds(X, y, StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED))


def pipeline(name):
    models = {
        "dummy": DummyClassifier(strategy="prior"),
        "logit": LogisticRegression(max_iter=1500, random_state=SEED),
        "knn": KNeighborsClassifier(algorithm="brute", n_jobs=1),
        "svm": SVC(kernel="rbf"),
        "tree": DecisionTreeClassifier(random_state=SEED),
        "forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "boost": HistGradientBoostingClassifier(min_samples_leaf=8, early_stopping=False,
                                                 random_state=SEED),
    }
    scaler = StandardScaler() if name in {"logit", "knn", "svm"} else "passthrough"
    return Pipeline([("vary", VarianceThreshold()), ("scale", scaler), ("model", models[name])])


def scores(model, X):
    if hasattr(model, "decision_function"):
        # У логистической регрессии используем вероятность. У SVM -- отступ.
        if not hasattr(model, "predict_proba"):
            return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def parameters(values):
    return {key.removeprefix("model__"): val for key, val in values.items()}


def search(name, X, y, folds):
    if name == "dummy":
        return pipeline(name).fit(X, y), {}, []
    grid = {"model__" + param: values for param, values in GRIDS[name].items()}
    result = GridSearchCV(pipeline(name), grid, scoring="roc_auc", cv=folds,
                          n_jobs=1, refit=True, error_score="raise").fit(X, y)
    records = [dict(model=name, params=json.dumps(parameters(params), sort_keys=True),
                    mean_auc=mean, std_auc=std) for params, mean, std in
               zip(result.cv_results_["params"], result.cv_results_["mean_test_score"],
                   result.cv_results_["std_test_score"])]
    return result.best_estimator_, parameters(result.best_params_), records


def default_threshold(name):
    return 0.0 if name == "svm" else 0.5


def threshold_curve(name, y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    best = float(thresholds[np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))[-1]])
    if name == "dummy":
        best = default_threshold(name)
    frame = pd.DataFrame(dict(model=name, threshold=thresholds, precision=precision,
                              recall=recall, f1=f1, selected=(thresholds == best)))
    if name == "dummy" and not frame.selected.any():
        pred = score >= best
        alternative = pd.DataFrame([dict(model=name, threshold=best,
                                         precision=precision_score(y, pred, zero_division=0),
                                         recall=recall_score(y, pred), f1=f1_score(y, pred),
                                         selected=True)])
        frame = pd.concat([frame, alternative]).sort_values("threshold")
    return best, frame


def classification(y, score, threshold):
    labels = score >= threshold
    precision, recall, _ = precision_recall_curve(y, score)
    return dict(accuracy=accuracy_score(y, labels),
                balanced_accuracy=balanced_accuracy_score(y, labels),
                precision=precision_score(y, labels, zero_division=0),
                recall=recall_score(y, labels), f1=f1_score(y, labels),
                roc_auc=roc_auc_score(y, score), average_precision=average_precision_score(y, score),
                pr_auc=auc(recall, precision))


def one_outer(number, X, y, fit, valid):
    Xfit, yfit = X[fit], y[fit]
    inner = inner_folds(Xfit, yfit)
    records = []
    for name in GRIDS:
        model, params, _ = search(name, Xfit, yfit, inner)
        default = default_threshold(name)
        if name == "dummy":
            threshold = default
        else:
            inner_scores = np.empty(len(fit))
            for subtrain, subvalid in inner:
                submodel = clone(model).fit(Xfit[subtrain], yfit[subtrain])
                inner_scores[subvalid] = scores(submodel, Xfit[subvalid])
            threshold, _ = threshold_curve(name, yfit, inner_scores)
        score = scores(model, X[valid])
        records.append(dict(name=name, score=score, threshold=threshold, params=params,
                            fold_scores=classification(y[valid], score, threshold),
                            default_scores=classification(y[valid], score, default)))
    return number, valid, records


def importance_scores(name, X, y, splits, fold_params):
    means = []
    for number, (fit, valid) in enumerate(splits):
        model = pipeline(name).set_params(**{"model__"+k: v for k,v in fold_params[number].items()})
        model.fit(X[fit], y[fit])
        importance = permutation_importance(model, X[valid], y[valid], scoring="roc_auc",
                                            n_repeats=5, random_state=SEED + number, n_jobs=1)
        means.append(importance.importances_mean)
    frame = pd.DataFrame(dict(feature=[f"x{i:02}" for i in range(1, X.shape[1]+1)],
                              mean=np.mean(means, axis=0), std=np.std(means, axis=0, ddof=1)))
    return frame.sort_values("mean", ascending=False)


def run():
    RESULTS.mkdir(exist_ok=True)
    X, y, train_idx, test_idx = load_split()
    Xtrain, ytrain = X[train_idx], y[train_idx]
    splits = outer_folds(Xtrain, ytrain)
    with parallel_config(backend="loky", n_jobs=4, inner_max_num_threads=1):
        runs = Parallel()(delayed(one_outer)(i, Xtrain, ytrain, fit, valid)
                          for i, (fit, valid) in enumerate(splits))
    oof = {key: np.full((3, len(ytrain)), np.nan) for key in GRIDS}
    selections = {key: [] for key in GRIDS}
    cv, cv_default = [], []
    for i, valid, records in runs:
        for item in records:
            name = item["name"]
            oof[name][i//5,valid] = item["score"]
            selections[name].append(item["params"])
            ident = dict(model=name, repeat=i//5+1, fold=i%5+1, n=len(valid))
            cv.append(dict(**ident, threshold=item["threshold"],
                           params=json.dumps(item["params"], sort_keys=True), **item["fold_scores"]))
            cv_default.append(dict(**ident, **item["default_scores"]))

    frame = pd.DataFrame(cv)
    frame.to_csv(RESULTS / "cv_scores.csv", index=False)
    ranking = frame.groupby("model", sort=False).roc_auc.mean()
    winner = str(ranking.idxmax())
    metric_names = list(cv_default[0].keys())[4:]
    metrics = []
    for split_name, table in [("cv", frame), ("cv_default", pd.DataFrame(cv_default))]:
        for model, group in table.groupby("model", sort=False):
            metrics.append(dict(model=model, split=split_name, **group[metric_names].mean().to_dict()))

    estimators, thresholds, selected = {}, {}, {}
    searches, curves = [], []
    # Гиперпараметры на всей обучающей части выбираются трёхблочной КВ,
    # рабочие пороги -- исключительно по предсказаниям внешних проверок.
    final_search = inner_folds(Xtrain, ytrain)
    for name in GRIDS:
        assert np.isfinite(oof[name]).all()
        thresholds[name], curve = threshold_curve(name, ytrain, oof[name].mean(axis=0))
        curves.append(curve)
        model, params, table = search(name, Xtrain, ytrain, final_search)
        selected[name] = params
        estimators[name] = model
        searches.extend(table)
    explanation = importance_scores(winner, Xtrain, ytrain, splits, selections[winner])

    # Единая итоговая проверка всех зафиксированных моделей и порогов.
    scores_test, conf, conf_default = [], [], []
    for name, model in estimators.items():
        score = scores(model, X[test_idx])
        for split_name, threshold in [("test", thresholds[name]), ("test_default", default_threshold(name))]:
            pred = (score >= threshold).astype(int)
            metrics.append(dict(model=name, split=split_name, **classification(y[test_idx], score, threshold)))
            tn, fp, fn, tp = confusion_matrix(y[test_idx], pred, labels=[0, 1]).ravel()
            counts = dict(model=name, tn=tn, fp=fp, fn=fn, tp=tp)
            if split_name == "test":
                conf.append(counts)
                scores_test.append(pd.DataFrame(dict(model=name, row_id=test_idx+1,
                                                     y=y[test_idx], score=score, pred=pred)))
            else:
                conf_default.append(counts)
    pd.DataFrame(metrics).to_csv(RESULTS / "metrics.csv", index=False)
    pd.concat(scores_test).to_csv(RESULTS / "test_scores.csv", index=False)
    pd.DataFrame(conf).to_csv(RESULTS / "confusion.csv", index=False)
    pd.DataFrame(conf_default).to_csv(RESULTS / "confusion_default.csv", index=False)
    pd.DataFrame(searches).to_csv(RESULTS / "search.csv", index=False)
    pd.concat(curves).to_csv(RESULTS / "threshold.csv", index=False)
    explanation.to_csv(RESULTS / "importance.csv", index=False)
    split_index = pd.DataFrame(dict(row_id=np.arange(1,len(y)+1), y=y,
                                    split=np.where(np.isin(np.arange(len(y)), train_idx), "train", "test")))
    split_index.to_csv(RESULTS / "split.csv", index=False)
    info = dict(winner=winner, positive_label="g", thresholds=thresholds, params=selected,
                model_order=list(GRIDS), grid=GRIDS, train_n=len(train_idx), test_n=len(test_idx),
                constants=[int(j+1) for j in np.flatnonzero(np.ptp(Xtrain, axis=0)==0)],
                seed=SEED)
    (RESULTS / "models.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Обучение: {len(train_idx)}, тест: {len(test_idx)}. Выбран {winner}.")


def main():
    with threadpool_limits(limits=1):
        run()


if __name__ == "__main__":
    main()
