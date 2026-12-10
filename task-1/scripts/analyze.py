"""Блочная проверка регрессий электрической мощности SUMR-D."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wind_figures import plot_diagnostics, plot_regimes, plot_regularization


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
INPUTS = ["wind_ms", "rotor_rpm", "pitch_deg"]
MODELS = {
    "mean": ["v"],
    "linear": ["v"],
    "quadratic": ["v", "v2"],
    "wind_cube": ["v3"],
    "wind_poly3": ["v", "v2", "v3"],
    "full_poly2": ["v", "n", "b", "v2", "n2", "b2", "v_n", "v_b", "n_b"],
}
OPERATION = ["v", "v3", "n", "n3", "b", "v3_b"]
for method in ("oper_ols", "ridge", "lasso", "elastic_net"):
    MODELS[method] = OPERATION

ALPHAS = {
    "ridge": (0.01, 0.1, 1, 10, 100, 1000, 10000),
    "lasso": (0.001, 0.01, 0.1, 1, 10),
    "elastic_net": (0.001, 0.01, 0.1, 1, 10),
}


class PhysicalFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, names):
        self.names = names

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        v, n, b = np.asarray(X, dtype=float).T
        columns = {
            "v": v, "v2": v**2, "v3": v**3, "n": n, "n2": n**2, "n3": n**3,
            "b": b, "b2": b**2, "v_n": v*n, "v_b": v*b, "n_b": n*b,
            "v3_b": v**3*b,
        }
        return np.column_stack([columns[name] for name in self.names])


def build(model, alpha=None):
    if model == "mean":
        regressor = DummyRegressor(strategy="mean")
    elif model == "ridge":
        regressor = Ridge(alpha=alpha)
    elif model == "lasso":
        regressor = Lasso(alpha=alpha, max_iter=50000, tol=1e-5, precompute=True)
    elif model == "elastic_net":
        regressor = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=50000,
                               tol=1e-5, precompute=True)
    else:
        regressor = LinearRegression()
    return make_pipeline(PhysicalFeatures(MODELS[model]), StandardScaler(), regressor)


def evaluate(y, prediction):
    return dict(mae=mean_absolute_error(y, prediction),
                rmse=root_mean_squared_error(y, prediction), r2=r2_score(y, prediction))


def time_folds(blocks, rows, nfold, kind="forward"):
    """Дни в проверке остаются целыми. Сутки у границ исключаются из обучения."""
    groups = np.unique(blocks[rows])
    if kind == "forward":
        initial = max(2, int(np.ceil(0.4*len(groups))))
        windows = np.array_split(groups[initial:], nfold)
    else:
        windows = np.array_split(groups, nfold + 2)[1:-1]
    for window in windows:
        if not len(window):
            continue
        valid = rows[np.isin(blocks[rows], window)]
        left = blocks[rows] < window[0] - 1
        right = blocks[rows] > window[-1] + 1
        fit = rows[left if kind == "forward" else (left | right)]
        if len(fit) and len(valid):
            yield fit, valid


def choose_alpha(model, X, y, folds):
    if model not in ALPHAS:
        return None, []
    scores = []
    for alpha in ALPHAS[model]:
        residuals = []
        for fit, valid in folds:
            pipe = build(model, alpha).fit(X[fit], y[fit])
            residuals.extend(y[valid] - pipe.predict(X[valid]))
        scores.append(dict(model=model, alpha=alpha,
                           rmse=float(np.sqrt(np.mean(np.square(residuals))))))
    return min(scores, key=lambda row: row["rmse"])["alpha"], scores


def fit_models(data, blocks, train, test):
    X, y = data[INPUTS].to_numpy(), data.power_kw.to_numpy()
    outer = list(time_folds(blocks, train, 4))
    inner = [list(time_folds(blocks, fit, 3)) for fit, _ in outer]
    metrics, curves, folds, selected = [], [], [], {}
    models = {}
    for model in MODELS:
        oof = np.full(len(data), np.nan)
        for i, ((fit, valid), tune) in enumerate(zip(outer, inner), 1):
            alpha, _ = choose_alpha(model, X, y, tune)
            pred = build(model, alpha).fit(X[fit], y[fit]).predict(X[valid])
            oof[valid] = pred
            folds.append(dict(model=model, fold=i, alpha=alpha, n_fit=len(fit),
                              n_valid=len(valid), first=str(data.time.iloc[valid[0]]),
                              last=str(data.time.iloc[valid[-1]]), **evaluate(y[valid], pred)))
        alpha, curve = choose_alpha(model, X, y, outer)
        selected[model] = alpha
        curves.extend(curve)
        pipe = build(model, alpha).fit(X[train], y[train])
        models[model] = pipe
        where = np.flatnonzero(np.isfinite(oof))
        for split, rows, pred in [("train", train, pipe.predict(X[train])),
                                  ("oof", where, oof[where]),
                                  ("test", test, pipe.predict(X[test]))]:
            metrics.append(dict(model=model, split=split, n=len(rows), **evaluate(y[rows], pred)))

    metrics = pd.DataFrame(metrics)
    best = metrics.loc[metrics[metrics.split == "oof"].rmse.idxmin(), "model"]
    # Каждый класс оценивается на тех же внутренних пропусках; при настройке
    # параметров проверяемый интервал и соседние сутки недоступны.
    interpolation = []
    for i, (fit, valid) in enumerate(time_folds(blocks, train, 3, "interior"), 1):
        tune = list(time_folds(blocks, fit, 3))
        for model in MODELS:
            alpha, _ = choose_alpha(model, X, y, tune)
            pred = build(model, alpha).fit(X[fit], y[fit]).predict(X[valid])
            interpolation.append(pd.DataFrame(dict(model=model, time=data.time.iloc[valid],
                fold=i, y=y[valid], pred=pred, alpha=np.nan if alpha is None else alpha)))
    interpol = pd.concat(interpolation)
    interpol_scores = {key:dict(n=len(group), **evaluate(group.y, group.pred))
                       for key, group in interpol.groupby("model")}
    params = dict(model=best, alphas=selected, interpolation_model=best,
                  interpolation=interpol_scores[best], interpolation_by_model=interpol_scores)
    interpol.to_csv(RESULTS / "interpolation.csv", index=False)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(folds).to_csv(RESULTS / "outer_folds.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "regularization.csv", index=False)
    plot_regularization(pd.DataFrame(curves), FIGURES)
    return params, models


def coefficient_check(data, blocks, train, best, alphas):
    X, y = data[INPUTS].to_numpy(), data.power_kw.to_numpy()
    days = np.unique(blocks[train])
    grouped = {d: train[blocks[train] == d] for d in days}
    classes = list(dict.fromkeys(["wind_cube", "wind_poly3", "ridge", best]))
    classes = [model for model in classes if model != "mean"]
    rng = np.random.default_rng(123067)
    samples = [np.concatenate([grouped[d] for d in rng.choice(days, len(days))])
               for _ in range(120)]
    rows = []
    for model in classes:
        basis = MODELS[model]
        base = build(model, alphas[model]).fit(X[train], y[train])
        slopes = base[-1].coef_ / base[-2].scale_
        bootstrap = []
        for idx in samples:
            pipe = build(model, alphas[model]).fit(X[idx], y[idx])
            bootstrap.append(pipe[-1].coef_ / pipe[-2].scale_)
        matrix = np.array(bootstrap)
        for k, name in enumerate(basis):
            q05, q50, q95 = np.quantile(matrix[:, k], [0.05, 0.5, 0.95])
            rows.append(dict(model=model, term=name, estimate=slopes[k],
                             q05=q05, median=q50, q95=q95,
                             fraction_positive=np.mean(matrix[:, k] > 0),
                             fraction_negative=np.mean(matrix[:, k] < 0)))
    pd.DataFrame(rows).to_csv(RESULTS / "coefficients.csv", index=False)
    powers = PhysicalFeatures(["v", "v2", "v3"]).fit_transform(X[train])
    return np.corrcoef(powers.T).tolist()


def regime_check(data, blocks, train, test):
    X, y = data[INPUTS].to_numpy(), data.power_kw.to_numpy()
    v, n, b = X.T
    turning = (n >= 0.2 * 21.47) & data.is_operate.eq(1).to_numpy()
    fine = np.abs(b + 5.0) <= 2.0
    pc = (v >= 3) & (v < 5.75) & turning & fine
    core = (v >= 3.5) & (v < 5.5) & turning & fine
    upper = (v >= 5.75) & (v < 11) & turning
    regulated = upper & (b > -3.0)
    masks = {"partial":pc, "partial_core":core, "above_turning":upper,
             "above_pitch":regulated, "startup":data.is_startup.eq(1).to_numpy(),
             "shutdown":data.is_shutdown.eq(1).to_numpy()}
    reference = build("wind_cube").fit(X[train[pc[train]]], y[train[pc[train]]])
    coeff = reference[-1].coef_[0] / reference[-2].scale_[0]
    intercept = reference.predict([[0., 0., 0.]])[0]
    pc_train = train[pc[train]]
    days = np.unique(blocks[pc_train])
    by_day = {d:pc_train[blocks[pc_train] == d] for d in days}
    rng = np.random.default_rng(123067)
    slopes = []
    for _ in range(120):
        idx = np.concatenate([by_day[d] for d in rng.choice(days, len(days))])
        fit = build("wind_cube").fit(X[idx], y[idx])
        slopes.append(fit[-1].coef_[0] / fit[-2].scale_[0])
    rows = []
    folds = list(time_folds(blocks, train, 4))
    for name, mask in masks.items():
        ids = train[mask[train]]
        if len(ids) < 3:
            continue
        for model in ("linear", "wind_cube", "partial_extrapolation"):
            if model == "partial_extrapolation":
                fit = reference
                training_mask = pc
            else:
                fit = build(model).fit(X[ids], y[ids])
                training_mask = mask
            slope = fit[-1].coef_[0] / fit[-2].scale_[0]
            row = dict(regime=name, model=model, n_train=len(train[training_mask[train]]),
                       days_train=len(np.unique(blocks[train[training_mask[train]]])),
                       n_regime_train=len(ids), slope=slope)
            oof, obs = [], []
            for fold_train, fold_valid in folds:
                a = fold_train[training_mask[fold_train]]
                z = fold_valid[mask[fold_valid]]
                if len(a) < 3 or not len(z):
                    continue
                pipe = build("wind_cube" if model == "partial_extrapolation" else model).fit(X[a], y[a])
                obs.extend(y[z])
                oof.extend(pipe.predict(X[z]))
            if len(obs) > 1:
                row.update(n_oof=len(obs), rmse_oof=root_mean_squared_error(obs, oof))
            z = test[mask[test]]
            row.update(n_test=len(z), days_test=len(np.unique(blocks[z])))
            if len(z) > 1:
                pred = fit.predict(X[z])
                row.update(mean_kw=np.mean(y[z]), bias=np.mean(y[z]-pred),
                           rmse_test=root_mean_squared_error(y[z], pred))
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "regimes.csv", index=False)
    plot_regimes(data, train, test, pc, regulated, coeff, intercept, FIGURES)
    return {"cube_slope_partial":coeff, "cube_intercept_partial":intercept,
            "partial_bootstrap_q05_q95":np.quantile(slopes, [0.05, 0.95]).tolist(),
            "partial_bootstrap_fraction_positive":float(np.mean(np.asarray(slopes) > 0))}


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "observations.csv")
    source_rows = len(data)
    active = data[["is_operate", "is_startup", "is_shutdown"]].eq(1).any(axis=1)
    data = data.loc[active].copy()
    data.time = pd.to_datetime(data.time, format="mixed")
    data = data.sort_values("time").reset_index(drop=True)
    if not np.isfinite(data[INPUTS + ["power_kw"]]).all().all():
        raise ValueError("Исходные данные содержат пропуски или бесконечные значения.")
    if data.time.isna().any() or data.time.duplicated().any():
        raise ValueError("Временная ось неоднозначна.")
    blocks = (data.time - data.time.iloc[0].normalize()).dt.days.to_numpy()
    days = np.unique(blocks)
    first_test = days[int(0.8*len(days))]
    train = np.flatnonzero(blocks < first_test - 1)
    test = np.flatnonzero(blocks >= first_test)
    params, models = fit_models(data, blocks, train, test)
    best = params["model"]
    pipe = models[best]
    xtest = data.iloc[test][INPUTS].to_numpy()
    pred = pipe.predict(xtest)
    if best != "mean":
        slopes = pipe[-1].coef_ / pipe[-2].scale_
        intercept = pipe[-1].intercept_ - slopes @ pipe[-2].mean_
        unscaled = intercept + pipe[0].transform(xtest) @ slopes
        np.testing.assert_allclose(unscaled, pred, rtol=1e-10, atol=1e-10)
        params["equation_raw_units"] = dict(intercept=intercept, slopes=dict(zip(MODELS[best], slopes)),
                                           max_check_error=float(np.max(np.abs(pred-unscaled))))
    params["test_by_state"] = {}
    for flag in ["is_operate", "is_startup", "is_shutdown"]:
        mask = data.iloc[test][flag].eq(1).to_numpy()
        if mask.sum() > 1:
            obs = data.iloc[test].power_kw.to_numpy()[mask]
            params["test_by_state"][flag] = dict(n=int(mask.sum()), bias=np.mean(obs-pred[mask]),
                                                 **evaluate(obs, pred[mask]))
    residuals = data.iloc[test][["time", *INPUTS, "power_kw"]].copy()
    residuals["prediction"] = pred
    residuals["residual"] = residuals.power_kw - pred
    residuals.to_csv(RESULTS / "test_predictions.csv", index=False, float_format="%.8g")
    widths = np.arange(0, max(12, np.ceil(residuals.wind_ms.max())+1), 1.0)
    residuals["bin"] = pd.cut(residuals.wind_ms, widths, right=False)
    binned = residuals.groupby("bin", observed=True).agg(
        n=("residual", "size"), wind=("wind_ms", "mean"), bias=("residual", "mean"),
        measured=("power_kw", "mean"), pred=("prediction", "mean"))
    binned.to_csv(RESULTS / "residual_bins.csv")
    plot_diagnostics(residuals, binned, FIGURES)
    params.update(n_source=source_rows, n_total=len(data), n_train=len(train), n_test=len(test),
                  n_gap=len(data)-len(train)-len(test), days=len(days),
                  days_train=len(np.unique(blocks[train])), days_test=len(np.unique(blocks[test])),
                  train_range=[str(data.time.iloc[i]) for i in [train[0],train[-1]]],
                  test_range=[str(data.time.iloc[i]) for i in [test[0],test[-1]]],
                  residual_correlation_wind=residuals.wind_ms.corr(residuals.residual),
                  residual_correlation_pred=residuals.prediction.corr(residuals.residual),
                  test_bias=residuals.residual.mean(),
                  wind_power_correlations=coefficient_check(data, blocks, train, best, params["alphas"]))
    params.update(regime_check(data, blocks, train, test))
    (RESULTS / "summary.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(params, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
