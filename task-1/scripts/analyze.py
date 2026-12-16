"""Блочная проверка регрессий электрической мощности и мощности на валу SUMR-D."""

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

# Сравнение без частоты вращения проводится отдельно от исходного выбора модели.
CANDIDATES = tuple(MODELS)
MODELS["wind_pitch2"] = ["v", "b", "v2", "b2", "v_b"]
TARGETS = {"electric": "power_kw", "shaft": "shaft_power_kw"}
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
    y = np.asarray(y, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    if y.shape != pred.shape or not np.isfinite([y, pred]).all():
        raise ValueError("Невозможно сопоставить наблюдения и прогнозы.")
    # Никакой замены знаменателя на epsilon. Порог 1 кВт только для проверки чувствительности.
    nz = np.abs(y) > 0
    large = np.abs(y) >= 1
    def mape(mask):
        return 100 * np.mean(np.abs((y[mask] - pred[mask]) / y[mask])) if mask.any() else None
    return dict(n=len(y), mae=mean_absolute_error(y, pred),
                rmse=root_mean_squared_error(y, pred), r2=r2_score(y, pred) if len(y) > 1 else None,
                n_mape=int(nz.sum()), mape_pct=mape(nz),
                n_ge1=int(large.sum()), mape_ge1_pct=mape(large))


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
            if np.intersect1d(blocks[fit], blocks[valid]).size:
                raise ValueError("Пересечение дат обучения и проверки.")
            if kind == "forward" and blocks[fit].max() >= blocks[valid].min() - 1:
                raise ValueError("Нарушена хронология или суточный зазор.")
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


def fit_models(data, blocks, train, test, tables):
    X, y = data[INPUTS].to_numpy(), data.target_kw.to_numpy()
    outer = list(time_folds(blocks, train, 4))
    inner = [list(time_folds(blocks, fit, 3)) for fit, _ in outer]
    metrics, curves, folds, selected = [], [], [], {}
    models, validation = {}, []
    if len(outer) != 4 or any(len(splits) != 3 for splits in inner):
        raise ValueError("Недостаточно календарных блоков для вложенной проверки.")
    for model in MODELS:
        oof = np.full(len(data), np.nan)
        for i, ((fit, valid), tune) in enumerate(zip(outer, inner), 1):
            alpha, _ = choose_alpha(model, X, y, tune)
            pred = build(model, alpha).fit(X[fit], y[fit]).predict(X[valid])
            if np.isfinite(oof[valid]).any():
                raise ValueError("Проверочные окна учитываются повторно.")
            oof[valid] = pred
            validation.append(pd.DataFrame(dict(model=model, time=data.time.iloc[valid],
                                  fold=i, y=y[valid], pred=pred)))
            folds.append(dict(model=model, fold=i, alpha=alpha, n_fit=len(fit),
                              first=str(data.time.iloc[valid[0]]),
                              last=str(data.time.iloc[valid[-1]]), **evaluate(y[valid], pred)))
        alpha, curve = choose_alpha(model, X, y, outer)
        selected[model] = alpha
        curves.extend(curve)
        pipe = build(model, alpha).fit(X[train], y[train])
        models[model] = pipe
        where = np.flatnonzero(np.isfinite(oof))
        for split, rows, pred in [("train", train, pipe.predict(X[train])), ("oof", where, oof[where])]:
            metrics.append(dict(model=model, split=split, **evaluate(y[rows], pred)))

    cv = [r for r in metrics if r["split"] == "oof" and r["model"] in CANDIDATES]
    best = min(cv, key=lambda row: row["rmse"])["model"]
    # Прогнозы по тесту строятся только после выбора моделей и параметров.
    for model, pipe in models.items():
        metrics.append(dict(model=model, split="test", **evaluate(y[test], pipe.predict(X[test]))))
    # Все классы оцениваются на одинаковых пропусках. При настройке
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
    interpol_scores = {key:evaluate(group.y, group.pred)
                       for key, group in interpol.groupby("model")}
    params = dict(model=best, alphas=selected, interpolation_model=best,
                  interpolation=interpol_scores[best], interpolation_by_model=interpol_scores)
    for model, row in interpol_scores.items():
        metrics.append(dict(model=model, split="interpolation", **row))
    tables.update(metrics=pd.DataFrame(metrics), outer_folds=pd.DataFrame(folds),
                  regularization=pd.DataFrame(curves), interpolation=interpol,
                  validation_predictions=pd.concat(validation, ignore_index=True))
    return params, models


def coefficient_check(data, blocks, train, best, alphas, tables):
    X, y = data[INPUTS].to_numpy(), data.target_kw.to_numpy()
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
    tables["coefficients"] = pd.DataFrame(rows)
    powers = PhysicalFeatures(["v", "v2", "v3"]).fit_transform(X[train])
    return np.corrcoef(powers.T).tolist()


def regime_masks(data):
    v, n, b = data[INPUTS].to_numpy().T
    turning = (n >= 0.2 * 21.47) & data.is_operate.eq(1).to_numpy()
    fine = np.abs(b + 5.0) <= 2.0
    pc = (v >= 3) & (v < 5.75) & turning & fine
    core = (v >= 3.5) & (v < 5.5) & turning & fine
    upper = (v >= 5.75) & (v < 11) & turning
    regulated = upper & (b > -3.0)
    return {"partial":pc, "partial_core":core, "above_turning":upper,
             "above_pitch":regulated, "startup":data.is_startup.eq(1).to_numpy(),
             "shutdown":data.is_shutdown.eq(1).to_numpy()}


def regime_check(data, blocks, train, test, tables):
    X, y = data[INPUTS].to_numpy(), data.target_kw.to_numpy()
    masks = regime_masks(data)
    pc = masks["partial"]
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
        for model in ("mean", "linear", "wind_cube", "partial_extrapolation"):
            if model == "partial_extrapolation":
                fit = reference
                training_mask = pc
            else:
                fit = build(model).fit(X[ids], y[ids])
                training_mask = mask
            slope = fit[-1].coef_[0] / fit[-2].scale_[0] if model != "mean" else 0.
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
                row.update({key+"_oof": val for key, val in evaluate(obs, oof).items()})
            z = test[mask[test]]
            row.update(n_test=len(z), days_test=len(np.unique(blocks[z])))
            if len(z) > 1:
                pred = fit.predict(X[z])
                row.update(mean_kw=np.mean(y[z]), bias=np.mean(y[z]-pred))
                row.update({key+"_test": val for key, val in evaluate(y[z], pred).items()})
            rows.append(row)
    tables["regimes"] = pd.DataFrame(rows)
    return {"cube_slope_partial":coeff, "cube_intercept_partial":intercept,
            "partial_bootstrap_q05_q95":np.quantile(slopes, [0.05, 0.95]).tolist(),
            "partial_bootstrap_fraction_positive":float(np.mean(np.asarray(slopes) > 0))}


def export_tex_scores(scores, summary):
    """Тела двух таблиц отчёта. Порядок и точность столбцов совпадают."""
    labels = ["Среднее", "$v$", "$v,v^2$", "$v^3$", "$v,v^2,v^3$", "$Q(x)$",
              "$B$, МНК", "Ridge", "Lasso", "Elastic Net", r"$Q(v,\beta)$"]
    for target in TARGETS:
        frame = scores[scores.target == target].set_index(["model", "split"])
        lines = []
        for model, label in zip(MODELS, labels, strict=True):
            cells = [label]
            if model == "wind_pitch2":
                lines.append(r"\midrule")
            for split in ("train", "oof", "test"):
                row = frame.loc[(model, split), :]
                for key in ("mae", "rmse", "mape_pct", "r2"):
                    value = f"{row[key]:.2f}".replace(".", ",").replace("-", "−")
                    if key == "rmse" and split == "oof" and model == summary[target]["model"]:
                        value = r"\textbf{" + value + "}"
                    cells.append(value)
            lines.append(" & ".join(cells) + r" \\")
        (RESULTS / f"scores_{target}.tex").write_text("\n".join(lines)+"\n", encoding="utf-8", newline="\n")


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "observations.csv")
    source_rows = len(data)
    active = data[["is_operate", "is_startup", "is_shutdown"]].eq(1).any(axis=1)
    data = data.loc[active].copy()
    data.time = pd.to_datetime(data.time, format="mixed")
    data = data.sort_values("time").reset_index(drop=True)
    if not np.isfinite(data[INPUTS + list(TARGETS.values())]).all().all():
        raise ValueError("Исходные данные содержат пропуски или бесконечные значения.")
    if data.time.isna().any() or data.time.duplicated().any():
        raise ValueError("Временная ось неоднозначна.")
    blocks = (data.time - data.time.iloc[0].normalize()).dt.days.to_numpy()
    days = np.unique(blocks)
    first_test = days[int(0.8*len(days))]
    train = np.flatnonzero(blocks < first_test - 1)
    test = np.flatnonzero(blocks >= first_test)
    if blocks[train].max() >= blocks[test].min() - 1:
        raise ValueError("Обучение и тест не разделены суточным зазором.")
    data["state"] = np.select(
        [data.is_operate == 1, data.is_startup + data.is_shutdown == 2, data.is_startup == 1],
        ["operate", "both", "startup"], default="shutdown")
    if (data.is_operate * (data.is_startup + data.is_shutdown)).any():
        raise ValueError("Рабочие и переходные интервалы пересекаются.")
    summary = dict(n_source=source_rows, n_total=len(data), n_train=len(train), n_test=len(test),
                   n_gap=len(data)-len(train)-len(test), days=len(days),
                   days_train=len(np.unique(blocks[train])), days_test=len(np.unique(blocks[test])),
                   train_range=[str(data.time.iloc[i]) for i in [train[0],train[-1]]],
                   test_range=[str(data.time.iloc[i]) for i in [test[0],test[-1]]])
    all_tables = {}
    for channel, target in TARGETS.items():
        data["target_kw"] = data[target]
        tables = {}
        params, models = fit_models(data, blocks, train, test, tables)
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
        residuals = data.iloc[test][["time", "run", "state", *INPUTS, "target_kw"]].copy()
        residuals["model"] = best
        residuals["prediction"] = pred
        residuals["residual"] = residuals.target_kw - pred
        residuals["baseline"] = models["mean"].predict(xtest)
        residuals["delta_sse"] = residuals.residual**2 - (residuals.target_kw - residuals.baseline)**2
        residuals["ape_pct"] = 100 * (residuals.residual / residuals.target_kw.replace(0, np.nan)).abs()
        for label, model in models.items():
            residuals["pred_" + label] = model.predict(xtest)
        tables["test_predictions"] = residuals.copy()

        rows = []
        residuals["period"] = np.where(residuals.run == residuals.run.max(), "last", "earlier")
        residuals["high_wind"] = (residuals.state == "operate") & residuals.wind_ms.between(
            9, 11, inclusive="left")
        for field in ("run", "state", "period", "high_wind"):
            for name, grp in residuals.groupby(field):
                rows.append(dict(group=field, level=name, obs=grp.target_kw.mean(),
                                 pred=grp.prediction.mean(), bias=grp.residual.mean(),
                                 delta_sse=grp.delta_sse.sum(), **evaluate(grp.target_kw, grp.prediction),
                                 **{"mean_"+k: v for k,v in evaluate(grp.target_kw, grp.baseline).items()}))
        tables["test_groups"] = pd.DataFrame(rows)
        widths = np.arange(0, max(12, np.ceil(residuals.wind_ms.max())+1), 1.0)
        residuals["bin"] = pd.cut(residuals.wind_ms, widths, right=False)
        tables["residual_bins"] = residuals.groupby("bin", observed=True).agg(
            n=("residual", "size"), wind=("wind_ms", "mean"), bias=("residual", "mean"),
            measured=("target_kw", "mean"), pred=("prediction", "mean")).reset_index()
        params.update(residual_correlation_wind=residuals.wind_ms.corr(residuals.residual),
                      residual_correlation_pred=residuals.prediction.corr(residuals.residual),
                      test_bias=residuals.residual.mean(),
                      train_mean_kw=data.iloc[train].target_kw.mean(),
                      min_abs_kw=data.target_kw.abs().min(),
                      wind_power_correlations=coefficient_check(data, blocks, train, best, params["alphas"], tables))
        params.update(regime_check(data, blocks, train, test, tables))
        summary[channel] = params
        for key, frame in tables.items():
            frame.insert(0, "target", channel)
            all_tables.setdefault(key, []).append(frame)
        print(channel, best, params["alphas"])
    for key, frames in all_tables.items():
        all_tables[key] = pd.concat(frames, ignore_index=True)
        all_tables[key].to_csv(RESULTS / (key + ".csv"), index=False, lineterminator="\n")
    high = data[(data.state == "operate") & (data.wind_ms >= 9) & (data.wind_ms < 11)].copy()
    high["period"] = np.where(high.index.isin(train), "train", high.run)
    for channel in TARGETS:
        frame = all_tables["test_predictions"]
        predictions = frame[frame.target == channel].set_index("time").prediction
        high["pred_" + channel] = high.time.map(predictions)
    high.groupby("period", sort=False).agg(
        n=("time", "size"), wind_ms=("wind_ms", "mean"), rotor_rpm=("rotor_rpm", "mean"),
        pitch_deg=("pitch_deg", "mean"), electric_kw=("power_kw", "mean"),
        shaft_kw=("shaft_power_kw", "mean"), pred_electric_kw=("pred_electric", "mean"),
        pred_shaft_kw=("pred_shaft", "mean")).to_csv(RESULTS / "high_wind.csv", lineterminator="\n")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                     allow_nan=False), encoding="utf-8", newline="\n")
    export_tex_scores(all_tables["metrics"], summary)
    plot_regularization(all_tables["regularization"], FIGURES)
    plot_diagnostics(all_tables["test_predictions"], all_tables["residual_bins"], FIGURES)
    plot_regimes(data, regime_masks(data), summary, FIGURES)


if __name__ == "__main__":
    main()
