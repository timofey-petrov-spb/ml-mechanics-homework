"""Независимая сверка разбиений, прогнозов МНК и ошибок обеих мощностей."""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLOSE = np.testing.assert_allclose


def check_scores(record, obs, pred):
    obs, pred = np.asarray(obs), np.asarray(pred)
    error = obs - pred
    assert len(obs) == record.n == record.n_mape and (obs != 0).all()
    assert record.n_ge1 == (abs(obs) >= 1).sum()
    CLOSE(record.mae, np.mean(abs(error)), atol=1e-10)
    CLOSE(record.rmse, np.sqrt(np.mean(error**2)), atol=1e-10)
    CLOSE(record.r2, 1 - error @ error / np.sum((obs - obs.mean())**2), atol=1e-10)
    ape = 100 * abs(error / obs)
    CLOSE(record.mape_pct, ape.mean(), atol=1e-9)
    CLOSE(record.mape_ge1_pct, ape[abs(obs) >= 1].mean(), atol=1e-9)


def check_regimes(train, test):
    """Проверка влияния границ частичной нагрузки и знаков при экстраполяции."""
    table = pd.read_csv(RESULTS / "regimes.csv").set_index(["target", "regime", "model"])
    days = train.index.normalize().unique()
    intervals = np.array_split(days[8:], 4)
    for key, field in [("electric", "power_kw"), ("shaft", "shaft_power_kw")]:
        for regime, low, high in [("partial", 3, 5.75), ("partial_core", 3.5, 5.5)]:
            active = ((train.is_operate == 1) & (train.rotor_rpm >= .2*21.47)
                      & (abs(train.pitch_deg + 5) <= 2)
                      & train.wind_ms.between(low, high, inclusive="left"))
            sample = train[active]
            for model, power in [("mean", 0), ("linear", 1), ("wind_cube", 3)]:
                obs, pred = [], []
                for interval in intervals:
                    fit = sample[sample.index < interval[0] - timedelta(days=1)]
                    held = sample[sample.index.normalize().isin(interval)]
                    if len(fit) < 3 or held.empty:
                        continue
                    a, b = np.polynomial.polynomial.polyfit(fit.wind_ms**power, fit[field], 1) \
                        if power else (fit[field].mean(), 0.)
                    pred.extend(a + b*held.wind_ms**power)
                    obs.extend(held[field])
                obs, pred = np.array(obs), np.array(pred)
                row = table.loc[key, regime, model]
                assert len(obs) == row.n_oof and len(sample) == row.n_train
                CLOSE(row.rmse_oof, np.mean((obs-pred)**2)**.5)
                CLOSE(row.mape_pct_oof, np.mean(abs((obs-pred)/obs))*100)
            if regime == "partial":
                a, b = np.polynomial.polynomial.polyfit(sample.wind_ms**3, sample[field], 1)
                regulated = ((test.is_operate == 1) & (test.rotor_rpm >= .2*21.47)
                             & (test.pitch_deg > -3) & test.wind_ms.between(5.75, 11, inclusive="left"))
                points = test[regulated]
                obs, pred = points[field], a + b*points.wind_ms**3
                row = table.loc[key, "above_pitch", "partial_extrapolation"]
                assert len(points) == row.n_test
                CLOSE(row.bias, (obs-pred).mean())
                CLOSE(row.rmse_test, ((obs-pred)**2).mean()**.5)
                CLOSE(row.mape_pct_test, (abs((obs-pred)/obs)).mean()*100)
                sign = -1 if key == "electric" else 1
                assert (obs*sign > 0).all() and (pred*sign > 0).all()
                CLOSE((abs(pred)-abs(obs)).mean(), -sign*row.bias)


def main():
    data = pd.read_csv(ROOT / "data" / "observations.csv", parse_dates=["time"])
    active = data.is_operate + data.is_startup + data.is_shutdown > 0
    data = data.loc[active].sort_values("time").set_index("time")
    assert len(data) == 425 and data.index.is_unique and data.run.nunique() == 25
    train, test = data.loc[:"2020-02-28"], data.loc["2020-03-02":]
    assert (len(train), len(test)) == (367, 58)
    assert train.index.max() + timedelta(days=1) < test.index.min()
    metrics = pd.read_csv(RESULTS / "metrics.csv").set_index(["target", "model", "split"])
    predictions = pd.read_csv(RESULTS / "test_predictions.csv", parse_dates=["time"]).set_index("time")
    periods = pd.read_csv(RESULTS / "test_groups.csv")
    assert metrics.index.is_unique and len(metrics) == 88
    v, n, b = data[["wind_ms", "rotor_rpm", "pitch_deg"]].to_numpy().T
    # Воспроизводим квадратичные полиномы в исходных единицах без конвейера sklearn.
    matrix = np.column_stack([np.ones(len(data)), v, b, v*v, b*b, v*b, n, n*n, v*n, n*b])
    for key, field in [("electric", "power_kw"), ("shaft", "shaft_power_kw")]:
        table = predictions.loc[predictions.target == key]
        assert table.index.equals(test.index)
        CLOSE(table.target_kw, test[field])
        CLOSE(table.baseline, train[field].mean())
        for model in metrics.loc[key].index.get_level_values("model").unique():
            check_scores(metrics.loc[key, model, "test"], test[field], table["pred_"+model])
        for model, p in [("full_poly2", 10), ("wind_pitch2", 6)]:
            x = matrix[:, :p]
            coeff = np.linalg.lstsq(x[:len(train)], train[field].values, rcond=None)[0]
            CLOSE(table["pred_"+model], x[len(train):] @ coeff, atol=1e-8)
            check_scores(metrics.loc[key, model, "train"], train[field], x[:len(train)] @ coeff)
        total = np.sum((test[field]-table.prediction)**2 - (test[field]-train[field].mean())**2)
        for group in periods.group.unique():
            rows = periods[(periods.target == key) & (periods.group == group)]
            assert rows.n.sum() == len(test)
            CLOSE(rows.delta_sse.sum(), total)
    for name, split, size in [("validation_predictions", "oof", 261),
                              ("interpolation", "interpolation", 268)]:
        table = pd.read_csv(RESULTS / (name+".csv"), parse_dates=["time"])
        groups = table.groupby(["target", "model"])
        assert len(groups) == 22
        reference = groups.get_group(("electric", "mean"))[["time", "fold"]].reset_index(drop=True)
        for (target, model), frame in groups:
            assert len(frame) == frame.time.nunique() == size
            assert frame.time.isin(train.index).all()
            assert frame[["time", "fold"]].reset_index(drop=True).equals(reference)
            check_scores(metrics.loc[target, model, split], frame.y, frame.pred)
            if split == "oof" and model in ["mean", "full_poly2"]:
                y = train["power_kw" if target == "electric" else "shaft_power_kw"]
                for _, block in frame.groupby("fold"):
                    mask = train.index < block.time.min().normalize() - timedelta(days=1)
                    if model == "mean":
                        CLOSE(block.pred, y[mask].mean())
                    else:
                        coef = np.linalg.lstsq(matrix[:len(train)][mask], y[mask], rcond=None)[0]
                        CLOSE(block.pred, matrix[train.index.get_indexer(block.time)] @ coef, atol=1e-8)
    check_regimes(train, test)
    print("Сверены 58 тестовых окон, 261 прогноз по времени и 268 интерполяционных прогнозов"
          " для каждой из 11 моделей двух каналов.")


if __name__ == "__main__":
    main()
