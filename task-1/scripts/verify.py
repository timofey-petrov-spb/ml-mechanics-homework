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
    print("Сверены 58 тестовых окон, 261 прогноз по времени и 268 интерполяционных прогнозов"
          " для каждой из 11 моделей двух каналов.")


if __name__ == "__main__":
    main()
