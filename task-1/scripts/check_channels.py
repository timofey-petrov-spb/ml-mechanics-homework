"""Сравнение электрического канала и механической мощности в рабочих интервалах."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    observations = pd.read_csv(ROOT / "data" / "observations.csv")
    working = observations.loc[observations["is_operate"] == 1].copy()
    limits = [0, 3, 4, 5.75, 7, 9, 11, float("inf")]
    working["wind_interval_ms"] = pd.cut(working.wind_ms, limits, right=False)
    if working.wind_interval_ms.isna().any():
        raise ValueError("Скорость ветра рабочего интервала выходит за пределы таблицы.")
    table = working.groupby("wind_interval_ms", observed=True).agg(
        count=("time", "size"),
        wind_ms=("wind_ms", "mean"),
        electrical_kw=("power_kw", "mean"),
        shaft_kw=("shaft_power_kw", "mean"),
        rotor_rpm=("rotor_rpm", "mean"),
        pitch_deg=("pitch_deg", "mean"),
    )
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    table.to_csv(results / "channels_by_wind.csv")
    print(table.to_string(float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main()
