"""Исходная таблица UCI для трёх серий расчётов POP2."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "vconst_corr", "vconst_2", "vconst_3", "vconst_4", "vconst_5", "vconst_7",
    "ah_corr", "ah_bolus", "slm_corr", "efficiency_factor", "tidal_mix_max",
    "vertical_decay_scale", "convect_corr", "bckgrnd_vdc1", "bckgrnd_vdc_ban",
    "bckgrnd_vdc_eq", "bckgrnd_vdc_psim", "Prandtl",
]
TEST_STUDY = 3
SEED = 123067
SHA256 = "8a892cbb056072e84749aed7409d6f17c7b4a1c899fc98ce52dc2af8b727ff9c"


def load_data():
    path = ROOT / "data" / "pop_failures.dat"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Исходный файл отличается от опубликованной таблицы UCI.")
    df = pd.read_csv(path, sep=r"\s+")
    if df.columns.tolist() != ["Study", "Run", *FEATURES, "outcome"]:
        raise ValueError("Изменились состав или порядок исходных каналов.")
    return df


def main():
    df = load_data()
    x = df[FEATURES]
    study = df.groupby("Study")
    if df.duplicated(["Study", "Run"]).any() or study.size().to_dict() != {1: 180, 2: 180, 3: 180}:
        raise ValueError("Нарушена идентификация запусков.")
    if not np.isfinite(x).all().all() or not x.ge(0).all().all() or not x.le(1).all().all():
        raise ValueError("Некорректные значения параметров.")
    if set(df.outcome) != {0, 1}:
        raise ValueError("Неизвестный код завершения расчёта.")
    train = x[df.Study != TEST_STUDY]
    corr = train.corr().abs()
    pair_corr = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    q25, q75 = train.quantile(.25), train.quantile(.75)
    span = q75 - q25
    occupied = [np.unique(np.minimum((values * len(block)).astype(int), len(block)-1)).size
                for _, block in study for values in block[FEATURES].to_numpy().T]
    report = {
        "n": len(df), "p": len(FEATURES), "n_train": len(train), "n_test": len(df)-len(train),
        "failures": int(df.outcome.eq(0).sum()), "missing": int(x.isna().sum().sum()),
        "constant": x.columns[x.nunique() == 1].tolist(),
        "duplicates": int(x.duplicated().sum()), "min": float(x.min().min()),
        "max": float(x.max().max()), "train_sd_min": float(train.std().min()),
        "train_sd_max": float(train.std().max()),
        "outside_train_fences": int((x.lt(q25-1.5*span) | x.gt(q75+1.5*span)).any(axis=1).sum()),
        "strata_min": int(min(occupied)), "strata_max": int(max(occupied)),
        "max_abs_corr": float(pair_corr.max()), "corr_pair": list(pair_corr.idxmax()),
        "series": [{"study":int(k), "n":len(block), "failed":int(block.outcome.eq(0).sum())}
                   for k, block in study],
    }
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
