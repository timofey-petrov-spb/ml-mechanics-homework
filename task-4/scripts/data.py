"""Исходные признаки UCI Sensorless Drive Diagnosis и фиксированное разбиение."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "Sensorless_drive_diagnosis.txt"
DATA_SHA256 = "366b8c5c564a5a4d07600db9180d2871f51489104b554f6320781514059f35a9"
SEED = 123067



def _read():
    if hashlib.sha256(DATA_FILE.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Исходный файл не совпадает с опубликованным UCI.")
    raw = np.loadtxt(DATA_FILE, dtype=np.float64)
    if raw.shape != (58509, 49) or not np.isfinite(raw).all():
        raise ValueError("Нарушена размерность или полнота таблицы.")
    y = raw[:, -1]
    if not np.array_equal(np.unique(y), np.arange(1, 12)):
        raise ValueError("Некорректные коды состояния привода.")
    return np.ascontiguousarray(raw[:, :48]), y.astype(np.int64) - 1


def split_indices(y):
    """Индексы строк с нуля, порядок совпадает с возвращаемыми массивами."""
    pool, test = train_test_split(np.arange(len(y)), train_size=8000,
                                  stratify=y, random_state=SEED)
    train, val = train_test_split(pool, train_size=6400, stratify=y[pool],
                                  random_state=SEED + 1)
    return dict(train=train, val=val, test=test)


def load_split():
    X, y = _read()
    split = {}
    for part, idx in split_indices(y).items():
        split[f"X_{part}"] = X[idx]
        split[f"y_{part}"] = y[idx]
        split[f"idx_{part}"] = idx
    return split


def add_physics(X):
    """Максимальное СКО компонент и остатков EMD на окне фазных токов."""
    values = np.asarray(X)
    if values.ndim != 2 or values.shape[1] != 48:
        raise ValueError("Ожидается матрица из 48 исходных признаков.")
    # Порядок блоков восстановлен из списка статистик и проверен на обучении.
    amplitude = values[:, 12:24].max(axis=1)
    return np.column_stack((values, amplitude))


def main():
    X, y = _read()
    indices = split_indices(y)
    if not np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(len(y))):
        raise ValueError("Разбиение не покрывает все строки ровно один раз.")
    exact_repeats = len(X) - len(np.unique(X, axis=0))
    if exact_repeats:
        raise ValueError("Обнаружены совпадающие векторы. Требуется групповое разбиение.")
    parts = np.empty(len(y), dtype="U5")
    for part, idx in indices.items():
        parts[idx] = part
    train = X[indices["train"]]
    pooled = add_physics(train)[:, -1]
    # Для стандартизованных центральных моментов E_excess + 2 >= skewness**2.
    pearson_margin = train[:, 36:48] + 2 - np.square(train[:, 24:36])
    # При EMD r_(k-1) = c_k + r_k, поэтому средние на общем интервале
    # подчиняются тому же тождеству, с погрешностью округления в тексте UCI.
    imf_cols = [1, 2, 4, 5]
    prev_res = [6, 7, 9, 10]
    next_res = [7, 8, 10, 11]
    rec_error = train[:, prev_res] - train[:, next_res] - train[:, imf_cols]
    block_audit = {
        "train_emd_mean_identities": int(rec_error.size),
        "train_emd_mean_residual_max_abs": float(np.max(np.abs(rec_error))),
        "train_negative_entries_per_block": [int((b < 0).sum()) for b in np.split(train, 4, axis=1)],
        "train_sd_block_min": float(train[:, 12:24].min()),
        "train_sd_block_max": float(train[:, 12:24].max()),
        "train_pearson_moment_pairs": int(pearson_margin.size),
        "train_pearson_inequality_violations": int((pearson_margin < 0).sum()),
        "train_pearson_margin_min": float(pearson_margin.min()),
    }
    data = {
        "moment_blocks": block_audit, "source_sha256": DATA_SHA256, "n_rows": len(X), "n_features": X.shape[1],
        "n_classes": len(np.unique(y)), "n_missing": int(np.isnan(X).sum()),
        "n_duplicates": exact_repeats, "constant_train_features": np.flatnonzero(np.ptp(train, axis=0) == 0).tolist(),
        "class_counts": np.bincount(y).tolist(), "pool_seed": SEED, "train_val_seed": SEED + 1,
        "parts": {part: {"n": len(idx), "class_counts": np.bincount(y[idx]).tolist()}
                  for part, idx in indices.items()},
        "physics_train_quintiles": np.quantile(pooled, [0,.2,.4,.6,.8,1]).tolist(),
        "train_feature_min": train.min(axis=0).tolist(), "train_feature_max": train.max(axis=0).tolist(),
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "data_audit.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    with (out / "data_split.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["source_row_1based", "class_1based", "split"])
        writer.writerows(zip(range(1, len(y) + 1), y + 1, parts))


if __name__ == "__main__":
    main()
