"""Извлечение опубликованных пятиминутных средних SUMR-D/CART2 из базы WDH."""

import argparse
import csv
import hashlib
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://wdh.energy.gov/api/datasets/sumr-d/turbine.z01.b0/"
    "files/sumr-d-5-min-database.mat"
)
SOURCE_SHA256 = "04bef1a5dd1d609f1f098e55e69eb340079a95cfb8687786835fced275ba41b6"
BEGIN = datetime(2019, 10, 5, tzinfo=timezone.utc)
END = datetime(2020, 3, 12, tzinfo=timezone.utc)
COLUMNS = {
    "wind_ms": "Met_wind_speed_36p6m",
    "power_kw": "PE_Line_power",
    "rotor_rpm": "LSS_RPM",
    "air_density": "Air_Density",
    "shaft_power_kw": "HSS_Power",
}
FLAGS = {
    "is_operate": "isOperate",
    "is_startup": "isStartup",
    "is_shutdown": "isShutdown",
    "is_parked": "isParked",
    "is_idle": "isIdle",
}


def convert(blob, output):
    if hashlib.sha256(blob).hexdigest() != SOURCE_SHA256:
        raise ValueError("Контрольная сумма исходного MAT не совпадает с опубликованной в проекте.")
    db = loadmat(io.BytesIO(blob), simplify_cells=True)["sumr_d_5_MinData"]
    values = {name: db[channel]["mean"] for name, channel in COLUMNS.items()}
    values["pitch_deg"] = (db["Blade_1_pitch_angle"]["mean"] + db["Blade_2_pitch_angle"]["mean"]) / 2
    fields = [
        "time", "run", "wind_ms", "power_kw", "rotor_rpm", "pitch_deg",
        "air_density", *FLAGS, "shaft_power_kw", "filename",
    ]
    rows = []
    for i in np.argsort(db["timestamp"]):
        # MATLAB datenum для 1970-01-01 равен 719529; исходные метки имеют точность 1 с.
        seconds = round((float(db["timestamp"][i]) - 719529) * 86400)
        stamp = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seconds)
        if not BEGIN <= stamp < END:
            continue
        row = {
            "time": stamp.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "run": stamp.date().isoformat(),
            "filename": str(db["filename"][i]),
        }
        for key, array in values.items():
            value = float(array[i])
            if not np.isfinite(value):
                raise ValueError(f"{stamp}: пропуск в поле {key}")
            row[key] = value
        for key, channel in FLAGS.items():
            row[key] = int(db[channel][i])
        rows.append(row)
    if len({r["time"] for r in rows}) != len(rows):
        raise ValueError("В выбранном интервале обнаружены повторяющиеся метки времени.")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat", type=Path, help="использовать ранее скачанный MAT")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "observations.csv")
    args = parser.parse_args()
    if args.mat:
        blob = args.mat.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            blob = response.read()
    count = convert(blob, args.output)
    print(f"{count} observations, SHA256 {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
