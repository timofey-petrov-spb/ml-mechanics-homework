"""Полный цикл расчёта и автоматической сборки отчёта задачи 5."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parent


def num(value, decimals=4):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Недопустимый результат: {x}")
    if x == 0:
        return "0"
    if abs(x) < 10 ** -decimals:
        mantissa, power = f"{x:.2e}".split("e")
        return mantissa.replace(".", "{,}") + r"\cdot 10^{" + str(int(power)) + "}"
    return f"{x:.{decimals}f}".replace(".", "{,}")


def escape(s):
    chars = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$"}
    return "".join(chars.get(c, c) for c in str(s))


def render():
    obj = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8-sig"))
    nets = ["fno4", "fno8", "noc", "cnn"]
    names = {"fno4": "FNO-4", "fno8": "FNO-8", "noc": "FNO-8 без $c$",
             "cnn": "CNN", "fft": "БПФ"}
    groups = ["seen", "interpolation", "extrapolation"]
    titles = {"seen": "Известные", "interpolation": "Промежуточные",
              "extrapolation": "Вне диапазона", "all": "Все"}
    models = obj["models"]
    metrics = {k: v["metrics"] for k, v in models.items()}
    at = {round(float(v["c"]), 6): v for v in obj["speed"]}
    env = Environment(undefined=StrictUndefined, autoescape=False,
                      comment_start_string="<#", comment_end_string="#>",
                      variable_start_string="<<", variable_end_string=">>",
                      block_start_string="<%", block_end_string="%>",
                      trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    env.filters.update(n=num, esc=escape)
    text = env.from_string((ROOT / "report_template.tex").read_text(encoding="utf-8"))
    report = text.render(**obj, nets=nets, names=names, titles=titles, groups=groups,
                         at=at, metric=metrics, main=metrics["fno8"], abs=abs,
                         total_steps=sum(models[k]["steps"] for k in nets))
    (ROOT / "report.tex").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true",
                        help="Собрать отчёт по готовым таблицам и рисункам")
    args = parser.parse_args()
    tex = shutil.which("tectonic")
    if tex is None:
        raise SystemExit("Требуется Tectonic в PATH.")
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    if not args.report_only:
        subprocess.run([sys.executable, "-B", "compute.py"], check=True, cwd=ROOT, env=env)
    render()
    subprocess.run([tex, "report.tex"], check=True, cwd=ROOT, env=env)


if __name__ == "__main__":
    main()
