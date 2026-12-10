"""Полный расчёт задачи 2 и сборка отчёта LaTeX."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW_SHA256 = "46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd"


def main():
    tex = shutil.which("tectonic")
    if tex is None:
        raise SystemExit("Для сборки report.pdf требуется tectonic в PATH.")
    if hashlib.sha256((ROOT / "data/ionosphere.data").read_bytes()).hexdigest() != RAW_SHA256:
        raise SystemExit("Контрольная сумма data/ionosphere.data отличается от оригинала UCI.")
    for folder in ("figures", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", SOURCE_DATE_EPOCH="1796947200")
    for args in (
        ["figures.py", "--data-only"],
        ["models.py"],
        ["tree_experiments.py"],
        ["figures.py", "--results-only"],
        ["render_report.py"],
    ):
        print(" ".join(args), flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / args[0]), *args[1:]],
                       cwd=ROOT, env=env, check=True)
    subprocess.run([tex, "report.tex"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
