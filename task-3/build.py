"""Воспроизвести расчёты и собрать PDF-отчёт задачи 3."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    tex = shutil.which("tectonic")
    if tex is None:
        raise SystemExit("Для сборки report.pdf требуется tectonic в PATH.")
    for name in ("figures", "results"):
        (ROOT / name).mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", SOURCE_DATE_EPOCH="1796947200")
    for step in ("dataset", "latent", "clusters", "anomalies", "render_report"):
        print(f"scripts/{step}.py", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / f"{step}.py")],
                       cwd=ROOT, env=env, check=True)
    subprocess.run([tex, "report.tex"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
