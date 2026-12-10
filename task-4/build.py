"""Полный расчёт задачи 4 и сборка отчёта LaTeX."""

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def cpu_name():
    if sys.platform == "win32":
        import winreg
        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def main():
    tex = shutil.which("tectonic")
    if tex is None:
        raise SystemExit("Для сборки отчёта требуется Tectonic в PATH.")
    for name in ("figures","results"):
        (ROOT / name).mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", SOURCE_DATE_EPOCH="1796947200")
    start = time.perf_counter()
    for name in ("data","networks","benchmarks","diagnosis"):
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts"/f"{name}.py")],
                       check=True,cwd=ROOT,env=env)
    runtime = dict(elapsed_seconds=time.perf_counter()-start,cpu=cpu_name(),python=platform.python_version())
    (ROOT/"results/runtime.json").write_text(json.dumps(runtime,indent=2),encoding="utf-8")
    subprocess.run([sys.executable,"-B",str(ROOT/"scripts/render_report.py")],check=True,cwd=ROOT,env=env)
    subprocess.run([tex,"report.tex"],check=True,cwd=ROOT,env=env)


if __name__=="__main__":
    main()
