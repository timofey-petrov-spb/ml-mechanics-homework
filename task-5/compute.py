"""Полный цикл расчёта без компиляции LaTeX. Для отчёта запустите run.py."""
import os
import sys
import time

sys.dont_write_bytecode=True
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[variable]="1"


def main():
    start,cpu_start=time.perf_counter(),time.process_time()
    from experiment import calculate
    from metrics import report,save
    from plots import draw
    training=calculate()
    s=report(training,start,cpu_start)
    draw(s)
    s["runtime"]["cpu_s"] = sum(r["process_cpu_s"] for r in training.values())+time.process_time()-cpu_start
    s["runtime"]["wall_s"] = time.perf_counter()-start
    save(s)
    print("Расчёт завершён.",s["runtime"])


if __name__=="__main__":
    main()
