"""Независимая оценка на целых функциях. Оценка сдвига не получает скорость."""
import csv
import json
import os
import platform
import time
from importlib.metadata import version

import numpy as np

from experiment import OUT, N, T, SEED, SPEEDS, GROUPS, KEYS


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def transport(field, distance):
    k = np.arange(N//2+1)
    return np.fft.irfft(np.fft.rfft(field)*np.exp(-2j*np.pi*distance[:,None]*k), n=N)


def displacement(initial, prediction):
    corr = np.fft.irfft(np.conj(np.fft.rfft(initial))*np.fft.rfft(prediction), n=N)
    mid = corr.argmax(axis=1)
    i = np.arange(len(mid))
    left, top, right = corr[i,(mid-1)%N],corr[i,mid],corr[i,(mid+1)%N]
    den = left-2*top+right
    sub = np.divide(0.5*(left-right), den, out=np.zeros_like(top), where=den!=0)
    return ((mid + sub)/N + 0.5)%1 - 0.5


def evaluate(u0, y, pred, c):
    est = displacement(u0,pred)
    bias = (est - c*T+0.5)%1-0.5
    norm = lambda a: np.linalg.norm(a,axis=1)
    return dict(rel_l2=norm(pred-y)/norm(y), phase_mae=np.abs(bias), phase_bias=bias,
                mass_mae=np.abs(pred.mean(axis=1)-u0.mean(axis=1)),
                rms_ratio=norm(pred)/norm(y), estimate=est,
                aligned_l2=norm(transport(pred,-bias)-y)/norm(y))


def average(values, idx):
    return {k:float(v[idx].mean()) for k,v in values.items()}


def report(training, start, cpu_start):
    with np.load(OUT / "data.npz") as data:
        test = data["test"]
        u0, y, c = [data[k][test] for k in ("u0","target","c")]
        profile = data["profile"][test]-339
        known = data["c"][data["train"]]
    groups = np.where(np.isin(c,known), "seen", np.where(c>known.max(),
                                                        "extrapolation", "interpolation"))
    assert [int((groups==g).sum()) for g in GROUPS] == [64,48,48]
    predicted = {key:np.load(OUT/f"{key}.npy").astype(np.float64) for key in KEYS}
    # Повторный запуск одной и той же операции компенсирует шаг системного счётчика CPU.
    repeats = 500
    t0, c0 = time.perf_counter(), time.process_time()
    for _ in range(repeats):
        exact = transport(u0,c*T)
    fft_cpu, fft_wall = (time.process_time()-c0)/repeats,(time.perf_counter()-t0)/repeats
    assert np.abs(exact-y).max()<1e-12
    predicted["fft"]=exact
    stats = {k:evaluate(u0,y,p,c) for k,p in predicted.items()}
    assert stats["fft"]["phase_mae"].max()<1e-4
    assert np.allclose(predicted["noc"].reshape(16,10,N),
                       predicted["noc"].reshape(16,10,N)[:, :1],atol=1e-6)
    result = dict(pilot=training["pilot"], models={}, speed=[], failures=[],
                  fft_max_abs=float(np.abs(exact-y).max()),
                  fft_phase_max=float(stats["fft"]["phase_mae"].max()),
                  n_test={g:int((groups==g).sum()) for g in GROUPS})
    for key, values in stats.items():
        record = dict(training[key]) if key!="fft" else dict(params=0,epochs=0,best_epoch=0,
                      steps=0,cpu_s=fft_cpu,wall_s=fft_wall,memory_mib=None,repeats=repeats)
        record["metrics"] = {g:average(values,groups==g) for g in GROUPS}
        record["metrics"]["all"] = average(values,slice(None))
        result["models"][key]=record
    for v in SPEEDS:
        idx = c==v
        # Средний сдвиг показываем на ветви, ближайшей к точному сдвигу.
        item = dict(c=v,shift=v*T,group=str(groups[idx][0]),
                    models={k:average(values,idx) for k,values in stats.items()})
        for row in item["models"].values():
            row["estimate"] = v*T + row["phase_bias"]
        result["speed"].append(item)
    primary = stats["fno8"]
    for valid in (c<=known.max(),c>known.max()):
        if result["failures"]:
            valid &= profile!=result["failures"][0]["profile"]
        i = np.where(valid,primary["rel_l2"],-np.inf).argmax()
        result["failures"].append(dict(index=int(i),profile=int(profile[i]),c=float(c[i]),
           shift=float(c[i]*T),group=str(groups[i]),**{k:float(v[i]) for k,v in primary.items()}))
    with (OUT/"test.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(["index","profile","c","group","shift","model",*primary.keys()])
        for i in range(len(test)):
            for key,values in stats.items():
                writer.writerow([i,profile[i],c[i],groups[i],c[i]*T,key,
                                 *(v[i] for v in values.values())])
    result["runtime"] = dict(cpu=cpu_name(),cpu_s=sum(r["process_cpu_s"] for r in training.values())
                           +time.process_time()-cpu_start,wall_s=time.perf_counter()-start,
                           threads=1,seed=SEED,torch=version("torch"),numpy=np.__version__,
                           python=platform.python_version(),matplotlib=version("matplotlib"))
    return result


def save(result):
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,
                                               allow_nan=False),encoding="utf-8")
