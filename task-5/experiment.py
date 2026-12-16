"""Точные решения, фиксированное разбиение и запуск независимых процессов обучения."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
N, T, SEED = 128, 0.25, 123067
KEYS = ["fno8", "fno4", "noc", "cnn"]
SPEEDS = [0.1, 0.18, 0.3, 0.38, 0.5, 0.58, 0.6, 0.8, 1.0, 1.2]
GROUPS = ["seen", "interpolation", "extrapolation"]


def generate():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    x = np.arange(N)/N
    profile = np.concatenate([np.arange(340),np.repeat(np.arange(340,356),10)])
    c = np.r_[np.repeat([.1,.2,.3,.4,.5,.6],50),
              np.repeat([.15,.25,.35,.45,.55],8), np.tile(SPEEDS,16)]
    k = np.arange(1,8)
    coeff = rng.standard_normal((356,2,7)) / np.sqrt(k)
    coeff /= np.sqrt((coeff**2).sum(axis=(1,2),keepdims=True)/2)
    a, b = coeff[profile,0,None,:], coeff[profile,1,None,:]

    def solution(t):
        theta = 2*np.pi*(x[None,:,None]-c[:,None,None]*t)*k
        return (a*np.cos(theta)+b*np.sin(theta)).sum(axis=-1)

    train, val, test = np.arange(300), np.arange(300,340), np.arange(340,500)
    pilot_train = np.concatenate([rng.choice(i,5,replace=False) for i in train.reshape(6,50)])
    pilot_val = rng.choice(val,4,replace=False)
    assert len(c)==500 and all(not set(profile[i]).intersection(profile[j])
                               for i,j in [(train,val),(train,test),(val,test)])
    assert np.unique(np.column_stack((profile,c)),axis=0).shape[0]==500
    u0, target = solution(0), solution(T)
    assert np.max(np.abs((target**2).mean(axis=1)-1)) < 1e-12
    assert np.max(np.abs(target.mean(axis=1))) < 1e-12
    np.savez_compressed(OUT / "data.npz", x=x, T=T, coeff=coeff, c=c,
                        profile=profile, u0=u0, target=target, train=train, val=val,
                        test=test, pilot_train=pilot_train, pilot_val=pilot_val)


def calculate():
    generate()
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    training = {}
    for key in ["pilot"]+KEYS:
        # Пять запусков по 600 с оставляют резерв для остальных этапов.
        subprocess.run([sys.executable, "-B", str(ROOT/"models.py"), key, "600"],
                       check=True, cwd=ROOT, env=env)
        training[key] = json.loads((OUT / f"{key}.json").read_text(encoding="utf-8"))
    return training


if __name__=="__main__":
    calculate()
