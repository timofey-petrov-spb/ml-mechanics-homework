"""Поклассовые результаты и ошибки в диапазонах амплитудного признака."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from data import add_physics, load_split


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "figures"
LABELS = np.arange(11)
NAMES = {"logistic": "Логистическая регрессия", "boosting": "Бустинг", "mlp": "MLP"}


def load_predictions(y):
    arrays = {}
    with np.load(OUT / "bench_predictions.npz") as baselines, np.load(OUT / "net_probs.npz") as net:
        for obj in (baselines, net):
            if not np.array_equal(obj["y_test"], y):
                raise ValueError("Порядок тестовых меток различается.")
        for key in ("logistic", "boosting"):
            arrays[key] = baselines[key]
        arrays["mlp"] = net["proba"]
    for key, p in arrays.items():
        if p.shape != (len(y), len(LABELS)) or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError(f"Некорректная матрица вероятностей: {key}")
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5, rtol=0)
    return arrays


def class_results(y, prob):
    per_class, overall = [], {}
    for key, p in prob.items():
        yhat = p.argmax(axis=1)
        precision, recall, f1, support = precision_recall_fscore_support(y, yhat, labels=LABELS)
        # Отдельные бинарные вызовы допускают float32 у выходов PyTorch.
        auc = [roc_auc_score(y == j, p[:, j]) for j in LABELS]
        for j in LABELS:
            per_class.append(dict(model=key, state=int(j+1), n=int(support[j]), precision=precision[j],
                                  recall=recall[j], f1=f1[j], auc_ovr=auc[j]))
        overall[key] = dict(ba=float(balanced_accuracy_score(y,yhat)),
                            f1=float(f1_score(y,yhat,average="macro")),
                            auc=float(np.mean(auc)), errors=int((y!=yhat).sum()))
    return pd.DataFrame(per_class), overall


def confusion_plot(y, pred):
    mat = confusion_matrix(y, pred, labels=LABELS)
    frac = mat / mat.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.55,5.25), layout="constrained")
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, interpolation="none")
    for (i,j), count in np.ndenumerate(mat):
        ax.text(j, i, str(count), ha="center", va="center", fontsize=7.5,
                color="white" if frac[i,j]>.57 else "#222222")
    ax.set(xticks=LABELS, xticklabels=LABELS+1, yticks=LABELS, yticklabels=LABELS+1,
           xlabel="Предсказанное состояние", ylabel="Истинное состояние")
    fig.colorbar(im,ax=ax,shrink=.83,label="Доля в строке")
    fig.savefig(FIG / "diagnosis_matrix.png",dpi=235,bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(mat,index=LABELS+1,columns=LABELS+1).to_csv(OUT/"diagnosis_matrix.csv",index_label="state")
    wrong = mat.copy()
    np.fill_diagonal(wrong, 0)
    i,j = np.unravel_index(wrong.argmax(),wrong.shape)
    return dict(state=int(i+1),assigned=int(j+1),cases=int(wrong[i,j]),
                reverse=int(wrong[j,i]),n=int(mat[i].sum()))


def amplitude_results(data, y, prob):
    amp_train = add_physics(data["X_train"])[:,48]
    amp = add_physics(data["X_test"])[:,48]
    edges = np.unique(np.quantile(amp_train,[.2,.4,.6,.8]))
    bins = np.digitize(amp,edges)
    rows = []
    for group in range(len(edges)+1):
        keep = bins == group
        for key,p in prob.items():
            error = np.mean(p[keep].argmax(axis=1) != y[keep])
            rows.append(dict(group=group+1,median=float(np.median(amp[keep])),n=int(keep.sum()),
                             model=key,error=float(error)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"diagnosis_amplitude.csv",index=False)
    fig,ax=plt.subplots(figsize=(6.35,2.7),layout="constrained")
    for (key,g),marker in zip(table.groupby("model",sort=False),["o","s","^"]):
        ax.plot(g["median"],100*g["error"],marker=marker,lw=1.5,label=NAMES[key])
    ax.set(xlabel="Максимальное СКО компоненты, ед. исходной шкалы тока",
           ylabel="Ошибки классификации, %")
    ax.set_ylim(bottom=0); ax.grid(alpha=.22); ax.legend(fontsize=8)
    fig.savefig(FIG/"diagnosis_amplitude.png",dpi=235,bbox_inches="tight")
    plt.close(fig)
    return edges.tolist(),table[table.model=="mlp"].to_dict(orient="records")


def main():
    data = load_split()
    y = data["y_test"]
    prob = load_predictions(y)
    table, summary = class_results(y,prob)
    table.to_csv(OUT/"diagnosis_classes.csv",index=False)
    wide = table.pivot(index="state",columns="model",values="f1")
    diff = wide.mlp-wide.logistic
    lead = diff.idxmax()
    with plt.rc_context({"font.family":"DejaVu Serif","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False}):
        wrong = confusion_plot(y,prob["mlp"].argmax(axis=1))
        edges, strata = amplitude_results(data,y,prob)
    report = dict(overall=summary,confusion=wrong,edges=edges,amplitude=strata,
                  gain_state=int(lead),gain=float(diff.loc[lead]),
                  state_worst=int(wide.mlp.idxmin()),state_best=int(wide.mlp.idxmax()))
    (OUT/"diagnosis.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
