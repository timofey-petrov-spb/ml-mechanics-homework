"""Построение таблиц и текста LaTeX по результатам эксперимента."""

import json
from pathlib import Path

from jinja2 import Environment, StrictUndefined
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def read(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def num(x, digits=3):
    return format(x, f".{digits}f").replace(".", "{,}")


def mean_std(rows, part):
    v = [r[part]["f1"] for r in rows]
    return (np.mean(v),np.std(v,ddof=1))


def main():
    a,net,base,control,diag,rt = [read(k) for k in ("data_audit","net_summary","bench_models",
                                                      "bench_controls","diagnosis","runtime")]
    runs = {r["id"]:r for r in net["runs"]}
    screening = [runs[i] for i in net["screen_ids"]]
    groups = []
    for cid in net["finalist_configs"]:
        members = [r for r in runs.values() if r["id"] in net["finalist_ids"] and r["config_id"]==cid]
        groups.append(members)
    rep = runs[net["representative_id"]]
    paired = [{r["seed"]:r["test"]["f1"] for r in group} for group in groups]
    depth = np.array([paired[1][s]-paired[0][s] for s in net["seed_list"]])
    check = net["activation_check"]
    controls = [[r for r in check["rows"] if r["activation"]==act] for act in ("relu","tanh")]
    primary = next(g for g in groups if g[0]["config_id"]==net["primary_config"])
    physics = [runs[i] for i in net["physics_ids"]]
    diffs = np.array([ph["test"]["f1"]-next(r["test"]["f1"] for r in primary if r["seed"]==ph["seed"])
                      for ph in physics])
    size = {n: [runs[i] for i in net["size_ids"] if runs[i]["n"]==n] for n in net["sizes"]}
    cols = pd.read_csv(OUT/"diagnosis_classes.csv")
    f1 = cols.pivot(index="state",columns="model",values="f1").to_dict(orient="index")
    states = cols[cols.model=="mlp"].set_index("state").to_dict(orient="index")
    h = pd.read_csv(OUT/"net_history.csv")
    epoch = h.set_index(["id","epoch"]).to_dict(orient="index")
    def record(w,d,act):
        return next(r for r in screening if r["cfg"]["width"]==w and r["cfg"]["depth"]==d
                    and r["cfg"]["activation"]==act and r["cfg"]["lr"]==10**-2.5
                    and r["cfg"]["batch"]==256 and r["cfg"]["decay"]==0 and r["cfg"]["optim"]=="adamw")
    arch = [(w,d,record(w,d,"relu"),record(w,d,"tanh")) for w in (8,32,96) for d in (1,2)]
    base_cfg=record(32,2,"relu")["cfg"]
    ofat={key:sorted([r for r in screening if all(r["cfg"][k]==v for k,v in base_cfg.items() if k!=key)],
                     key=lambda r:r["cfg"][key]) for key in ("lr","batch","decay","optim")}
    env = Environment(block_start_string="<%",block_end_string="%>",variable_start_string="<<",
                      variable_end_string=">>",comment_start_string="<#",comment_end_string="#>",
                      undefined=StrictUndefined,keep_trailing_newline=True)
    template = env.from_string((ROOT/"report_template.tex.j2").read_text(encoding="utf-8"))
    tex = template.render(a=a,net=net,base=base,ct=control,di=diag,rt=rt,r=rep,groups=groups,
                          primary=primary,phys=physics,df=diffs,ms=mean_std,size=size,f1=f1,st=states,
                          hist=epoch,arch=arch,ofat=ofat,n=num,mean=np.mean,depth=depth,
                          check=check,controls=controls,
                          relu=record(96,2,"relu"),tanh=record(96,2,"tanh"))
    (ROOT/"report.tex").write_text(tex,encoding="utf-8")


if __name__=="__main__":
    main()
