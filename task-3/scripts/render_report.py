"""Подстановка результатов расчётов в исходный текст отчёта LaTeX."""

import json
from pathlib import Path

from jinja2 import Environment, StrictUndefined
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def number(value, digits=3):
    return format(value, f".{digits}f").replace(".", "{,}")


def channel(value):
    return value.replace("_", r"\_\allowbreak{}")


def main():
    env = Environment(block_start_string="<%", block_end_string="%>",
                      variable_start_string="<<", variable_end_string=">>",
                      comment_start_string="<#", comment_end_string="#>",
                      undefined=StrictUndefined, keep_trailing_newline=True)
    template = env.from_string((ROOT / "report_template.tex.j2").read_text(encoding="utf-8"))
    rec = pd.read_csv(RESULTS / "pca_reconstruction.csv").query("scale == 'standardized'")
    rec = rec.set_index("q").to_dict(orient="index")
    factor_loadings = pd.read_csv(RESULTS / "fa_loadings.csv").query("q == 3")
    lead = factor_loadings.loc[factor_loadings.loading.abs().groupby(factor_loadings.factor).idxmax()]
    clusters = read("clusters")
    comp = {name: [r for r in clusters["composition"] if r["method"] == name]
            for name in clusters["chosen"]}
    spec = pd.read_csv(RESULTS / "pca_spectrum.csv").query("scale == 'standardized'")
    text = template.render(a=read("audit"), l=read("latent"), c=clusters, b=read("anomalies"),
                           rec=rec, spec=spec.set_index("component").to_dict(orient="index"),
                           factor=lead.to_dict(orient="records"), comp=comp,
                           n=number, channel=channel)
    (ROOT / "report.tex").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
