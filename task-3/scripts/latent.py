"""Спектр, восстановление и факторные модели параметров POP."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dataset import FEATURES, SEED, TEST_STUDY, load_data


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
P = len(FEATURES)
N_PERMUTATIONS = 499
SCALES = {"centered": "Центрирование", "standardized": "Стандартизация"}
COLORS = {"centered": "#aa462c", "standardized": "#205989"}


def save(fig, filename):
    fig.savefig(FIGURES / filename, dpi=250, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def reference_spectra(z, studies):
    """Независимые перестановки исходных маргиналей внутри каждой серии."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(studies == study) for study in np.unique(studies)]
    spectra = np.empty((N_PERMUTATIONS, P))
    shuffled = np.empty_like(z)
    for b in range(N_PERMUTATIONS):
        for idx in groups:
            for j in range(P):
                shuffled[idx, j] = rng.permutation(z[idx, j])
        spectra[b] = np.linalg.eigvalsh(np.cov(shuffled, rowvar=False))[::-1]
    return spectra


def pca_analysis(data, train):
    x = data[FEATURES].to_numpy(dtype=float)
    summary, eigen_rows, errors = {}, [], []
    for mode in SCALES:
        scaler = StandardScaler(with_std=mode == "standardized").fit(x[train])
        z = scaler.transform(x)
        pca = PCA(svd_solver="full").fit(z[train])
        scores = pca.transform(z)
        ratio = pca.explained_variance_ratio_
        cumulative = np.cumsum(ratio)
        for j in range(P):
            eigen_rows.append(dict(scale=mode, component=j+1, eigenvalue=pca.explained_variance_[j],
                                   share=ratio[j], cumulative_share=cumulative[j]))
        for q in range(P + 1):
            truncated = scores.copy()
            truncated[:, q:] = 0.0
            x_hat = scaler.inverse_transform(pca.inverse_transform(truncated))
            mse = np.mean((x - x_hat)**2, axis=1)
            errors.append(dict(scale=mode, q=q, rmse_train=np.sqrt(mse[train].mean()),
                               rmse_test=np.sqrt(mse[~train].mean())))
            if mode == "standardized" and q == 2:
                coordinates = data[["Study", "Run"]].reset_index(drop=True).copy()
                for j in range(P):
                    coordinates[f"pc{j+1}"] = scores[:, j]
                coordinates["recon_q2"] = mse
                coordinates.to_csv(RESULTS / "pca_scores.csv", index=False)
        summary[mode] = dict(k80=int(np.searchsorted(cumulative, .8)+1),
                             k95=int(np.searchsorted(cumulative, .95)+1), first=ratio[0],
                             first_two=cumulative[1], lambda_max=pca.explained_variance_[0],
                             lambda_min=pca.explained_variance_[-1])

    # Здесь z и pca относятся к стандартизованным входам.
    basis = pca.components_.T
    loadings = basis * np.sqrt(pca.explained_variance_) / z[train].std(axis=0, ddof=1)[:, None]
    columns = [f"pc{j+1}" for j in range(P)]
    pd.DataFrame(basis, index=FEATURES, columns=columns).to_csv(RESULTS / "pca_weights.csv", index_label="feature")
    pd.DataFrame(loadings, index=FEATURES, columns=columns).to_csv(RESULTS / "pca_loadings.csv", index_label="feature")
    study = data.Study.to_numpy()
    series = np.unique(study[train])
    two_planes = [PCA(n_components=2, svd_solver="full").fit(z[study == s]).components_ for s in series]
    cosines = np.linalg.svd(two_planes[0] @ two_planes[1].T, compute_uv=False)
    angles = np.rad2deg(np.arccos(np.clip(cosines, 0, 1)))
    simulated = reference_spectra(z[train], study[train])
    bands = np.quantile(simulated, [.025, .5, .975], axis=0)
    null_rows = pd.DataFrame(dict(component=np.arange(1,P+1), q025=bands[0], median=bands[1], q975=bands[2]))
    null_rows.to_csv(RESULTS / "pca_reference.csv", index=False)
    reference = dict(repeats=N_PERMUTATIONS, first_low=bands[0,0], first_high=bands[2,0],
                     inside=int(np.sum((pca.explained_variance_ >= bands[0]) & (pca.explained_variance_ <= bands[2]))),
                     angles=angles.tolist(), plane_overlap=np.mean(cosines**2))
    component_maxima = []
    for j in range(2):
        col = int(np.argmax(np.abs(loadings[:,j])))
        component_maxima.append(dict(component=j+1, feature=FEATURES[col], correlation=loadings[col,j]))
    spectrum, reconstruction = pd.DataFrame(eigen_rows), pd.DataFrame(errors)
    spectrum.to_csv(RESULTS / "pca_spectrum.csv", index=False)
    reconstruction.to_csv(RESULTS / "pca_reconstruction.csv", index=False)
    plot_spectrum(spectrum, bands, summary["standardized"])
    plot_reconstruction(reconstruction)
    return z, loadings, dict(pca=summary, reference=reference, leading_loadings=component_maxima)


def factor_analysis(z, train):
    unique_noise, fa_loadings, diagnostics = [], [], []
    # Лог-плотность независимой диагональной гауссовской модели (оценки ML).
    mean = z[train].mean(axis=0)
    var = z[train].var(axis=0)
    diagonal = -0.5 * (np.log(2*np.pi*var) + (z-mean)**2 / var).sum(axis=1)
    diagnostics.append(dict(q=0, train_ll=diagonal[train].mean(), test_ll=diagonal[~train].mean(),
                            iterations=0, min_noise=var.min(), max_noise=var.max()))
    for q in [2,3,5]:
        fa = FactorAnalysis(n_components=q, svd_method="lapack", random_state=SEED,
                            tol=1e-3, max_iter=5000).fit(z[train])
        noise = fa.noise_variance_
        diagnostics.append(dict(q=q, train_ll=fa.score(z[train]), test_ll=fa.score(z[~train]),
                                iterations=int(fa.n_iter_), min_noise=noise.min(), max_noise=noise.max()))
        for j, feature in enumerate(FEATURES):
            unique_noise.append(dict(q=q, feature=feature, noise_variance=noise[j]))
            for k in range(q):
                fa_loadings.append(dict(q=q, factor=k+1, feature=feature, loading=fa.components_[k,j]))
    noises = pd.DataFrame(unique_noise)
    loadings = pd.DataFrame(fa_loadings)
    pd.DataFrame(diagnostics).to_csv(RESULTS / "fa_scores.csv", index=False)
    noises.to_csv(RESULTS / "fa_noise.csv", index=False)
    loadings.to_csv(RESULTS / "fa_loadings.csv", index=False)
    return loadings, noises, diagnostics


def plot_spectrum(spectrum, bands, summary):
    fig, axes = plt.subplots(1, 3, figsize=(7.1,2.65), layout="constrained")
    ranks = np.arange(1, P+1)
    a,b,c = axes
    standardized = spectrum[spectrum.scale == "standardized"]
    a.fill_between(ranks, bands[0], bands[2], facecolor="#d8e6ee", label="Перестановки, 95 %")
    a.plot(ranks, bands[1], "--", color="#6b8494", lw=1.1)
    a.plot(ranks, standardized.eigenvalue, "o-", color=COLORS["standardized"], ms=2.7, lw=1.1,
           label="Обучающие серии")
    a.set_ylabel("Собственное значение")
    a.legend(fontsize=6.9, loc="best")
    for mode, name in SCALES.items():
        sub = spectrum[spectrum.scale == mode]
        style = "--" if mode == "centered" else "-"
        for ax, y in [(b,sub.share),(c,sub.cumulative_share)]:
            ax.plot(ranks,100*y,style,marker="o" if mode=="standardized" else None,
                    markersize=2, lw=1.4, color=COLORS[mode], label=name)
    b.set_ylabel("Доля дисперсии, %")
    b.legend(fontsize=6.6, loc="best")
    c.set_ylabel("Накопленная доля, %")
    for q, threshold in [(summary["k80"],80),(summary["k95"],95)]:
        c.axhline(threshold, lw=.7, ls=":", color="#444444")
        c.plot(q, standardized.cumulative_share.iloc[q-1]*100, "s", color="#ac4a20", ms=3.5)
        c.annotate(f"{q}", (q,threshold), xytext=(-9,-11), textcoords="offset points")
    for ax in axes:
        ax.set(xlabel="Номер компоненты", xticks=[1,5,9,13,18], xlim=(.5,18.5))
        ax.grid(alpha=.18)
    save(fig,"latent_spectrum.png")


def plot_reconstruction(errors):
    fig, (a,b) = plt.subplots(1,2,figsize=(6.3,2.65), layout="constrained", sharey=True)
    for (mode, label), ax in zip(SCALES.items(), (a,b)):
        e = errors[errors.scale == mode]
        ax.plot(e.q,e.rmse_train,"o-",ms=2.5,lw=1.25,color="#205989",label="Обучение")
        ax.plot(e.q,e.rmse_test,"s--",ms=2.4,lw=1.2,color="#aa462c",label="Проверка")
        ax.set(title=label, xlabel="Число компонент",xticks=[0,3,6,9,12,15,18])
        ax.grid(alpha=.18)
    a.set_ylabel("RMSE, норм. ед.")
    b.legend(fontsize=8, loc="lower left")
    save(fig,"latent_reconstruction.png")


def plot_loadings(pca_load, fa_load, noises):
    factor = fa_load[fa_load.q == 3].pivot(index="feature",columns="factor",values="loading").loc[FEATURES]
    fig, axes = plt.subplots(1,2,figsize=(6.05,3.8),layout="constrained",sharey=True)
    limit = max(np.abs(pca_load[:,:3]).max(), np.abs(factor.to_numpy()).max())
    for ax, matrix, ticks, title in zip(axes, (pca_load[:,:3],factor.to_numpy()),
                                         (["PC1","PC2","PC3"],["F1","F2","F3"]),
                                         ("PCA: корреляции","FA: нагрузки")):
        im = ax.imshow(matrix,cmap="RdBu_r",aspect="auto",vmin=-limit,vmax=limit)
        ax.set_xticks(np.arange(3), ticks)
        ax.set_yticks(np.arange(P), FEATURES, fontsize=7.6)
        ax.set_title(title, fontsize=10)
        ax.tick_params(length=0)
    fig.colorbar(im,ax=axes, fraction=.035,pad=.03,label="Безразмерная величина")
    save(fig,"latent_loadings.png")
    fig, ax = plt.subplots(figsize=(6.55,3.5),layout="constrained")
    for q,marker,col in [(2,"o","#205989"),(3,"s","#aa462c"),(5,"^","#438853")]:
        vals = noises[noises.q==q].set_index("feature").loc[FEATURES,"noise_variance"]
        ax.plot(np.arange(P), vals, marker=marker,ms=4,color=col,label=f"q = {q}",lw=.95)
    ax.set_xticks(np.arange(P),FEATURES,rotation=47,ha="right",fontsize=7.5)
    ax.set(ylabel="Дисперсия индивидуального шума",ylim=(0,1.08))
    ax.legend(ncols=3,fontsize=8)
    ax.grid(axis="y",alpha=.22)
    save(fig,"latent_noise.png")


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    data = load_data()
    train = data.Study.to_numpy() != TEST_STUDY
    with threadpool_limits(limits=1), plt.rc_context({"font.family":"DejaVu Serif","font.size":8.8,
                              "axes.spines.right":False,"axes.spines.top":False}):
        z, pca_load, summary = pca_analysis(data,train)
        fa_load, noises, diagnostics = factor_analysis(z,train)
        plot_loadings(pca_load,fa_load,noises)
    summary.update(fa=diagnostics, n_train=int(train.sum()), n_test=int((~train).sum()))
    (RESULTS / "latent.json").write_text(json.dumps(summary, indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()
