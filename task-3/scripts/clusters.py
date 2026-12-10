"""Кластеризация запусков океанической модели в пяти координатах PCA."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from dataset import SEED, TEST_STUDY, load_data


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
METHODS = ("KMeans", "Ward", "DBSCAN")
N_PCS = 5
MIN_SAMPLES = 2 * N_PCS
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def estimator(method, value):
    if method == "KMeans":
        return KMeans(n_clusters=int(value), n_init=20, random_state=SEED)
    if method == "Ward":
        return AgglomerativeClustering(n_clusters=int(value), linkage="ward")
    return DBSCAN(eps=float(value), min_samples=MIN_SAMPLES)


def partition_metrics(points, labels):
    keep = labels != -1
    _, counts = np.unique(labels[keep], return_counts=True)
    valid = len(counts) >= 2 and keep.sum() > len(counts) and keep.mean() >= .10
    return dict(n_clusters=len(counts), sizes=[int(v) for v in counts],
                noise_n=int((~keep).sum()), noise_share=float((~keep).mean()),
                silhouette=float(silhouette_score(points[keep], labels[keep])) if valid else None,
                dbi=float(davies_bouldin_score(points[keep], labels[keep])) if valid else None)


def resampling_pairs(n, repeats=25):
    rng = np.random.default_rng(SEED)
    size = int(.8*n)
    return [(np.sort(rng.choice(n, size, replace=False)),
             np.sort(rng.choice(n, size, replace=False))) for _ in range(repeats)]


def stability(points, method, value, pairs):
    scores, coverage = [], []
    for left, right in pairs:
        _, il, ir = np.intersect1d(left, right, assume_unique=True, return_indices=True)
        a = estimator(method, value).fit_predict(points[left])[il]
        b = estimator(method, value).fit_predict(points[right])[ir]
        keep = (a != -1) & (b != -1)
        coverage.append(keep.mean())
        if keep.mean() >= .10 and min(len(np.unique(a[keep])), len(np.unique(b[keep]))) >= 2:
            scores.append(adjusted_rand_score(a[keep], b[keep]))
    return dict(ari_median=float(np.median(scores)) if scores else None,
                ari_q25=float(np.quantile(scores, .25)) if scores else None,
                ari_q75=float(np.quantile(scores, .75)) if scores else None,
                valid_pairs=len(scores), common_coverage=float(np.mean(coverage)))


def kth_distances(points):
    # При явной передаче X в kneighbors список включает саму точку.
    neighbors = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(points)
    return neighbors.kneighbors(points)[0][:, -1]


def canonical_labels(points, labels):
    groups = sorted(set(labels)-{-1}, key=lambda group: points[labels == group, 0].mean())
    return np.array([groups.index(label) + 1 if label != -1 else -1 for label in labels])


def choose_k(rows):
    table = pd.DataFrame(rows)
    total_rank = (table.silhouette.rank(ascending=False, method="average")
                  + table.ari_median.rank(ascending=False, method="average"))
    return table.loc[total_rank.idxmin()].to_dict()["k"]


def study_clusters(points):
    pairs = resampling_pairs(len(points))
    labels, choices, grid = {}, {}, []
    for method in METHODS[:2]:
        candidates = []
        for k in range(2, 7):
            assigned = canonical_labels(points, estimator(method, k).fit_predict(points))
            entry = dict(method=method, k=k, **partition_metrics(points, assigned),
                         **stability(points, method, k, pairs))
            candidates.append(entry)
        chosen_k = int(choose_k(candidates))
        choices[method] = next(e for e in candidates if e["k"] == chosen_k)
        labels[method] = canonical_labels(points, estimator(method, chosen_k).fit_predict(points))
        grid.extend(candidates)

    distances = kth_distances(points)
    for quantile in QUANTILES:
        eps = float(np.quantile(distances, quantile))
        assigned = canonical_labels(points, estimator("DBSCAN", eps).fit_predict(points))
        entry = dict(method="DBSCAN", quantile=quantile, eps=eps,
                     **partition_metrics(points, assigned), **stability(points, "DBSCAN", eps, pairs))
        grid.append(entry)
        if quantile == .50:
            choices["DBSCAN"], labels["DBSCAN"] = entry, assigned
    return labels, choices, grid, distances


def scale_comparison(points, choices, labels):
    white = points / points.std(axis=0, ddof=1)
    results = []
    for method in METHODS:
        if method == "DBSCAN":
            value = float(np.quantile(kth_distances(white), .50))
        else:
            value = choices[method]["k"]
        assigned = canonical_labels(white, estimator(method, value).fit_predict(white))
        ref = labels[method]
        keep = (ref != -1) & (assigned != -1)
        valid = keep.mean() >= .10 and min(len(np.unique(ref[keep])), len(np.unique(assigned[keep]))) >= 2
        results.append(dict(method=method, value=value,
                            ari_to_raw=float(adjusted_rand_score(ref[keep], assigned[keep])) if valid else None,
                            joint_coverage=float(keep.mean()), noise_flips=int(np.sum((ref == -1) != (assigned == -1))),
                            **partition_metrics(white, assigned)))
    return results


def holdout_kmeans(train, test, chosen_k):
    model = estimator("KMeans", chosen_k).fit(train)
    return {name: float(np.mean(model.transform(data).min(axis=1)**2))
            for name, data in [("train_msd", train), ("test_msd", test)]}


def composition(data, labels):
    # Испытательный статус используется впервые после фиксации всех разбиений.
    rows = []
    failure = data.outcome.to_numpy() == 0
    for method in METHODS:
        for group in np.unique(labels[method]):
            mask = labels[method] == group
            rows.append(dict(method=method, group=int(group), n=int(mask.sum()),
                             failed=int(failure[mask].sum()), failure_rate=float(failure[mask].mean())))
    return rows


def save_fig(fig, name):
    fig.savefig(FIGURES / name, dpi=230, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def draw_clusters(points, choices, labels, grid, distances):
    palette = ["#206192", "#bb433f", "#397e5c", "#8d5ba1", "#ba7e28", "#3b8391"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.73), sharex=True, sharey=True, layout="constrained")
    for ax, method in zip(axes, METHODS):
        groups = labels[method]
        for group in sorted(np.unique(groups)):
            mask = groups == group
            style = (dict(c="#777777", marker="x", s=9, linewidths=.6) if group == -1
                     else dict(c=palette[(group-1) % len(palette)], marker="o", s=9, linewidths=0))
            ax.scatter(points[mask, 0], points[mask, 1], alpha=.73, **style)
        k = choices[method]["n_clusters"]
        ax.set_title(f"{method}  ($K={k}$)")
        ax.set_xlabel("PC1, отн. ед.")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("PC2, отн. ед.")
    save_fig(fig, "cluster_plane.png")

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4), layout="constrained")
    for method, color, marker in [("KMeans", palette[0], "o"), ("Ward", palette[1], "s")]:
        rows = [e for e in grid if e["method"] == method]
        k = [e["k"] for e in rows]
        axes[0].plot(k, [e["silhouette"] for e in rows], marker=marker, ms=3, c=color, label=method)
        axes[1].plot(k, [e["ari_median"] for e in rows], marker=marker, ms=3, c=color)
    axes[0].set(xlabel="Число групп", ylabel="Средний силуэт", xticks=range(2, 7))
    axes[0].legend(fontsize=8, loc="best")
    axes[1].set(xlabel="Число групп", ylabel="Медиана ARI", xticks=range(2, 7))
    axes[2].plot(np.arange(1, len(points)+1), np.sort(distances), c=palette[0])
    axes[2].axhline(choices["DBSCAN"]["eps"], c=palette[1], ls="--", label="Медиана")
    axes[2].set(xlabel="Номер по возрастанию", ylabel="Расстояние, отн. ед.")
    axes[2].legend(fontsize=8)
    save_fig(fig, "cluster_choice.png")

    index = np.sort(np.random.default_rng(SEED).choice(len(points), 80, replace=False))
    fig, ax = plt.subplots(figsize=(6.3, 2.25), layout="constrained")
    dendrogram(linkage(points[index], method="ward"), ax=ax, no_labels=True,
               color_threshold=0, above_threshold_color=palette[0])
    ax.set(xlabel="80 запусков в порядке расположения листьев",
           ylabel="Расстояние Уорда, отн. ед.")
    save_fig(fig, "cluster_ward.png")


def main():
    data = load_data()
    scores = pd.read_csv(RESULTS / "pca_scores.csv")
    if not scores[["Study", "Run"]].equals(data[["Study", "Run"]]):
        raise ValueError("Ключи Study, Run в координатах PCA и исходной таблице различаются.")
    train_mask = data.Study.to_numpy() != TEST_STUDY
    pc = scores[[f"pc{j}" for j in range(1, N_PCS+1)]].to_numpy()
    if not np.isfinite(pc).all():
        raise ValueError("В PCA-координатах обнаружены нечисловые значения.")
    train, test = pc[train_mask], pc[~train_mask]
    with threadpool_limits(limits=1):
        labels, choices, grid, distances = study_clusters(train)
        scaling = scale_comparison(train, choices, labels)
        holdout = holdout_kmeans(train, test, choices["KMeans"]["k"])
    populations = composition(data.loc[train_mask], labels)
    summary = dict(n_train=len(train), n_test=len(test), p=N_PCS, min_samples=MIN_SAMPLES,
                   resample_pairs=25, subsample_fraction=.80, chosen=choices, grid=grid,
                   comparison_ari=float(adjusted_rand_score(labels["KMeans"], labels["Ward"])),
                   scaling=scaling, composition=populations, holdout_kmeans=holdout)
    (RESULTS / "clusters.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                          encoding="utf-8")
    pd.DataFrame(populations).to_csv(RESULTS / "cluster_composition.csv", index=False)
    pd.DataFrame(grid).to_csv(RESULTS / "cluster_grid.csv", index=False)
    members = data.loc[train_mask, ["Study", "Run"]].copy()
    for name in METHODS:
        members[name] = labels[name]
    members.to_csv(RESULTS / "cluster_members.csv", index=False)
    FIGURES.mkdir(exist_ok=True)
    with plt.rc_context({"font.family":"DejaVu Serif", "font.size":9, "axes.titlesize":10,
                         "axes.spines.top":False, "axes.spines.right":False}):
        draw_clusters(train, choices, labels, grid, distances)


if __name__ == "__main__":
    main()
