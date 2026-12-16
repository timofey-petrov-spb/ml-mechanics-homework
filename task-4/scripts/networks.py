"""MLP для диагностики привода. Обучение и выбор параметров только на train/val."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "figures"
SEEDS = (123067, 123068, 123069, 123070, 123071)
MAX_EPOCHS = 90
PATIENCE = 12
WIDTHS = (8, 32, 96)
ACTIVATIONS = ("relu", "tanh")
RATES = (10**-4.5, 10**-3.5, 10**-2.5, 10**-1.5)
BATCHES = (64, 256, 1024)
DECAYS = (0., .001, .1)
OPTIMIZERS = ("adamw", "sgd")
SPLIT_SEED = 123067
# Одинаковый порядок арифметики на одном процессорном потоке.
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


@dataclass(frozen=True)
class Config:
    width: int = 32
    depth: int = 2
    activation: str = "relu"
    lr: float = 10**-2.5
    batch: int = 256
    decay: float = 0.
    optim: str = "adamw"


def fit(X_train, y_train, X_val, y_val, cfg, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """Фиксирует StandardScaler на train и возвращает сеть с минимумом val CE."""
    started = time.perf_counter()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    scaler = StandardScaler().fit(X_train)
    xt = torch.from_numpy(scaler.transform(X_train).astype(np.float32))
    xv = torch.from_numpy(scaler.transform(X_val).astype(np.float32))
    yt = torch.as_tensor(np.asarray(y_train), dtype=torch.long)
    yv = torch.as_tensor(np.asarray(y_val), dtype=torch.long)
    dims = [xt.shape[1], *([cfg.width] * cfg.depth), int(yt.max()) + 1]
    layers = []
    for layer_number, (dim_in, dim_out) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(dim_in, dim_out))
        if layer_number < len(dims) - 2:
            layers.append(nn.ReLU() if cfg.activation == "relu" else nn.Tanh())
    model = nn.Sequential(*layers)
    linear = [layer for layer in layers if isinstance(layer, nn.Linear)]
    # Не штрафуем смещения. При сравнении оптимизаторов decay равен нулю.
    groups = [{"params": [layer.weight for layer in linear], "weight_decay": cfg.decay},
              {"params": [layer.bias for layer in linear], "weight_decay": 0.}]
    if cfg.optim == "sgd":
        optimizer = torch.optim.SGD(groups, lr=cfg.lr, momentum=.9)
    else:
        optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        for ids in torch.randperm(len(yt), generator=generator).split(cfg.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xt[ids]), yt[ids])
            loss.backward()
            optimizer.step()
        # Градиент именно полной средней обучающей CE в конце эпохи.
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        train_loss = criterion(model(xt), yt)
        train_loss.backward()
        with torch.no_grad():
            validation_loss = criterion(model(xv), yv).item()
            row = {"epoch": epoch, "train_loss": train_loss.item(), "val_loss": validation_loss}
            for j, layer in enumerate(linear, 1):
                row[f"grad{j}"] = layer.weight.grad.norm().item()
                row[f"weight{j}"] = layer.weight.norm().item()
        history.append(row)
        if validation_loss < best_loss:
            best_epoch, best_loss = epoch, validation_loss
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
    if best_weights is None:
        raise FloatingPointError("Не получено конечное значение проверочной ошибки.")
    model.load_state_dict(best_weights)
    model.eval()
    return dict(model=model, scaler=scaler, history=history, best_epoch=best_epoch, stop_epoch=epoch,
                seconds=time.perf_counter()-started)


def logits(fit_result, X_raw):
    xs = fit_result["scaler"].transform(X_raw).astype(np.float32)
    with torch.no_grad():
        return torch.cat([fit_result["model"](x)
                          for x in torch.from_numpy(xs).split(4096)])


def predict_proba(fit_result, X_raw):
    return logits(fit_result, X_raw).softmax(dim=1).numpy()


def metrics(y, raw_scores, full=False):
    proba = raw_scores.softmax(dim=1).numpy()
    true_labels = torch.as_tensor(np.asarray(y), dtype=torch.long)
    # log-softmax по логитам устойчив, даже когда softmax в float32 обнуляется.
    losses = nn.functional.cross_entropy(raw_scores.double(), true_labels, reduction="none")
    pred = proba.argmax(axis=1)
    result = {"f1": float(f1_score(y, pred, average="macro")),
              "ce": losses.mean().item(), "ba": float(balanced_accuracy_score(y, pred)),
              "max_ce_row": losses.max().item(),
              "top1_loss_share": (losses.max() / losses.sum()).item(),
              "top5_loss_share": (losses.topk(min(5, len(y))).values.sum() / losses.sum()).item()}
    if full:
        # Нормализация float64 устраняет погрешность суммы выходов softmax float32.
        p = proba.astype(np.float64)
        p /= p.sum(axis=1, keepdims=True)
        result["auc"] = float(roc_auc_score(y, p, average="macro", multi_class="ovr"))
        result["f1_class"] = f1_score(y, pred, average=None).tolist()
    return result


def candidates():
    base = Config()
    grid = [replace(base, width=w, depth=d, activation=a)
            for w in WIDTHS for d in (1, 2) for a in ACTIVATIONS]
    grid += [replace(base, lr=lr) for lr in RATES]
    grid += [replace(base, batch=b) for b in BATCHES]
    grid += [replace(base, decay=wd) for wd in DECAYS]
    grid += [replace(base, optim=o) for o in OPTIMIZERS]
    return list(dict.fromkeys(grid))


def nested_indices(y, sizes):
    """Строго вложенные стратифицированные подвыборки; один порядок внутри класса."""
    rng = np.random.default_rng(SPLIT_SEED)
    by_class = [rng.permutation(np.flatnonzero(y == label)) for label in np.unique(y)]
    counts = np.array([len(ids) for ids in by_class])
    result = {}
    for n in sizes:
        if n == len(y):
            result[n] = np.arange(n)
            continue
        target = n * counts / len(y)
        quotas = np.floor(target).astype(int)
        add = np.argsort(quotas-target, kind="stable")[:n-quotas.sum()]
        quotas[add] += 1
        result[n] = np.sort(np.concatenate([ids[:k] for ids, k in zip(by_class, quotas)]))
    for small, big in zip(sizes, sizes[1:]):
        if not np.isin(result[small], result[big]).all():
            raise ValueError("Нарушена вложенность обучающих выборок.")
    return result


def activation_check(x, y, v, yv, val_indices, runs):
    """Парный контроль чувствительности критерия остановки, только на валидации."""
    clipped = v.clip(x.min(axis=0), x.max(axis=0))
    changed = v != clipped
    z = np.abs(StandardScaler().fit(x).transform(v))
    extreme = z.max(axis=1).argsort()[::-1][:2]
    additional, seconds, scores, curves = 0, 0., [], []
    for activation in ACTIVATIONS:
        cfg = Config(width=96, depth=2, activation=activation)
        for seed in SEEDS:
            existing = runs.get((cfg, seed, "raw", len(y)))
            if existing is None:
                raw = fit(x, y, v, yv, cfg, seed)
                additional += 1
                seconds += raw["seconds"]
            else:
                raw = existing[1]
            alt = fit(x, y, clipped, yv, cfg, seed)
            additional += 1
            seconds += alt["seconds"]
            # На общих эпохах градиенты и обновления должны в точности совпасть.
            for h1, h2 in zip(raw["history"], alt["history"]):
                if h1["train_loss"] != h2["train_loss"]:
                    raise ValueError("Различаются траектории обучения парного контроля.")
            for mode, fitted in [("raw", raw), ("clipped", alt)]:
                for h in fitted["history"]:
                    curves.append(dict(seed=seed, activation=activation, mode=mode, **h))
            raw_scores = logits(raw, v)
            losses = nn.functional.cross_entropy(raw_scores.double(), torch.as_tensor(yv),
                                                 reduction="none").numpy()
            scores.append(dict(activation=activation, seed=seed, epoch=raw["best_epoch"],
                               epoch_clipped=alt["best_epoch"], stop=raw["stop_epoch"],
                               stop_clipped=alt["stop_epoch"],
                               two_row_share=float(losses[extreme].sum()/losses.sum()),
                               raw=metrics(yv, raw_scores),
                               fixed=metrics(yv, logits(raw, clipped)),
                               clipped=metrics(yv, logits(alt, clipped))))
    pd.DataFrame(curves).to_csv(OUT / "activation_history.csv", index=False)
    return dict(rows=scores, extra_fits=additional, seconds=seconds,
                n_rows=int(changed.any(axis=1).sum()), n_entries=int(changed.sum()),
                source_rows=(val_indices[extreme]+1).tolist(),
                columns=(z[extreme].argmax(axis=1)+1).tolist(),
                max_z=z[extreme].max(axis=1).tolist())


def experiment():
    from data import add_physics, load_split
    data = load_split()
    x, y = data["X_train"], data["y_train"]
    v, yv = data["X_val"], data["y_val"]
    feature_pairs = {"raw": (x, v), "physics": (add_physics(x), add_physics(v))}
    sizes = [n for n in (500, 1500, 3000) if n < len(y)] + [len(y)]
    subsets = nested_indices(y, sizes)
    grid = candidates()
    runs = {}
    config_ids = {cfg: i+1 for i, cfg in enumerate(grid)}

    def compute(cfg, seed, features="raw", n=len(y)):
        key = (cfg, seed, features, n)
        if key in runs:
            return runs[key]
        train_x, val_x = feature_pairs[features]
        idx = subsets[n]
        fitted = fit(train_x[idx], y[idx], val_x, yv, cfg, seed)
        val = metrics(yv, logits(fitted, val_x))
        record = dict(id=len(runs)+1, config_id=config_ids[cfg], cfg=asdict(cfg), seed=seed,
                      features=features, n=n, params=sum(p.numel() for p in fitted["model"].parameters()),
                      seconds=fitted["seconds"], best_epoch=fitted["best_epoch"],
                      stop_epoch=fitted["stop_epoch"], val=val)
        runs[key] = (record, fitted)
        print(f"MLP {record['id']:02} cfg={config_ids[cfg]:02} {features} n={n} seed={seed}: "
              f"F1(val)={val['f1']:.4f}, epoch={record['best_epoch']}/{record['stop_epoch']}", flush=True)
        return runs[key]

    for cfg in grid:
        compute(cfg, SEEDS[0])
    def rank(cfg):
        r, _ = runs[cfg, SEEDS[0], "raw", len(y)]
        return (-r["val"]["f1"], r["val"]["ce"], r["params"], config_ids[cfg])
    # Для каждой глубины выбираем лучшую конфигурацию по валидации.
    finalists = [min((cfg for cfg in grid if cfg.depth == d), key=rank) for d in (1, 2)]
    for cfg in finalists:
        for seed in SEEDS:
            compute(cfg, seed)
    def repeated_rank(cfg):
        rows = [runs[cfg, seed, "raw", len(y)][0] for seed in SEEDS]
        return (-np.mean([r["val"]["f1"] for r in rows]),
                np.mean([r["val"]["ce"] for r in rows]), rows[0]["params"])
    primary = min(finalists, key=repeated_rank)
    # Представитель задаётся медианным валидационным macro-F1, без обращения к тесту.
    by_score = sorted(SEEDS, key=lambda s: runs[primary, s, "raw", len(y)][0]["val"]["f1"])
    representative = by_score[len(by_score)//2]
    for seed in SEEDS:
        compute(primary, seed, features="physics")
    for n in sizes[:-1]:
        for seed in SEEDS[:3]:
            compute(primary, seed, n=n)

    # Диагностический опыт не участвует в отборе моделей.
    check = activation_check(x, y, v, yv, data["idx_val"], runs)
    # После фиксации всех решений раскрываем метки неизменяемого теста.
    test_x = {"raw": data["X_test"], "physics": add_physics(data["X_test"])}
    test_y = data["y_test"]
    final_ids, size_ids, screen_ids, physics_ids = [], [], [], []
    for (cfg, seed, feat, n), (r, fitted) in runs.items():
        is_final = n == len(y) and feat == "raw" and cfg in finalists
        is_size = cfg == primary and feat == "raw" and seed in SEEDS[:3]
        physical = feat == "physics"
        if is_final or is_size or physical:
            raw_scores = logits(fitted, test_x[feat])
            r["test"] = metrics(test_y, raw_scores, full=True)
            if is_final and cfg == primary and seed == representative:
                np.savez_compressed(OUT / "net_probs.npz", y_test=test_y, proba=raw_scores.softmax(dim=1).numpy())
        if is_final:
            final_ids.append(r["id"])
        if is_size:
            size_ids.append(r["id"])
        if physical:
            physics_ids.append(r["id"])
        if feat == "raw" and n == len(y) and seed == SEEDS[0]:
            screen_ids.append(r["id"])
    records = [r for r, fitted in runs.values()]
    histories = []
    for r, fitted in runs.values():
        for h in fitted["history"]:
            histories.append({"id": r["id"], **h})
    hframe = pd.DataFrame(histories)
    hframe.to_csv(OUT / "net_history.csv", index=False)
    summary = dict(runs=records, screen_ids=screen_ids, finalist_ids=final_ids, size_ids=size_ids,
                   physics_ids=physics_ids, primary_config=config_ids[primary],
                   representative_seed=representative,
                   representative_id=runs[primary, representative, "raw", len(y)][0]["id"],
                   finalist_configs=[config_ids[cfg] for cfg in finalists],
                   seed_list=list(SEEDS), max_epochs=MAX_EPOCHS, patience=PATIENCE, sizes=sizes,
                   activation_check=check, fits=len(runs)+check["extra_fits"],
                   seconds=sum(r["seconds"] for r in records)+check["seconds"],
                   torch_version=str(torch.__version__), threads=torch.get_num_threads(),
                   max_abs_z_train=float(np.abs(StandardScaler().fit_transform(x)).max()),
                   max_abs_z_val=float(np.abs(StandardScaler().fit(x).transform(v)).max()))
    return summary, hframe


def save_plot(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=210, bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def draw(summary, hist):
    rows = {r["id"]: r for r in summary["runs"]}
    screening = {Config(**rows[i]["cfg"]): rows[i] for i in summary["screen_ids"]}
    base = Config()
    chosen = [rows[i] for i in summary["finalist_ids"]
              if rows[i]["config_id"] == summary["primary_config"]]
    colors = ["#294f75", "#ba4b36", "#4d8070", "#98713e", "#8668a0"]
    control = pd.read_csv(OUT / "activation_history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), layout="constrained")
    for ax, activation, title in zip(axes, ACTIVATIONS, ["ReLU", r"$\tanh$"]):
        pair = control[(control.seed == SEEDS[0]) & (control.activation == activation)]
        for mode, color, style, label in [("raw", colors[1], "-", "Исходные значения"),
                                          ("clipped", colors[0], "--", "После ограничения")]:
            h = pair[pair["mode"] == mode]
            best = h.loc[h.val_loss.idxmin()]
            ax.plot(h.epoch, h.val_loss, color=color, ls=style, lw=1.5, label=label)
            ax.scatter(best.epoch, best.val_loss, edgecolors=color, facecolors="none",
                       s=38 if mode == "raw" else 15, zorder=4)
        ax.set(title=title, xlabel="Эпоха", yscale="log")
    axes[0].set_ylabel("Проверочная CE")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
    save_plot(fig, "net_activation_check")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), sharex=True, sharey=True,
                             layout="constrained")
    ordered = sorted(chosen, key=lambda a: a["seed"])
    for ax, title, k in zip(axes, ["Обучение", "Проверка"], ["train_loss", "val_loss"]):
        for r, color in zip(ordered, colors):
            h = hist[hist.id == r["id"]].set_index("epoch")
            ax.plot(h.index, h[k], lw=1.05, color=color, label=str(r["seed"]))
            ax.scatter(r["stop_epoch"], h.loc[r["stop_epoch"], k], c=color, marker="x", s=18)
            if k == "val_loss":
                ax.scatter(r["best_epoch"], h.loc[r["best_epoch"], k], facecolors="none",
                           edgecolors=color, s=22, linewidths=1)
        ax.set(title=title, xlabel="Эпоха", yscale="log")
    axes[0].set_ylabel("Средняя кросс-энтропия")
    axes[1].legend(title="Инициализация", fontsize=7, title_fontsize=7, ncol=1)
    save_plot(fig, "net_learning")

    r = rows[summary["representative_id"]]
    h = hist[hist.id == r["id"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    for ax, key, ylabel in zip(axes, ["grad", "weight"],
                               ["Норма градиента", "Норма весов"]):
        for j in range(1, r["cfg"]["depth"]+2):
            ax.plot(h.epoch, h[f"{key}{j}"], lw=1.3, label=f"Слой {j}", c=colors[j-1])
        ax.axvline(r["best_epoch"], ls="--", lw=.9, color=".3")
        ax.set(xlabel="Эпоха", ylabel=ylabel, yscale="log")
    axes[1].legend(fontsize=8, loc="best")
    save_plot(fig, "net_norms")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3), layout="constrained", sharey=True)
    for act, c in zip(ACTIVATIONS, colors):
        for dep, marker in [(1, "o"), (2, "s")]:
            rr = [screening[replace(base, width=w, depth=dep, activation=act)] for w in WIDTHS]
            err = [1-r["val"]["f1"] for r in rr]
            label = f"{'ReLU' if act == 'relu' else act}, {dep} сл."
            style = "-" if dep == 1 else "--"
            for ax, xxx in zip(axes, [WIDTHS, [r["params"] for r in rr]]):
                ax.plot(xxx, err, marker=marker, ls=style, c=c, lw=1.2, ms=4, label=label)
    axes[0].set(xlabel="Ширина скрытого слоя", ylabel="1 − макро-F1, проверка",
                xscale="log", yscale="log", xticks=WIDTHS, xticklabels=WIDTHS)
    axes[1].set(xlabel="Обучаемые параметры, шт.", xscale="log")
    axes[1].legend(fontsize=7.4)
    save_plot(fig, "net_architecture")

    axes_sets = [("lr", RATES, "Скорость обучения"), ("batch", BATCHES, "Размер мини-батча"),
                 ("decay", DECAYS, "Weight decay"), ("optim", OPTIMIZERS, "Оптимизатор")]
    labels = {"lr": ["0,000032", "0,00032", "0,0032", "0,032"],
              "batch": ["64", "256", "1024"], "decay": ["0", "0,001", "0,1"],
              "optim": ["AdamW", "SGD"]}
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.65), layout="constrained", sharey=True)
    for ax, (field, vals, title) in zip(axes.flat, axes_sets):
        vals_y = [1-screening[replace(base, **{field: val})]["val"]["f1"] for val in vals]
        ax.plot(np.arange(len(vals)), vals_y, color=colors[0], marker="o", lw=1.1)
        ax.set(ylim=(0, 1), xlabel=title, xticks=range(len(vals)), xticklabels=labels[field])
    for ax in axes[:, 0]:
        ax.set_ylabel("1 − макро-F1, проверка")
    save_plot(fig, "net_optimizer")

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.8), layout="constrained", sharey=True)
    for ax, (field, vals, title) in zip(axes.flat, axes_sets):
        for val, lbl, color in zip(vals, labels[field], colors):
            r = screening[replace(base, **{field: val})]
            h = hist[hist.id == r["id"]]
            ax.plot(h.epoch, h.val_loss, lw=1.1, color=color, label=lbl)
            ax.scatter(r["best_epoch"], h[h.epoch == r["best_epoch"]].val_loss, c=color, s=12)
        ax.set(title=title, xlabel="Эпоха", yscale="log")
        ax.legend(fontsize=7, ncol=2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Проверочная CE")
    save_plot(fig, "net_paths")

    sizes = summary["sizes"]
    fig, ax = plt.subplots(figsize=(6, 2.95), layout="constrained")
    for dataset, color, label, style in zip(["val", "test"], colors, ["Проверка", "Тест"],
                                             ["-", "--"]):
        at_n = [[rows[i][dataset]["f1"] for i in summary["size_ids"] if rows[i]["n"] == n]
                for n in sizes]
        ymin, ymax = np.min(at_n, axis=1), np.max(at_n, axis=1)
        ax.plot(sizes, np.mean(at_n, axis=1), marker="o", lw=1.4, ms=4, c=color, ls=style,
                label=label)
        ax.fill_between(sizes, ymin, ymax, color=color, alpha=.12, linewidth=0)
    ax.set(xlabel="Обучающие наблюдения, шт.", ylabel="Макро-F1", xticks=sizes)
    ax.legend(fontsize=8)
    save_plot(fig, "net_size")


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    started = time.perf_counter()
    summary, hist = experiment()
    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18}):
        draw(summary, hist)
    summary["elapsed"] = time.perf_counter() - started
    (OUT / "net_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
