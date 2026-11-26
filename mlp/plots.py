"""Графіки."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

import config
from mlp.evaluation import ORDER

NAMES = config.CLASS_NAMES


def _row(results, name):
    return next(x for x in results if x["model"] == name)


def _img(x):
    return x.reshape(28, 28)


def samples(X, y, per_class=10, seed=0):
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(config.N_CLASSES, per_class, figsize=(per_class * 0.9, config.N_CLASSES * 0.9))
    for c in range(config.N_CLASSES):
        idx = rng.choice(np.where(y == c)[0], per_class, replace=False)
        for j, i in enumerate(idx):
            ax[c, j].imshow(_img(X[i]), cmap="gray_r")
            ax[c, j].set_xticks([]); ax[c, j].set_yticks([])
        ax[c, 0].set_ylabel(NAMES[c], rotation=0, labelpad=16, va="center")
    fig.suptitle("Приклади знаків (рядок — клас)", y=0.995)
    fig.tight_layout()
    return fig


def learning_curves(main):
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    for r, sc in enumerate(config.SCENARIOS):
        for c, name in enumerate(config.ARCH):
            row = _row(main[sc][0], f"{name} MLP")
            h, be = row["history"], row["best_epoch"]
            a = ax[r, c]
            a.plot(h["loss"], label="train loss")
            a.plot(h["val_loss"], label="validation loss")
            a.axvline(be - 1, color="gray", ls=":")
            a.plot(be - 1, h["val_loss"][be - 1], "ko")
            a.set_title(f'Сценарій {sc} — {name} MLP ({row["hp"]})')
            a.set_xlabel("епоха"); a.set_ylabel("log-loss"); a.legend()
    fig.tight_layout()
    return fig


def comparison(main):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    names = [r["model"] for r in main["A"][0]]
    x, w = np.arange(len(names)), 0.38
    for i, sc in enumerate(config.SCENARIOS):
        for a, key in zip(ax, ("test_acc", "gap", "train_time")):
            a.bar(x + (i - .5) * w, [r[key] for r in main[sc][0]], w, label=f"Сценарій {sc}")
    for a, t in zip(ax, ["Test accuracy", "Перенавчання: train − validation accuracy", "Час навчання, с (логарифмічна шкала)"]):
        a.set_xticks(x); a.set_xticklabels([n.replace(" ", "\n") for n in names]); a.set_title(t); a.legend()
    ax[0].axhline(0.1, color="gray", ls="--", lw=.8)
    ax[2].set_yscale("log")
    fig.tight_layout()
    return fig


def regularization(main):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    for c, sc in enumerate(config.SCENARIOS):
        for name in config.ARCH:
            g = pd.DataFrame(_row(main[sc][0], f"{name} MLP")["grid"])
            line, = ax[0, c].plot(g.alpha, g.val_loss, "o-", label=name)
            ax[1, c].plot(g.alpha, g.gap, "o-", label=name, color=line.get_color())
            b = g.loc[g.val_loss.idxmin()]
            ax[0, c].plot(b.alpha, b.val_loss, "*", ms=16, color=line.get_color())
        ax[0, c].set_title(f"Сценарій {sc}: validation log-loss")
        ax[1, c].set_title(f"Сценарій {sc}: розрив train − val accuracy")
        for a in ax[:, c]:
            a.set_xscale("log"); a.set_xlabel("alpha"); a.legend()
    fig.tight_layout()
    return fig


def best_mlp(main, scenario="A"):
    mlps = [r for r in main[scenario][0] if r["model"].endswith("MLP")]
    return max(mlps, key=lambda r: r["val_acc"])["model"].replace(" MLP", "")


def confusion(main, scenario="A"):
    name = best_mlp(main, scenario)
    cm = _row(main[scenario][0], f"{name} MLP")["cm"]
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay(cmn, display_labels=NAMES).plot(ax=ax, colorbar=False, cmap="Blues", values_format=".2f")
    ax.set_title(f"Матриця помилок (частки по рядках): {name} MLP, сценарій {scenario}")
    fig.tight_layout()
    return fig


def errors(main, scenario="A", n=12):
    name = best_mlp(main, scenario)
    model, d = main[scenario][1][name], main[scenario][2]
    proba = model.predict_proba(d["X_te"])
    pred = proba.argmax(1)
    bad = np.where(pred != d["y_te"])[0]
    bad = bad[np.argsort(-proba[bad, pred[bad]])][:n]
    fig, ax = plt.subplots(2, n // 2, figsize=(n // 2 * 1.6, 4.2))
    for a, i in zip(ax.ravel(), bad):
        a.imshow(_img(d["X_te"][i]), cmap="gray_r")
        a.set_title(f"{NAMES[d['y_te'][i]]} → {NAMES[pred[i]]}", fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Найвпевненіші помилки ({name} MLP): справжній клас → відповідь моделі")
    fig.tight_layout()
    return fig


def stability(summary):
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, sc in enumerate(config.SCENARIOS):
        s = summary.loc[sc]
        ax.errorbar(np.arange(len(ORDER)) + (i - .5) * .15, s["Test acc (середнє)"], yerr=s["std"],
                    fmt="o", capsize=4, label=f"Сценарій {sc}")
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([o.replace(" ", "\n") for o in ORDER])
    ax.set_title("Test accuracy: середнє ± std за різними запусками"); ax.legend()
    fig.tight_layout()
    return fig
