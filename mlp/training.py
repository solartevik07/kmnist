"""Навчання з ранньою зупинкою і підбір гіперпараметрів на validation."""
import copy
import time
import warnings

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

import config
from mlp.data import prepare
from mlp.models import build_logreg, build_mlp, build_most_frequent, n_params

warnings.filterwarnings("ignore")
LABELS = list(range(config.N_CLASSES))


def test_metrics(model, d):
    pred = model.predict(d["X_te"])
    return dict(test_acc=accuracy_score(d["y_te"], pred), f1=f1_score(d["y_te"], pred, average="macro"),
                cm=confusion_matrix(d["y_te"], pred, labels=LABELS))


def train_mlp(hidden, alpha, d, seed=0):
    model = build_mlp(hidden, alpha, len(d["y_tr"]), seed)
    rng = np.random.default_rng(seed)
    mon = rng.choice(len(d["y_tr"]), size=min(config.MONITOR_SIZE, len(d["y_tr"])), replace=False)
    Xm, ym = d["X_tr"][mon], d["y_tr"][mon]
    h = {k: [] for k in ("loss", "val_loss", "train_acc", "val_acc")}
    best, best_vl, best_ep, wait = None, np.inf, 0, 0
    start = time.perf_counter()
    for epoch in range(1, config.MAX_EPOCHS + 1):
        model.partial_fit(d["X_tr"], d["y_tr"], classes=LABELS)
        p_m, p_va = model.predict_proba(Xm), model.predict_proba(d["X_va"])
        val_loss = log_loss(d["y_va"], p_va, labels=LABELS)
        h["loss"].append(log_loss(ym, p_m, labels=LABELS))
        h["val_loss"].append(val_loss)
        h["train_acc"].append(accuracy_score(ym, p_m.argmax(1)))
        h["val_acc"].append(accuracy_score(d["y_va"], p_va.argmax(1)))
        if val_loss < best_vl - 1e-4:
            best, best_vl, best_ep, wait = copy.deepcopy(model), val_loss, epoch, 0
        else:
            wait += 1
            if wait >= config.PATIENCE:
                break
    return best, dict(alpha=alpha, best_val_loss=best_vl, best_epoch=best_ep, epochs_run=len(h["val_loss"]),
                      train_acc=h["train_acc"][best_ep - 1], val_acc=h["val_acc"][best_ep - 1],
                      train_time=time.perf_counter() - start, history=h)


def run_all(seed, train_size, keep=False):
    d = prepare(seed, train_size)
    out, models = [], {}

    start = time.perf_counter()
    dummy = build_most_frequent().fit(d["X_tr"], d["y_tr"])
    out.append(dict(model="Найчастіший клас", params=0, hp="-", train_time=time.perf_counter() - start,
                    val_acc=accuracy_score(d["y_va"], dummy.predict(d["X_va"])),
                    train_acc=accuracy_score(d["y_tr"], dummy.predict(d["X_tr"])), **test_metrics(dummy, d)))

    grid = []
    for C in config.LOGREG_CS:
        start = time.perf_counter()
        lr = build_logreg(C).fit(d["X_tr"], d["y_tr"])
        grid.append((log_loss(d["y_va"], lr.predict_proba(d["X_va"]), labels=LABELS), C, lr, time.perf_counter() - start))
    _, C, lr, t = min(grid, key=lambda g: g[0])
    models["Логістична регресія"] = lr
    out.append(dict(model="Логістична регресія", params=n_params(lr), hp=f"C={C:g}", train_time=t,
                    val_acc=accuracy_score(d["y_va"], lr.predict(d["X_va"])),
                    train_acc=accuracy_score(d["y_tr"], lr.predict(d["X_tr"])), **test_metrics(lr, d)))

    for name, hidden in config.ARCH.items():
        runs = [train_mlp(hidden, a, d, seed) for a in config.ALPHAS]
        model, info = min(runs, key=lambda r: r[1]["best_val_loss"])
        models[name] = model
        row = dict(model=f"{name} MLP", params=n_params(model), hp=f"α={info['alpha']:g}", alpha=info["alpha"],
                   best_epoch=info["best_epoch"], val_acc=info["val_acc"], train_acc=info["train_acc"],
                   train_time=info["train_time"], **test_metrics(model, d))
        if keep:
            row["history"] = info["history"]
            row["grid"] = [dict(alpha=r[1]["alpha"], val_loss=r[1]["best_val_loss"],
                                gap=r[1]["train_acc"] - r[1]["val_acc"]) for r in runs]
        out.append(row)

    for r in out:
        r["gap"] = r["train_acc"] - r["val_acc"]
    return (out, models, d) if keep else out
