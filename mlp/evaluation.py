"""Таблиці результатів і перевірка стабільності."""
import time

import pandas as pd
from joblib import Parallel, delayed

import config
from mlp.training import run_all

ORDER = ["Найчастіший клас", "Логістична регресія", "Мала MLP", "Середня MLP", "Велика MLP"]


def table(rows):
    cols = ["model", "params", "hp", "best_epoch", "train_acc", "val_acc", "gap", "test_acc", "f1", "train_time"]
    t = pd.DataFrame(rows).reindex(columns=cols).set_index("model")
    t.columns = ["Параметрів", "Гіперпар.", "Епоха", "Train acc", "Val acc", "Train−Val", "Test acc", "F1-macro", "Навч., с"]
    return t.round(3)


def repeat_experiment(repeats=config.REPEATS):
    start = time.perf_counter()
    jobs = [(s, sc) for sc in config.SCENARIOS for s in range(repeats)]
    res = Parallel(n_jobs=-1)(delayed(run_all)(s, config.SCENARIOS[sc]) for s, sc in jobs)
    print(f"Повторення ({len(jobs)} запусків) готово за {time.perf_counter() - start:.0f} с")
    rep = pd.DataFrame([dict(scenario=sc, seed=s, model=r["model"], test_acc=r["test_acc"], f1=r["f1"],
                             gap=r["gap"], time=r["train_time"])
                        for (s, sc), rr in zip(jobs, res) for r in rr])
    summary = rep.groupby(["scenario", "model"]).agg(
        acc_mean=("test_acc", "mean"), acc_std=("test_acc", "std"), f1=("f1", "mean"),
        gap=("gap", "mean"), time=("time", "mean")).round(3)
    summary = summary.reindex(pd.MultiIndex.from_product([list(config.SCENARIOS), ORDER]))
    summary.columns = ["Test acc (середнє)", "std", "F1-macro", "Train−Val", "Навч., с"]
    return summary
