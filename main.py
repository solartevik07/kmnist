"""Лабораторна 2: три MLP різної складності на Kuzushiji-MNIST. Запуск: python main.py"""
import argparse
import time

import config
from mlp import data, evaluation, plots
from mlp.training import run_all


def save(fig, name):
    config.RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(config.RESULTS_DIR / name, dpi=120)
    plots.plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Порівняння трьох MLP на Kuzushiji-MNIST")
    p.add_argument("--repeats", type=int, default=config.REPEATS, help="кількість повторів для оцінки стабільності")
    args = p.parse_args()

    print("== 1. Дані ==")
    data.print_report()
    for name, size in config.SCENARIOS.items():
        d = data.prepare(config.SEED, size)
        print(f'Сценарій {name}: train {len(d["y_tr"])}, validation {len(d["y_va"])}, test {len(d["y_te"])}')
    d0 = data.prepare(config.SEED, None)
    save(plots.samples(d0["X_tr"], d0["y_tr"]), "01_samples.png")

    print("\n== 2. Основний експеримент (seed = %d) ==" % config.SEED)
    main_res = {}
    for sc, size in config.SCENARIOS.items():
        start = time.perf_counter()
        main_res[sc] = run_all(config.SEED, size, keep=True)
        print(f"Сценарій {sc} готово за {time.perf_counter() - start:.0f} с")
    for sc, size in config.SCENARIOS.items():
        print(f"\n=== Сценарій {sc}: train = {size} ===")
        print(evaluation.table(main_res[sc][0]).to_string())

    save(plots.learning_curves(main_res), "02_learning_curves.png")
    save(plots.comparison(main_res), "03_comparison.png")
    save(plots.regularization(main_res), "04_regularization.png")
    save(plots.confusion(main_res), "05_confusion_A.png")
    save(plots.errors(main_res), "06_errors_A.png")

    print("\n== 3. Стабільність: повтори з різними поділами та ініціалізаціями ==")
    summary = evaluation.repeat_experiment(args.repeats)
    print(summary.to_string())
    save(plots.stability(summary), "07_stability.png")
    print(f"\nГрафіки збережено у {config.RESULTS_DIR}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(str(err))
