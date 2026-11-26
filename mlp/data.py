"""Читання, перевірка і підготовка даних."""
from functools import lru_cache

import numpy as np
from sklearn.model_selection import train_test_split

import config


def _load(name):
    path = config.DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Не знайдено {path}. Завантажте kmnist-*.npz з Kaggle (anokas/kuzushiji) у папку data/.")
    arr = np.load(path)["arr_0"]
    return arr.reshape(len(arr), -1) if arr.ndim == 3 else arr


def _keys(x):
    x = np.ascontiguousarray(x)
    return x.view(np.dtype((np.void, x.shape[1]))).ravel()


@lru_cache(maxsize=None)
def load_clean():
    X, y = _load("kmnist-train-imgs.npz"), _load("kmnist-train-labels.npz").astype(np.int64)
    Xt, yt = _load("kmnist-test-imgs.npz"), _load("kmnist-test-labels.npz").astype(np.int64)
    rep = {"train_read": len(y), "test_read": len(yt),
           "bad_labels": int((~np.isin(y, range(config.N_CLASSES))).sum() + (~np.isin(yt, range(config.N_CLASSES))).sum()),
           "pixel_min": int(X.min()), "pixel_max": int(X.max())}
    _, first = np.unique(_keys(X), return_index=True)
    keep = np.zeros(len(y), bool)
    keep[first] = True
    rep["duplicates_removed"] = int((~keep).sum())
    X, y = X[keep], y[keep]
    overlap = np.isin(_keys(X), _keys(Xt))
    rep["overlap_with_test_removed"] = int(overlap.sum())
    X, y = X[~overlap], y[~overlap]
    rep["train_after"] = len(y)
    rep["train_class_counts"] = np.bincount(y, minlength=config.N_CLASSES).tolist()
    rep["test_class_counts"] = np.bincount(yt, minlength=config.N_CLASSES).tolist()
    return X, y, Xt, yt, rep


def print_report():
    *_, rep = load_clean()
    print(f"Прочитано: train {rep['train_read']}, test {rep['test_read']}; розмір картинки 28x28 = {config.N_PIXELS} пікселів")
    print(f"Неправильні мітки: {rep['bad_labels']}; яскравість пікселів: {rep['pixel_min']}-{rep['pixel_max']}")
    print(f"Дублікатів у train прибрано: {rep['duplicates_removed']}; збігів з test прибрано: {rep['overlap_with_test_removed']}")
    c = rep["train_class_counts"]
    print(f"Після очищення train = {rep['train_after']}; прикладів на клас від {min(c)} до {max(c)}")
    print(f"Test = {rep['test_read']}; прикладів на клас: {rep['test_class_counts'][0]}")


def prepare(seed=config.SEED, train_size=None):
    X, y, Xt, yt, _ = load_clean()
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=config.VAL_SIZE, stratify=y, random_state=seed)
    if train_size and train_size < len(y_tr):
        X_tr, _, y_tr, _ = train_test_split(X_tr, y_tr, train_size=train_size, stratify=y_tr, random_state=seed)
    f = lambda a: a.astype(np.float32) / 255.0
    return dict(X_tr=f(X_tr), y_tr=y_tr, X_va=f(X_va), y_va=y_va, X_te=f(Xt), y_te=yt)
