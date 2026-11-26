"""Моделі: три MLP і два бейзлайни."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

import config


def build_mlp(hidden, alpha, n_train, seed=0):
    return MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                         learning_rate_init=config.LEARNING_RATE,
                         batch_size=min(config.BATCH_SIZE, n_train), alpha=alpha, random_state=seed)


def build_most_frequent():
    return DummyClassifier(strategy="most_frequent")


def build_logreg(C):
    return LogisticRegression(C=C, max_iter=config.LOGREG_MAX_ITER)


def layers_text(hidden):
    return " → ".join(str(n) for n in (config.N_PIXELS, *hidden, config.N_CLASSES))


def n_params(model):
    if hasattr(model, "coefs_"):
        return sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)
    if hasattr(model, "coef_"):
        return model.coef_.size + model.intercept_.size
    return 0
