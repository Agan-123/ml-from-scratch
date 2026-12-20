"""Gaussian naive Bayes.

Each class gets a bell curve per column. "Naive" means that the columns are
treated as independent, so their probabilities can simply be multiplied.
"""

import numpy as np


class GaussianNB:
    def __init__(self, smoothing=1e-9):
        self.smoothing = smoothing

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        groups = [X[y == c] for c in self.classes_]
        self.prior_ = np.array([len(g) / len(X) for g in groups])
        self.mean_ = np.array([g.mean(axis=0) for g in groups])
        # A little extra variance avoids dividing by zero on constant columns.
        extra = self.smoothing * X.var(axis=0).max()
        self.var_ = np.array([g.var(axis=0) for g in groups]) + extra
        return self

    def _log_joint(self, X):
        # Adding logs replaces multiplying many tiny numbers, which would become 0.
        X = np.asarray(X, dtype=float)[:, None, :]
        log_bell = -0.5 * (np.log(2 * np.pi * self.var_) + (X - self.mean_) ** 2 / self.var_)
        return np.log(self.prior_) + log_bell.sum(axis=2)

    def predict_proba(self, X):
        scores = self._log_joint(X)
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._log_joint(X).argmax(axis=1)]
