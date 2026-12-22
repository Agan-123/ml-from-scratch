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


class MultinomialNB:
    """Naive Bayes for counts, such as how often each word appears in a message.

    Each class learns how likely each word is: its count of that word in the
    class, divided by all its words. A message's score for a class is the log
    of the class's share, plus, for every word in the message, the log of that
    word's chance, counted as many times as the word appears.

    A word a class never saw would get chance 0 and wipe out every other
    piece of evidence. Additive smoothing pretends that every word was seen
    alpha more times in every class.
    """

    def __init__(self, alpha=1.0):
        if alpha < 0:
            raise ValueError("alpha must not be negative")
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if (X < 0).any():
            raise ValueError("counts must not be negative")
        self.classes_ = np.unique(y)
        self.log_prior_ = np.log([np.mean(y == c) for c in self.classes_])
        counts = np.array([X[y == c].sum(axis=0) for c in self.classes_]) + self.alpha
        self.log_word_chance_ = np.log(counts / counts.sum(axis=1, keepdims=True))
        return self

    def _log_joint(self, X):
        return self.log_prior_ + np.asarray(X, dtype=float) @ self.log_word_chance_.T

    def predict_proba(self, X):
        scores = self._log_joint(X)
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._log_joint(X).argmax(axis=1)]
