"""K nearest neighbours: ask the k most similar known examples to vote."""

import numpy as np


class KNNClassifier:
    def __init__(self, k=5):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k

    def fit(self, X, y):
        """There is no training: the data itself is the model."""
        self.X_ = np.asarray(X, dtype=float)
        self.classes_, self.codes_ = np.unique(y, return_inverse=True)
        if self.k > len(self.X_):
            raise ValueError("k is larger than the number of examples")
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        # |a - b|^2 = |a|^2 - 2ab + |b|^2 gives every distance without a loop.
        distances = (
            (X**2).sum(axis=1)[:, None] - 2 * X @ self.X_.T + (self.X_**2).sum(axis=1)
        )
        nearest = np.argsort(distances, axis=1, kind="stable")[:, : self.k]
        votes = self.codes_[nearest]
        counts = (votes[:, :, None] == np.arange(len(self.classes_))).sum(axis=1)
        return self.classes_[counts.argmax(axis=1)]
