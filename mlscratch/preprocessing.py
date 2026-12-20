"""Getting data ready: splitting and scaling."""

import numpy as np


def train_test_split(X, y, test_size=0.25, seed=0):
    """Shuffle, then keep a part aside that the model never trains on."""
    X, y = np.asarray(X), np.asarray(y)
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows")
    n_test = round(len(X) * test_size)
    if not 0 < n_test < len(X):
        raise ValueError("both parts need at least one row")
    order = np.random.default_rng(seed).permutation(len(X))
    test, train = order[:n_test], order[n_test:]
    return X[train], X[test], y[train], y[test]


class StandardScaler:
    """Give every column mean 0 and spread 1.

    Fit on training data only. Using the test data too would leak information
    about it into the model.
    """

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        spread = X.std(axis=0)
        self.scale_ = np.where(spread == 0, 1.0, spread)  # constant columns
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)
