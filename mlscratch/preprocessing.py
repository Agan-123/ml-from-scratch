"""Getting data ready: splitting, scaling and new columns."""

from itertools import combinations_with_replacement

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


class PolynomialFeatures:
    """Add powers and products of the columns, so a straight-line model can bend.

    With columns a and b and degree 2, the new columns are
    a, b, a*a, a*b, b*b. Linear regression on them fits a curved surface,
    while the maths stays that of a straight line, just in more columns.
    The number of columns grows fast with the degree, and high powers get
    huge, so scale the result before training.
    """

    def __init__(self, degree=2):
        if degree < 1:
            raise ValueError("degree must be at least 1")
        self.degree = degree

    def fit(self, X):
        n = np.asarray(X).shape[1]
        # Each entry lists the columns multiplied together, such as (0, 0, 1).
        self.terms_ = [
            terms
            for d in range(1, self.degree + 1)
            for terms in combinations_with_replacement(range(n), d)
        ]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([X[:, list(terms)].prod(axis=1) for terms in self.terms_])

    def fit_transform(self, X):
        return self.fit(X).transform(X)
