"""Regression tree: predict a number by asking a chain of yes/no questions.

It grows like the classification tree, but each leaf predicts the mean of the
training values that end there. A good question is one that leaves the values
on each side close to their own mean, so a split is scored by the squared
error that remains:

    sum over both sides of (value - mean of its side) ** 2

The squared error of a group can be computed from two running totals,
the sum of the values and the sum of their squares:

    squared error = sum(y ** 2) - sum(y) ** 2 / count

so sorting a column once gives the score of every split on it in one go.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Leaf:
    value: float


@dataclass
class Split:
    feature: int
    threshold: float
    left: "Split | Leaf"
    right: "Split | Leaf"


class DecisionTreeRegressor:
    """min_samples_leaf stops splits that would leave a side with fewer rows.
    A leaf built from one or two rows mostly repeats their noise.
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be 1 or more")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y need the same number of rows, and at least one")
        self.root_ = self._grow(X, y, depth=0)
        return self

    def _grow(self, X, y, depth):
        leaf = Leaf(float(y.mean()))
        if (
            depth == self.max_depth
            or len(y) < self.min_samples_split
            or len(y) < 2 * self.min_samples_leaf
            or np.all(y == y[0])
        ):
            return leaf
        split = self._best_split(X, y)
        if split is None:
            return leaf
        feature, threshold = split
        left = X[:, feature] <= threshold
        return Split(
            feature,
            threshold,
            self._grow(X[left], y[left], depth + 1),
            self._grow(X[~left], y[~left], depth + 1),
        )

    def _best_split(self, X, y):
        n = len(y)
        y = y - y.mean()  # centring keeps the running totals small and exact
        n_left = np.arange(1, n)
        # A split after position i leaves i + 1 rows on the left.
        big_enough = (n_left >= self.min_samples_leaf) & (n - n_left >= self.min_samples_leaf)
        best, best_score = None, np.inf
        for feature in range(X.shape[1]):
            order = X[:, feature].argsort()
            values, ys = X[order, feature], y[order]
            possible = (values[1:] > values[:-1]) & big_enough
            if not possible.any():
                continue
            sums = ys.cumsum()[:-1]
            squares = (ys**2).cumsum()[:-1]
            total, total_squares = sums[-1] + ys[-1], squares[-1] + ys[-1] ** 2
            left_error = squares - sums**2 / n_left
            right_error = (total_squares - squares) - (total - sums) ** 2 / (n - n_left)
            score = left_error + right_error
            score[~possible] = np.inf
            i = score.argmin()
            if score[i] < best_score:
                low, high = values[i], values[i + 1]
                middle = low + (high - low) / 2
                # Rounding may push the middle up to the higher value.
                best = feature, float(middle if middle < high else low)
                best_score = score[i]
        return best

    def predict(self, X):
        return np.array([self._walk(row) for row in np.asarray(X, dtype=float)])

    def _walk(self, row):
        node = self.root_
        while isinstance(node, Split):
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.value

    def depth(self):
        def below(node):
            return 0 if isinstance(node, Leaf) else 1 + max(below(node.left), below(node.right))

        return below(self.root_)

    def n_leaves(self):
        def count(node):
            return 1 if isinstance(node, Leaf) else count(node.left) + count(node.right)

        return count(self.root_)
