"""Isolation forest: odd points are easy to cut off from the rest.

Play this game with some data: pick a random column, pick a random threshold
between its smallest and largest value, and split the rows there. Go on with
each side until every row is alone. A row deep in the crowd needs many cuts,
because each cut leaves it with many neighbours. A row far from the others is
often alone after two or three.

An isolation forest plays the game many times, each time building one random
tree, and measures how many cuts each row needs on average. No labels are
needed, and nothing is learned about what "normal" looks like: being quick to
isolate is all that counts.

Each tree sees only a small random sample of the rows, 256 by default. That is
fast, and it helps: in a small sample, odd points that sit close together are
less likely to hide each other.

Trees stop at depth log2(sample size), since only short paths are of
interest. A leaf that still holds n rows would have needed about c(n) more
cuts, so that number is added. c(n) is the average path in a random tree:

    c(n) = 2 * (1 + 1/2 + ... + 1/(n - 1)) - 2 * (n - 1) / n

The score turns the average path of a row into a number between 0 and 1:

    score = 2 ** (-average path / c(sample size))

A score near 1 means very odd. An average path of exactly c gives 0.5, and
rows inside the crowd score below that.
"""

from dataclasses import dataclass

import numpy as np


def average_path(n):
    """c(n): the average number of random cuts that isolate one of n rows."""
    if n <= 1:
        return 0.0
    return float(2 * np.sum(1 / np.arange(1, n)) - 2 * (n - 1) / n)


@dataclass
class Leaf:
    extra: float  # cuts that the rows left here would still have needed


@dataclass
class Split:
    feature: int
    threshold: float
    left: "Split | Leaf"
    right: "Split | Leaf"


class IsolationForest:
    """share_odd is the share of training rows that predict should flag.

    It only sets the threshold. The scores do not depend on it.
    """

    def __init__(self, n_trees=100, sample_size=256, share_odd=0.1, seed=0):
        if n_trees < 1 or sample_size < 2:
            raise ValueError("n_trees must be at least 1 and sample_size at least 2")
        if not 0 < share_odd <= 0.5:
            raise ValueError("share_odd must be above 0 and at most 0.5")
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.share_odd = share_odd
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if len(X) < 2:
            raise ValueError("at least 2 rows are needed")
        rng = np.random.default_rng(self.seed)
        size = min(self.sample_size, len(X))
        max_depth = int(np.ceil(np.log2(size)))
        self.typical_path_ = average_path(size)
        self.trees_ = [
            self._grow(X[rng.choice(len(X), size, replace=False)], max_depth, rng)
            for _ in range(self.n_trees)
        ]
        self.threshold_ = float(np.quantile(self.score(X), 1 - self.share_odd))
        return self

    def _grow(self, X, cuts_left, rng):
        low, high = X.min(axis=0), X.max(axis=0)
        usable = np.flatnonzero(high > low)  # a constant column cannot separate anything
        if cuts_left == 0 or len(usable) == 0:
            return Leaf(average_path(len(X)))
        feature = int(rng.choice(usable))
        threshold = float(rng.uniform(low[feature], high[feature]))
        left = X[:, feature] <= threshold
        if left.all():  # rounding put the threshold on the largest value
            return Leaf(average_path(len(X)))
        return Split(
            feature,
            threshold,
            self._grow(X[left], cuts_left - 1, rng),
            self._grow(X[~left], cuts_left - 1, rng),
        )

    def _add_paths(self, node, X, rows, depth, total):
        """Send all rows down the tree together and add each one's path to total."""
        if isinstance(node, Leaf):
            total[rows] += depth + node.extra
            return
        left = X[rows, node.feature] <= node.threshold
        self._add_paths(node.left, X, rows[left], depth + 1, total)
        self._add_paths(node.right, X, rows[~left], depth + 1, total)

    def score(self, X):
        """Between 0 and 1 for each row. Higher means odder."""
        X = np.asarray(X, dtype=float)
        total = np.zeros(len(X))
        for tree in self.trees_:
            self._add_paths(tree, X, np.arange(len(X)), 0, total)
        return 2 ** (-total / self.n_trees / self.typical_path_)

    def predict(self, X):
        """True for the rows that look odd."""
        return self.score(X) > self.threshold_
