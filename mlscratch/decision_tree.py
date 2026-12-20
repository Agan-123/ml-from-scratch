"""Decision tree: keep asking the yes/no question that separates classes best."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    label: int
    feature: int | None = None  # None means this is a leaf
    threshold: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None


def gini(counts):
    """0 when a group holds one class only; higher when classes are mixed."""
    share = counts / counts.sum(axis=-1, keepdims=True)
    return 1 - (share**2).sum(axis=-1)


class DecisionTreeClassifier:
    """max_features=None tries every column at every split. A number makes
    each split look at only that many columns, picked at random using seed.
    That makes the tree worse by itself, but it is what a random forest needs.
    """

    def __init__(self, max_depth=None, min_samples_split=2, max_features=None, seed=0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self._rng = np.random.default_rng(self.seed)
        self.classes_, codes = np.unique(y, return_inverse=True)
        self.root_ = self._grow(X, np.eye(len(self.classes_))[codes], depth=0)
        return self

    def _grow(self, X, onehot, depth):
        counts = onehot.sum(axis=0)
        node = Node(label=int(counts.argmax()))
        if (
            depth == self.max_depth
            or len(X) < self.min_samples_split
            or counts.max() == len(X)
        ):
            return node
        split = self._best_split(X, onehot)
        if split is None:
            return node
        node.feature, node.threshold = split
        left = X[:, node.feature] <= node.threshold
        node.left = self._grow(X[left], onehot[left], depth + 1)
        node.right = self._grow(X[~left], onehot[~left], depth + 1)
        return node

    def _best_split(self, X, onehot):
        best, best_score = None, np.inf
        n_left = np.arange(1, len(X))
        features = range(X.shape[1])
        if self.max_features is not None:
            features = self._rng.permutation(X.shape[1])
        looked_at = 0
        for feature in features:
            if looked_at == self.max_features:
                break
            order = X[:, feature].argsort()
            values = X[order, feature]
            possible = values[1:] > values[:-1]  # can't split between equal values
            if not possible.any():
                continue  # a column that can't split doesn't count as looked at
            looked_at += 1
            # Running totals give the class counts of every split in one go.
            left = onehot[order].cumsum(axis=0)
            right = left[-1] - left
            score = (
                n_left * gini(left[:-1]) + (len(X) - n_left) * gini(right[:-1])
            ) / len(X)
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
        return self.classes_[[self._walk(row) for row in np.asarray(X, dtype=float)]]

    def _walk(self, row):
        node = self.root_
        while node.feature is not None:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.label

    def depth(self):
        def below(node):
            return 0 if node.feature is None else 1 + max(below(node.left), below(node.right))

        return below(self.root_)
