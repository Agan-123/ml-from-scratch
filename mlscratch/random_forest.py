"""Random forest: many different decision trees vote.

One deep tree remembers its training data, noise included, so it changes a lot
when the data changes a little. Averaging many trees cancels much of that out,
but only if the trees make different mistakes. Two kinds of randomness make
them different:

1. Each tree trains on a bootstrap sample: as many rows as the data has,
   drawn at random with replacement. Some rows appear twice, and about a third
   are left out.
2. Each split looks at only a few random columns (max_features), so one strong
   column cannot decide the top of every tree.

The rows a tree never saw are a free test set for that tree. Letting each row
be voted on only by those trees gives the out-of-bag score, an estimate of the
test accuracy that needs no separate test set.
"""

import numpy as np

from mlscratch.decision_tree import DecisionTreeClassifier


class RandomForestClassifier:
    """max_features may be a number, "sqrt" (the square root of the number of
    columns, a common choice) or None (every column, so only the rows differ).
    """

    def __init__(self, n_trees=100, max_depth=None, max_features="sqrt", bootstrap=True, seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        n_rows, n_cols = X.shape
        self.classes_, codes = np.unique(y, return_inverse=True)
        max_features = self.max_features
        if max_features == "sqrt":
            max_features = max(1, int(np.sqrt(n_cols)))

        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        # Votes for each row and class, from the trees that did not see the row.
        oob_votes = np.zeros((n_rows, len(self.classes_)))
        for _ in range(self.n_trees):
            rows = rng.integers(n_rows, size=n_rows) if self.bootstrap else np.arange(n_rows)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=max_features,
                seed=int(rng.integers(2**32)),
            )
            # Trees learn the class numbers, so that a tree whose sample
            # misses a class still votes in the same columns as the others.
            self.trees_.append(tree.fit(X[rows], codes[rows]))
            unseen = np.setdiff1d(np.arange(n_rows), rows)
            if len(unseen):
                oob_votes[unseen, tree.predict(X[unseen])] += 1

        voted = oob_votes.sum(axis=1) > 0
        self.oob_score_ = (
            float(np.mean(oob_votes[voted].argmax(axis=1) == codes[voted])) if voted.any() else None
        )
        return self

    def predict_proba(self, X):
        """The share of trees voting for each class, in the order of classes_."""
        votes = np.array([tree.predict(X) for tree in self.trees_])
        counts = np.stack([(votes == c).sum(axis=0) for c in range(len(self.classes_))], axis=1)
        return counts / len(self.trees_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
