"""Gradient boosting: small trees, each one fixing what the others got wrong.

A random forest grows deep trees side by side and averages them. Boosting
grows shallow trees one after another:

1. Start by predicting the mean of y for every row.
2. Work out the residuals: y minus the current prediction.
3. Fit a small regression tree to the residuals.
4. Add a small part of that tree (learning_rate) to the prediction.
5. Go back to step 2.

For squared error, the residuals are the negative gradient of the loss with
respect to the prediction, so each tree is a step of gradient descent, taken
in the space of functions instead of weights. That is where the name comes
from.

A small learning_rate needs more trees but usually generalises better,
because no single tree is trusted too much. subsample < 1 trains each tree on
a random part of the rows, which adds a little randomness that also helps.
Too many trees will in the end fit the noise: staged_predict shows the
predictions after each tree, so you can watch where the test error stops
falling.
"""

import numpy as np

from mlscratch.regression_tree import DecisionTreeRegressor


class GradientBoostingRegressor:
    def __init__(
        self, n_trees=100, learning_rate=0.1, max_depth=3, min_samples_leaf=1, subsample=1.0, seed=0
    ):
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be above 0 and at most 1")
        if not 0 < subsample <= 1:
            raise ValueError("subsample must be above 0 and at most 1")
        self.n_trees = n_trees
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        n_rows = len(y)
        n_used = max(1, round(self.subsample * n_rows))

        self.start_ = float(y.mean())
        prediction = np.full(n_rows, self.start_)
        self.trees_ = []
        self.train_errors_ = []
        for _ in range(self.n_trees):
            residual = y - prediction
            rows = rng.permutation(n_rows)[:n_used] if n_used < n_rows else np.arange(n_rows)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            ).fit(X[rows], residual[rows])
            prediction += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            self.train_errors_.append(float(np.mean((y - prediction) ** 2)))
        return self

    def staged_predict(self, X):
        """Yield the predictions after 1 tree, after 2 trees, and so on."""
        X = np.asarray(X, dtype=float)
        prediction = np.full(len(X), self.start_)
        for tree in self.trees_:
            prediction = prediction + self.learning_rate * tree.predict(X)
            yield prediction

    def predict(self, X):
        prediction = np.full(len(X), self.start_)
        for prediction in self.staged_predict(X):
            pass
        return prediction
