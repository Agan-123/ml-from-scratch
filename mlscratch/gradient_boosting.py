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

GradientBoostingClassifier does the same for two classes. The trees no longer
add up to the answer itself but to its log odds, log(p / (1 - p)), which can
be any number, and the sigmoid turns the total into a probability:

1. Start at the log odds of the share of positive rows.
2. The residuals are y - p, with y as 0 or 1. They are again the negative
   gradient, now of the log loss.
3. Fit a small regression tree to them.
4. The tree's leaves hold mean residuals, which are probabilities, not log
   odds. So each leaf is changed to one Newton step instead:
   sum(y - p) / sum(p * (1 - p)) over its rows. Where p is near 0 or 1, the
   log loss curves sharply, and the step is larger.
5. Add learning_rate times the tree to the log odds, and go back to step 2.
"""

import numpy as np

from mlscratch.regression_tree import DecisionTreeRegressor, Split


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


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _leaf(tree, row):
    node = tree.root_
    while isinstance(node, Split):
        node = node.left if row[node.feature] <= node.threshold else node.right
    return node


class GradientBoostingClassifier:
    """For exactly two classes. classes_[1] is the positive one."""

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
        X = np.asarray(X, dtype=float)
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("GradientBoostingClassifier needs exactly two classes")
        y = codes.astype(float)
        rng = np.random.default_rng(self.seed)
        n_rows = len(y)
        n_used = max(1, round(self.subsample * n_rows))

        share = y.mean()
        self.start_ = float(np.log(share / (1 - share)))
        log_odds = np.full(n_rows, self.start_)
        self.trees_ = []
        self.train_losses_ = []
        for _ in range(self.n_trees):
            p = _sigmoid(log_odds)
            residual = y - p
            rows = rng.permutation(n_rows)[:n_used] if n_used < n_rows else np.arange(n_rows)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            ).fit(X[rows], residual[rows])

            # The Newton step for each leaf, from the rows the tree was fitted on.
            leaves = [_leaf(tree, X[i]) for i in rows]
            totals = {}
            for leaf, i in zip(leaves, rows):
                top, bottom = totals.get(id(leaf), (0.0, 0.0))
                totals[id(leaf)] = top + residual[i], bottom + p[i] * (1 - p[i])
            for leaf in leaves:
                top, bottom = totals[id(leaf)]
                leaf.value = top / bottom if bottom > 1e-150 else 0.0

            log_odds += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            p = np.clip(_sigmoid(log_odds), 1e-15, 1 - 1e-15)
            self.train_losses_.append(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))
        return self

    def staged_log_odds(self, X):
        """Yield the log odds after 1 tree, after 2 trees, and so on."""
        X = np.asarray(X, dtype=float)
        log_odds = np.full(len(X), self.start_)
        for tree in self.trees_:
            log_odds = log_odds + self.learning_rate * tree.predict(X)
            yield log_odds

    def decision_function(self, X):
        log_odds = np.full(len(X), self.start_)
        for log_odds in self.staged_log_odds(X):
            pass
        return log_odds

    def predict_proba(self, X):
        p = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
