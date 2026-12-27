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

With more than two classes, every class gets its own score, and softmax turns
the scores of a row into probabilities that add up to 1. Each round then grows
one tree per class, fitted to (1 if the row has this class, else 0) - p for
that class. The leaves get the same Newton step, times (classes - 1) / classes.
That factor is there because the scores are not free: adding the same number
to all of them changes no probability. So 100 rounds with 10 classes are 1000
trees.
"""

import numpy as np

from mlscratch.regression_tree import DecisionTreeRegressor, Split
from mlscratch.softmax_regression import softmax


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


def _probabilities(scores):
    """One column of scores holds log odds, for two classes. More columns go through softmax."""
    if scores.shape[1] > 1:
        return softmax(scores)
    p = _sigmoid(scores)
    return np.hstack([1 - p, p])


class GradientBoostingClassifier:
    """For two or more classes. n_trees counts rounds: with more than two
    classes, every round grows one tree per class.

    trees_ holds one list of trees per round. For two classes there is one
    score per row, the log odds of classes_[1]. For more, there is one score
    per class.
    """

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
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("GradientBoostingClassifier needs at least two classes")
        rng = np.random.default_rng(self.seed)
        n_rows = len(X)
        n_used = max(1, round(self.subsample * n_rows))

        target = np.eye(n_classes)[codes]
        shares = target.mean(axis=0)
        if n_classes == 2:
            self.start_ = np.log(shares[1:] / shares[:1])
            target, factor = target[:, 1:], 1.0
        else:
            self.start_, factor = np.log(shares), (n_classes - 1) / n_classes
        n_scores = target.shape[1]

        scores = np.tile(self.start_, (n_rows, 1))
        self.trees_ = []
        self.train_losses_ = []
        for _ in range(self.n_trees):
            # All trees of a round see the same probabilities, from before the round.
            p = _probabilities(scores)[:, -n_scores:]
            residual = target - p
            rows = rng.permutation(n_rows)[:n_used] if n_used < n_rows else np.arange(n_rows)
            trees = [self._grow(X[rows], residual[rows, k], p[rows, k], factor) for k in range(n_scores)]
            scores += self.learning_rate * np.column_stack([tree.predict(X) for tree in trees])
            self.trees_.append(trees)
            p_true = _probabilities(scores)[np.arange(n_rows), codes]
            self.train_losses_.append(float(-np.mean(np.log(np.maximum(p_true, 1e-15)))))
        return self

    def _grow(self, X, residual, p, factor):
        """A tree fitted to the residuals, with a Newton step in every leaf."""
        tree = DecisionTreeRegressor(
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
        ).fit(X, residual)
        leaves = [_leaf(tree, row) for row in X]
        totals = {}
        for leaf, r, curve in zip(leaves, residual, p * (1 - p)):
            top, bottom = totals.get(id(leaf), (0.0, 0.0))
            totals[id(leaf)] = top + r, bottom + curve
        for leaf in leaves:
            top, bottom = totals[id(leaf)]
            leaf.value = float(factor * top / bottom) if bottom > 1e-150 else 0.0
        return tree

    def _staged_scores(self, X):
        """The scores at the start, after 1 round, after 2 rounds, and so on."""
        X = np.asarray(X, dtype=float)
        scores = np.tile(self.start_, (len(X), 1))
        yield scores
        for trees in self.trees_:
            scores = scores + self.learning_rate * np.column_stack([tree.predict(X) for tree in trees])
            yield scores

    def staged_log_odds(self, X):
        """Yield the scores after 1 round, after 2 rounds, and so on: one log
        odds per row for two classes, and one column per class for more."""
        stages = self._staged_scores(X)
        next(stages)
        for scores in stages:
            yield scores[:, 0] if scores.shape[1] == 1 else scores

    def decision_function(self, X):
        for scores in self._staged_scores(X):
            pass
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict_proba(self, X):
        for scores in self._staged_scores(X):
            pass
        return _probabilities(scores)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
