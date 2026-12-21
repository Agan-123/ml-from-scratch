"""Linear support vector machine: the straight line with the widest margin.

Many lines can separate two classes. A support vector machine picks the one
that stays furthest from the nearest points of both classes, because a line
that only just squeezes past them is likely to be wrong on new data.

With the labels written as t = -1 or +1 and the score s = X @ w + b, the model
wants t * s >= 1 for every row: the right side of the line, and at least a
margin away from it. The hinge loss charges nothing for rows that manage
this, and grows in a straight line for the others:

    hinge = max(0, 1 - t * s)

The model minimises

    mean of the hinge losses + (l2 / 2) * |w| ** 2

The second part keeps w small, and a small w means a wide margin, because the
margin lines s = -1 and s = +1 are 2 / |w| apart. A bigger l2 asks for a wider
margin and lets more rows break it.

Rows with t * s > 1 add nothing to the loss and nothing to the gradient, so
moving or removing them does not change the answer. Only the rows on or
inside the margin, the support vectors, decide where the line goes.

The hinge has a corner at 1, so there is no exact gradient there. Subgradient
descent uses the gradient from one side, with steps that shrink over time,
and remembers the best weights it has seen, since a single step can make
things a little worse.
"""

import numpy as np


class LinearSVM:
    """For two classes, labelled 0 and 1. Scale the columns first."""

    def __init__(self, l2=0.01, learning_rate=1.0, steps=5000):
        if l2 <= 0:
            raise ValueError("l2 must be above 0")
        self.l2 = l2
        self.learning_rate = learning_rate
        self.steps = steps

    def objective(self, X, y, coef=None, intercept=None):
        """The value the model minimises, for its own or for given weights."""
        coef = self.coef_ if coef is None else coef
        intercept = self.intercept_ if intercept is None else intercept
        t = 2 * np.asarray(y, dtype=float) - 1
        scores = np.asarray(X, dtype=float) @ coef + intercept
        return float(np.maximum(0, 1 - t * scores).mean() + self.l2 / 2 * coef @ coef)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be 0 or 1")
        t = 2 * y - 1
        w, b = np.zeros(X.shape[1]), 0.0
        best = (np.inf, w, b)
        for step in range(1, self.steps + 1):
            inside = t * (X @ w + b) < 1  # rows that break the margin
            grad_w = self.l2 * w - (t[inside] @ X[inside]) / len(X)
            grad_b = -t[inside].sum() / len(X)
            size = self.learning_rate / np.sqrt(step)
            w, b = w - size * grad_w, b - size * grad_b
            value = self.objective(X, y, w, b)
            if value < best[0]:
                best = (value, w, b)
        _, self.coef_, self.intercept_ = best
        self.intercept_ = float(self.intercept_)
        return self

    def decision_function(self, X):
        """Signed score: above 0 means class 1. The margin lines are at -1 and +1."""
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)

    def support_vectors(self, X, y, tol=1e-3):
        """Indices of the rows on or inside the margin."""
        t = 2 * np.asarray(y, dtype=float) - 1
        return np.flatnonzero(t * self.decision_function(X) <= 1 + tol)
