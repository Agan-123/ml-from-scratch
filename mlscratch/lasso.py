"""Lasso regression: linear regression that switches useless columns off.

Lasso minimises

    (1 / (2 * rows)) * sum of squared errors + alpha * sum of |weights|

Ridge squares the weights, so a small weight costs almost nothing and is
rarely pushed all the way to zero. Lasso uses the absolute value, which keeps
pulling with the same force until a weight is exactly zero. So lasso also
picks which columns to use.

There is no formula for the answer, because |w| has a corner at zero. Instead,
coordinate descent improves one weight at a time while holding the others
fixed. For a single weight the best value can be written down exactly, and
going round all the weights again and again settles on the answer.
"""

import numpy as np


def soft_threshold(value, amount):
    """Move value towards zero by amount, but stop at zero."""
    return np.sign(value) * max(abs(value) - amount, 0.0)


class Lasso:
    def __init__(self, alpha=1.0, max_rounds=10_000, tol=1e-10):
        if alpha < 0:
            raise ValueError("alpha must be 0 or more")
        self.alpha = alpha
        self.max_rounds = max_rounds
        self.tol = tol

    def _best_weight(self, fit_j, size):
        """The best value of one weight while the others are held fixed."""
        return soft_threshold(fit_j, self.alpha) / size

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n_rows, n_cols = X.shape
        # Centring removes the intercept, which is not penalised.
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        sizes = (Xc**2).sum(axis=0) / n_rows

        w = np.zeros(n_cols)
        residual = yc.copy()  # always equal to yc - Xc @ w
        for self.rounds_ in range(1, self.max_rounds + 1):
            biggest_change = 0.0
            for j in range(n_cols):
                if sizes[j] == 0:  # a constant column cannot help
                    continue
                old = w[j]
                # How well column j matches what is left, if w[j] were 0.
                fit_j = Xc[:, j] @ (residual + Xc[:, j] * old) / n_rows
                w[j] = self._best_weight(fit_j, sizes[j])
                residual -= Xc[:, j] * (w[j] - old)
                biggest_change = max(biggest_change, abs(w[j] - old))
            if biggest_change < self.tol:
                break

        self.coef_ = w
        self.intercept_ = y_mean - x_mean @ w
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
