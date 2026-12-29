"""Huber regression: a straight line that a few wild values cannot pull away.

Linear regression charges the square of every error. One row that is 100 times further
off than the others then costs as much as 10000 of them, so the line bends towards it.
A typing mistake in one row can ruin the answer for all.

Median regression (quantile_regression.py with q = 0.5) charges the plain size of the
error, and hardly notices wild values. But when the errors are well behaved, it is less
exact than linear regression, because it does not use how far away the rows are.

Huber's loss from 1964 takes the best of both. With z = error / spread:

    z ** 2                                   for small errors, |z| <= limit
    2 * limit * |z| - limit ** 2             for large ones

It is a parabola in the middle that goes on as a straight line, with no corner where the
two meet. With limit = 1.35 it is still 95 % as exact as linear regression if the errors
follow a bell curve.

To find the line, note that a large error is charged like a square with a smaller weight.
So give every row the weight

    1 for small errors, limit / |z| for large ones

solve the weighted least squares problem, work out new weights from the new errors, and
repeat. This is iteratively reweighted least squares again, as in quantile regression.

What is the spread? The standard deviation will not do, since wild values make it huge,
and then nothing looks wild any more. So cut every z ** 2 off at limit ** 2, and look for
the spread for which these numbers have the mean 1. Both are updated in every round.

One warning: this helps against a wild y, and not against a wild X. A row with an extreme
X has a long lever. It can pull the line so close that its own error looks small.
"""

import numpy as np


class HuberRegression:
    """limit says from how many spreads on an error counts as large."""

    def __init__(self, limit=1.35, max_steps=1000, tol=1e-10):
        if limit <= 1:
            # The mean of min(z ** 2, limit ** 2) could then never reach 1.
            raise ValueError("limit must be above 1")
        self.limit = limit
        self.max_steps = max_steps
        self.tol = tol

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        with_ones = np.column_stack([np.ones(len(X)), X])
        solution = np.linalg.lstsq(with_ones, y, rcond=None)[0]  # start from the mean
        errors = y - with_ones @ solution
        spread = np.sqrt(np.mean(errors**2))
        smallest = 1e-9 * (np.abs(y - y.mean()).mean() or 1.0)  # for rows exactly on a line
        for _ in range(self.max_steps):
            spread = max(spread, smallest)
            z = np.abs(errors) / spread
            root = np.sqrt(self.limit / np.maximum(z, self.limit))  # of the weights
            new = np.linalg.lstsq(root[:, None] * with_ones, root * y, rcond=None)[0]
            errors = y - with_ones @ new
            new_spread = spread * np.sqrt(np.mean(np.minimum(np.abs(errors) / spread, self.limit) ** 2))
            moved = np.abs(with_ones @ (new - solution)).max() + abs(new_spread - spread)
            solution, spread = new, new_spread
            if moved <= self.tol * max(spread, smallest):
                break
        self.intercept_, self.coef_ = float(solution[0]), solution[1:]
        self.spread_ = float(max(spread, smallest))
        self.wild_ = np.abs(errors) > self.limit * self.spread_  # the rows with a smaller weight
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
