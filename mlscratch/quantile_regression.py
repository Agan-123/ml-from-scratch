"""Quantile regression: predict a range instead of one number.

"The trip takes 30 minutes" is less useful than "nine trips in ten take less than
45 minutes". The second is a quantile: 45 is the 0.9 quantile of the trip time.
Two of them make a range. Between the 0.05 and the 0.95 quantile lie nine values
in ten.

Linear regression predicts the mean, because it charges the square of every error.
Charge in another way, and you get another answer. The pinball loss charges errors
in a straight line, but with a different price on each side. With r = y - prediction:

    loss = q * r          if the prediction was too low   (r > 0)
           (q - 1) * r    if the prediction was too high  (r < 0)

For q = 0.9, one unit too low costs 0.9 and one unit too high only 0.1. So the line
moves up, until 9 rows in 10 lie below it. There the two prices balance. With
q = 0.5 both sides cost the same, and the line goes through the median. A few wild
values hardly move it, because only their side counts, and not how far away they are.

The loss has a corner at 0, so there is no formula for the best line. But the loss
can be written as |r| / 2 + (q - 1/2) * r, and there is a formula if |r| is replaced
by a parabola. Around the present error r0, the parabola

    r ** 2 / (2 * |r0|) + |r0| / 2

touches |r| at r0 and lies above it everywhere else. So going to the lowest point of
the sum of the parabolas can never make the true loss worse. Do that, draw new
parabolas, and repeat. Every round is a least squares problem in which row i has the
weight 1 / |r0[i]|. This is called iteratively reweighted least squares.

Two lines fitted on their own can cross, mostly where there are few rows. There the
"low" quantile is above the "high" one, which makes no sense.
"""

import numpy as np


def pinball_loss(y_true, y_pred, q):
    """The mean price of the errors, for the quantile q."""
    r = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(q * r, (q - 1) * r)))


class QuantileRegression:
    """A straight line (or plane) with a share q of the rows below it."""

    def __init__(self, q=0.5, max_steps=500, tol=1e-10):
        if not 0 < q < 1:
            raise ValueError("q must be between 0 and 1")
        self.q = q
        self.max_steps = max_steps
        self.tol = tol

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        with_ones = np.column_stack([np.ones(len(X)), X])
        solution = np.linalg.lstsq(with_ones, y, rcond=None)[0]  # start from the mean
        # A row exactly on the line would get an endless weight. This keeps it finite.
        smallest = 1e-7 * (np.abs(y - y.mean()).mean() or 1.0)
        self.losses_ = [pinball_loss(y, with_ones @ solution, self.q)]
        for _ in range(self.max_steps):
            weights = 1 / np.maximum(np.abs(y - with_ones @ solution), smallest)
            # The lowest point of the parabolas, found by setting the slope to zero.
            left = with_ones.T @ (weights[:, None] * with_ones)
            right = with_ones.T @ (weights * y + 2 * self.q - 1)
            solution = np.linalg.lstsq(left, right, rcond=None)[0]
            self.losses_.append(pinball_loss(y, with_ones @ solution, self.q))
            if self.losses_[-2] - self.losses_[-1] <= self.tol * self.losses_[0]:
                break
        self.intercept_, self.coef_ = float(solution[0]), solution[1:]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
