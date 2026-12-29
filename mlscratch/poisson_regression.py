"""Poisson regression: predict counts, which are never below zero.

How many people will come into the shop in the next hour? Linear regression can answer
-3. It also treats every error alike. But if 2 people are expected, 8 is a big surprise,
and if 200 are expected, 206 is none.

The Poisson distribution describes how often something happens, if each time is
independent of the others. It has one number, the mean, and its variance is equal to
that mean: large counts are more spread out. Poisson regression says that every row has
a mean of its own:

    mean = exp(intercept + weights . x)

exp makes sure that it is above zero. It also changes what a weight says. One step in a
column does not add something to the count, but multiplies it: a weight of 0.7 means
exp(0.7) = 2 times as many.

The loss is minus the log probability of the counts that were seen. Leaving out the
part that does not depend on the weights, and taking the mean over the rows:

    loss = mean(mean_i - y_i * log(mean_i)) + l2 / 2 * sum(weights ** 2)

Its gradient is X.T @ (mean - y) / n, just as in linear and logistic regression.
The loss is a bowl, so we can use Newton's method: look at the slope and at how fast the
slope changes, and jump to where a parabola of that shape would be lowest. That takes a
handful of steps instead of thousands. Far from the answer, exp can make a jump much too
long, so a jump that does not lower the loss is cut in half until it does.

Real counts are often more spread out than Poisson says, for example when people come
in groups. The predicted means are still fine then, but do not trust the model to say
how unusual a count is.
"""

import numpy as np


def poisson_deviance(y_true, mean):
    """How badly the means fit the counts: 0 is perfect. The usual score for counts,
    as r2_score is for other numbers. Where y is 0, y * log(y / mean) counts as 0."""
    y, mean = np.asarray(y_true, dtype=float), np.asarray(mean, dtype=float)
    logs = np.log(np.where(y > 0, y, 1) / np.where(y > 0, mean, 1))
    return float(2 * np.mean(y * logs - y + mean))


class PoissonRegression:
    def __init__(self, l2=0.0, max_steps=100, tol=1e-14):
        if l2 < 0:
            raise ValueError("l2 must be 0 or more")
        self.l2 = l2
        self.max_steps = max_steps
        self.tol = tol

    def _loss(self, with_ones, y, solution):
        scores = with_ones @ solution
        with np.errstate(over="ignore"):  # a jump that is far too long gives inf, and is cut
            return np.mean(np.exp(scores) - y * scores) + self.l2 / 2 * np.sum(solution[1:] ** 2)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if (y < 0).any() or not (y > 0).any():
            raise ValueError("counts must be 0 or more, and not all 0")
        with_ones = np.column_stack([np.ones(len(X)), X])
        penalty = np.full(with_ones.shape[1], self.l2)
        penalty[0] = 0  # the intercept is free
        solution = np.zeros(with_ones.shape[1])
        solution[0] = np.log(y.mean())  # start with the same mean for every row
        self.losses_ = [self._loss(with_ones, y, solution)]
        for _ in range(self.max_steps):
            mean = np.exp(with_ones @ solution)
            slope = with_ones.T @ (mean - y) / len(y) + penalty * solution
            bend = with_ones.T @ (mean[:, None] * with_ones) / len(y) + np.diag(penalty)
            jump = np.linalg.lstsq(bend, slope, rcond=None)[0]
            # slope . jump is about twice what is still to be gained.
            if slope @ jump <= self.tol:
                break
            size = 1.0
            while size > 1e-10 and not self._loss(with_ones, y, solution - size * jump) < self.losses_[-1]:
                size /= 2
            if size <= 1e-10:
                break  # nothing lower can be found: this is as exact as the computer gets
            solution = solution - size * jump
            self.losses_.append(self._loss(with_ones, y, solution))
        self.intercept_, self.coef_ = float(solution[0]), solution[1:]
        return self

    def predict(self, X):
        """The expected count of every row, which need not be a whole number."""
        return np.exp(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)
