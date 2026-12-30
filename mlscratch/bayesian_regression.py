"""Bayesian linear regression: many lines that fit, instead of the single best one.

Linear regression gives you one line. With only a few noisy rows, many other lines fit
almost as well, and the one that you got was partly luck. Bayesian regression keeps all of
them, and says how believable each one is.

It starts with a belief from before any row is seen: the weights are probably not huge.
They follow a bell curve around 0, and weight_spread is its width. Then every row makes
the lines that pass near it more believable, and the others less. The belief after all
rows is again a bell curve, and there is a formula for it:

    cov  = inverse(X.T @ X / noise ** 2 + identity / weight_spread ** 2)
    mean = cov @ X.T @ y / noise ** 2

noise is the spread of y around the true line. The columns and y have their means taken
off first, and the intercept may be anything.

The mean is an old friend: it is exactly ridge regression with

    alpha = noise ** 2 / weight_spread ** 2

So ridge regression is what you get if you believe in small weights. What is new is cov,
which says how unsure the weights are. A prediction for a new row x is unsure for three
reasons, and their squares add up:

    noise ** 2          the new row has its own luck, which nobody can predict
    noise ** 2 / n      the height of the line is not known exactly
    x @ cov @ x         and neither is its slope: this grows far away from the data

Where do noise and weight_spread come from? Try all lines, each as often as it is believed
in before seeing the data, and ask how likely the y values are on average. The best
settings make this as large as possible. It punishes a small weight_spread, since then no
line fits, and also a large one, since then most lines are nonsense. So no rows have to be
kept aside, as cross-validation does. To find the best settings, count how many weights
the data really decides, instead of the belief from before:

    decided = sum(e / (e + alpha)),   e = the eigenvalues of X.T @ X

and repeat until nothing changes:

    weight_spread ** 2 = sum(mean ** 2) / decided
    noise ** 2         = sum(errors ** 2) / (n - 1 - decided)
"""

import numpy as np


class BayesianLinearRegression:
    """weight_spread and noise are found from the data if they are None.

    One weight_spread serves all columns, so scale the columns if their units differ.
    """

    def __init__(self, weight_spread=None, noise=None, max_steps=10_000, tol=1e-9):
        if any(value is not None and value <= 0 for value in (weight_spread, noise)):
            raise ValueError("weight_spread and noise must be above 0")
        self.weight_spread = weight_spread
        self.noise = noise
        self.max_steps = max_steps
        self.tol = tol

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.n_, self.mean_ = len(X), X.mean(axis=0)
        A, b = X - self.mean_, y - y.mean()
        # Along the eigenvectors every weight can be worked out by itself.
        sizes, directions = np.linalg.eigh(A.T @ A)
        sizes = np.maximum(sizes, 0)
        fit = directions.T @ A.T @ b

        # Lowest values, so that a perfect line or useless columns do not give a zero.
        y_spread = b.std() or 1.0
        least_noise = 1e-9 * y_spread
        least_width = 1e-6 * y_spread / (np.sqrt(sizes.max() / self.n_) or 1.0)
        width = self.weight_spread or max(y_spread / (np.sqrt(sizes.mean() / self.n_) or 1.0), least_width)
        noise = self.noise or y_spread
        for _ in range(self.max_steps):
            alpha = noise**2 / width**2
            weights = fit / (sizes + alpha)
            decided = np.sum(sizes / (sizes + alpha))
            new_width, new_noise = width, noise
            if self.weight_spread is None:
                new_width = max(np.sqrt(np.sum(weights**2) / max(decided, 1e-300)), least_width)
            if self.noise is None:
                errors = b - A @ (directions @ weights)
                new_noise = max(np.sqrt(np.sum(errors**2) / max(self.n_ - 1 - decided, 1e-9)), least_noise)
            moved = abs(new_width / width - 1) + abs(new_noise / noise - 1)
            width, noise = new_width, new_noise
            if moved <= self.tol:
                break

        self.weight_spread_, self.noise_ = float(width), float(noise)
        unsure = 1 / (sizes / noise**2 + 1 / width**2)
        self.coef_ = directions @ (unsure * fit / noise**2)
        self.cov_ = (directions * unsure) @ directions.T
        self._middle = float(y.mean())  # the height of the line at the mean row
        self.intercept_ = self._middle - float(self.mean_ @ self.coef_)
        return self

    def predict(self, X, return_spread=False):
        """The mean of all lines. With return_spread also how far a new y may be from it:
        about 95 % of them lie within 1.96 spreads."""
        X = np.asarray(X, dtype=float)
        guess = X @ self.coef_ + self.intercept_
        if not return_spread:
            return guess
        away = X - self.mean_
        slope = np.sum(away @ self.cov_ * away, axis=1)
        return guess, np.sqrt(self.noise_**2 * (1 + 1 / self.n_) + slope)

    def sample(self, n=1, seed=0):
        """n believable lines: their intercepts, and a row of weights for each."""
        rng = np.random.default_rng(seed)
        weights = rng.multivariate_normal(self.coef_, self.cov_, size=n)
        middles = rng.normal(self._middle, self.noise_ / np.sqrt(self.n_), size=n)
        return middles - weights @ self.mean_, weights
