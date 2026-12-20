"""Linear regression, solved in two ways.

The model is y = X @ w + b. "exact" solves the least squares problem directly.
"gradient" walks downhill on the mean squared error, the idea that also trains
neural networks.
"""

import numpy as np


class LinearRegression:
    def __init__(self, method="exact", learning_rate=0.1, steps=1000):
        if method not in ("exact", "gradient"):
            raise ValueError("method must be 'exact' or 'gradient'")
        self.method = method
        self.learning_rate = learning_rate
        self.steps = steps

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if self.method == "exact":
            # A column of ones lets the intercept be learned like any weight.
            with_ones = np.column_stack([np.ones(len(X)), X])
            solution = np.linalg.lstsq(with_ones, y, rcond=None)[0]
            self.intercept_, self.coef_ = solution[0], solution[1:]
            return self

        self.coef_, self.intercept_ = np.zeros(X.shape[1]), 0.0
        self.losses_ = []
        for _ in range(self.steps):
            error = self.predict(X) - y
            self.losses_.append(np.mean(error**2))
            self.coef_ -= self.learning_rate * 2 * X.T @ error / len(X)
            self.intercept_ -= self.learning_rate * 2 * error.mean()
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
