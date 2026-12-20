"""Logistic regression: a straight-line model that outputs a probability."""

import numpy as np


def sigmoid(z):
    """Squash any number into 0..1. Clipping stops exp() from overflowing."""
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    """For two classes, labelled 0 and 1. Scale the columns first.

    l2 pulls the weights towards zero, which helps against overfitting.
    """

    def __init__(self, learning_rate=0.5, steps=2000, l2=0.0):
        self.learning_rate = learning_rate
        self.steps = steps
        self.l2 = l2

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be 0 or 1")
        self.coef_, self.intercept_ = np.zeros(X.shape[1]), 0.0
        for _ in range(self.steps):
            # For the log loss, the gradient is simply (probability - label).
            error = self.predict_proba(X) - y
            self.coef_ -= self.learning_rate * (X.T @ error / len(X) + self.l2 * self.coef_)
            self.intercept_ -= self.learning_rate * error.mean()
        return self

    def predict_proba(self, X):
        """The probability of class 1 for each row."""
        return sigmoid(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
