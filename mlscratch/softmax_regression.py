"""Softmax regression: logistic regression for any number of classes.

Each class gets its own weights and so its own score for a row. Softmax turns
the scores into probabilities: raise e to each score, then divide by the total,
so that the probabilities are positive and add up to 1. A higher score always
means a higher probability.

Training walks downhill on the cross-entropy loss, the average of
-log(probability given to the true class). As for logistic regression, the
gradient is simply (probabilities - true answer as one-hot rows).
"""

import numpy as np


def softmax(scores):
    """Turn each row of scores into probabilities.

    Subtracting the largest score from a row does not change the result, but
    stops exp() from overflowing when a score is huge.
    """
    scores = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=1, keepdims=True)


class SoftmaxRegression:
    """Classify into two or more classes, with any labels. Scale the columns first.

    l2 pulls the weights towards zero, which helps against overfitting.
    """

    def __init__(self, learning_rate=0.5, steps=2000, l2=0.0):
        self.learning_rate = learning_rate
        self.steps = steps
        self.l2 = l2

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, codes = np.unique(y, return_inverse=True)
        onehot = np.eye(len(self.classes_))[codes]
        # One column of weights per class.
        self.coef_ = np.zeros((X.shape[1], len(self.classes_)))
        self.intercept_ = np.zeros(len(self.classes_))
        self.losses_ = []
        for _ in range(self.steps):
            proba = self.predict_proba(X)
            true_proba = proba[np.arange(len(X)), codes]
            penalty = self.l2 / 2 * np.sum(self.coef_**2)
            self.losses_.append(-np.mean(np.log(true_proba)) + penalty)
            error = proba - onehot
            self.coef_ -= self.learning_rate * (X.T @ error / len(X) + self.l2 * self.coef_)
            self.intercept_ -= self.learning_rate * error.mean(axis=0)
        return self

    def predict_proba(self, X):
        """One row per example, one column per class in self.classes_."""
        return softmax(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
