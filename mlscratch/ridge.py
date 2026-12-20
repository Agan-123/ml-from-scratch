"""Ridge regression: linear regression with a penalty on large weights.

Plain least squares can give huge weights when columns are nearly copies of
each other, because many weight combinations then fit almost equally well.
Ridge adds alpha * (sum of squared weights) to the error, so it prefers the
smallest weights that still fit. A larger alpha means smaller weights.

The intercept is not penalised: moving every y up by 10 should move the
intercept up by 10, nothing else.
"""

import numpy as np


class Ridge:
    def __init__(self, alpha=1.0):
        if alpha < 0:
            raise ValueError("alpha must be 0 or more")
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        # Centring every column and y removes the intercept from the problem.
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        # Setting the gradient of |Xc w - yc|^2 + alpha |w|^2 to zero gives
        # (Xc^T Xc + alpha I) w = Xc^T yc. The alpha I part also keeps this
        # system solvable when columns are copies of each other.
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        # lstsq, not solve, so that alpha = 0 still works for repeated columns.
        self.coef_ = np.linalg.lstsq(A, Xc.T @ yc, rcond=None)[0]
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
