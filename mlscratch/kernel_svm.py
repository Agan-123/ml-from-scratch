"""Kernel support vector machine: a widest margin that can bend.

The linear SVM in svm.py draws a straight line. If one class forms a ring
around the other, no straight line works. One way out is to add columns, such
as the distance from the middle, until a flat cut does separate the classes.
The kernel trick gets the effect of the extra columns without making them.

It works because the solution of an SVM can be written with the training rows
themselves. With labels t = -1 or +1,

    score(x) = sum over rows i of a[i] * t[i] * (x[i] . x) + b

where a[i] is 0 for every row that is not a support vector. The columns are
used only inside dot products. So replace the dot product with a kernel
K(x[i], x), a function that equals a dot product in some space with more
columns. The RBF kernel

    K(x, z) = exp(-gamma * |x - z| ** 2)

belongs to a space with infinitely many columns. It is also easy to picture:
it is 1 when x and z are the same point and falls to 0 as they move apart. So
every support vector votes for its own class, and nearby ones count most.

    gamma  how fast a vote fades with distance. Large: every row speaks only
           for its close surroundings, and the border gets wiggly.
    C      how much a row on the wrong side costs. Large: fewer training
           mistakes, a narrower margin and more risk of overfitting. For a
           linear kernel, C = 1 / (l2 * rows) with the l2 of svm.py.

Training finds the a's that maximise

    sum(a) - 1/2 * sum over i, j of a[i] a[j] t[i] t[j] K(x[i], x[j])
    with 0 <= a[i] <= C and sum(a * t) = 0

Sequential minimal optimisation (SMO) changes two a's at a time, because
changing only one would break sum(a * t) = 0. For two, the best step has a
simple formula. Each round picks the pair that breaks the conditions for a
solution the most, moves it, and stops when no pair breaks them by more
than tol.
"""

import numpy as np


def rbf_kernel(X, Z, gamma):
    """exp(-gamma * squared distance) for every row of X with every row of Z."""
    X, Z = np.asarray(X, dtype=float), np.asarray(Z, dtype=float)
    # |x - z|^2 = |x|^2 + |z|^2 - 2 x.z, which can round to just below 0.
    square = (X**2).sum(axis=1)[:, None] + (Z**2).sum(axis=1) - 2 * X @ Z.T
    return np.exp(-gamma * np.maximum(square, 0))


class KernelSVM:
    """For two classes, labelled 0 and 1. Scale the columns first.

    gamma=None uses 1 / (columns * variance of X), as scikit-learn does.
    """

    def __init__(self, C=1.0, gamma=None, tol=1e-3, max_steps=100_000):
        if C <= 0:
            raise ValueError("C must be above 0")
        if gamma is not None and gamma <= 0:
            raise ValueError("gamma must be above 0")
        self.C = C
        self.gamma = gamma
        self.tol = tol
        self.max_steps = max_steps

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("labels must be 0 and 1, with rows of both")
        t = np.where(y == 1, 1.0, -1.0)
        variance = X.var()
        self.gamma_ = self.gamma or (1 / (X.shape[1] * variance) if variance else 1.0)
        K = rbf_kernel(X, X, self.gamma_)  # every pair at once: fine for a few thousand rows

        a = np.zeros(len(X))
        # The label minus the score without b. In a solution every row strictly
        # between the limits, 0 < a < C, has the same error, and that number is b.
        error = t.copy()
        for self.steps_ in range(1, self.max_steps + 1):
            # Rows whose a * t may still go up, and rows whose a * t may still go down.
            up = np.where(t > 0, a < self.C, a > 0)
            down = np.where(t > 0, a > 0, a < self.C)
            i = np.where(up, error, -np.inf).argmax()
            j = np.where(down, error, np.inf).argmin()
            gap = error[i] - error[j]
            if gap <= self.tol:
                break
            # The best step for this pair, cut short where an a would leave 0 to C.
            step = gap / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            room_i = self.C - a[i] if t[i] > 0 else a[i]
            room_j = a[j] if t[j] > 0 else self.C - a[j]
            step = min(step, room_i, room_j)
            a[i] += t[i] * step
            a[j] -= t[j] * step
            # Land exactly on a limit, so that rounding cannot leave a tiny rest.
            if step == room_i:
                a[i] = self.C if t[i] > 0 else 0
            if step == room_j:
                a[j] = 0 if t[j] > 0 else self.C
            error -= step * (K[i] - K[j])

        self.intercept_ = float((error[i] + error[j]) / 2)
        self.support_ = np.flatnonzero(a)
        self.support_vectors_ = X[self.support_]
        self.dual_coef_ = (a * t)[self.support_]
        return self

    def decision_function(self, X):
        """Signed score: above 0 means class 1. The margin lines are at -1 and +1."""
        return rbf_kernel(X, self.support_vectors_, self.gamma_) @ self.dual_coef_ + self.intercept_

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)
