"""Gaussian process regression: predictions that say how unsure they are.

Most models here learn a few weights and then forget the data. A Gaussian
process keeps the data and makes one assumption instead: rows that lie close
together have similar answers. How similar is given by a kernel,

    k(x, z) = height^2 * exp(-|x - z|^2 / (2 * length^2))

    length  how far you must walk before the answer can be quite different
    height  how far the answers typically stray from their mean
    noise   the typical error in each measured answer

Before seeing data, any smooth curve is possible. Every measurement rules out
the curves that do not pass near it. What is left at a new point x is a bell
curve, with a mean (the prediction) and a spread (how unsure it is). With K
the kernel between all pairs of training rows, and k the kernel between x and
each training row:

    C      = K + noise^2 * identity
    mean   = k . C^-1 y
    spread = sqrt(height^2 - k . C^-1 k)

Look at the spread. Far from all the data k is 0, so nothing is subtracted:
the model admits that it knows nothing, and predicts the mean of y. Close to
the data a lot is subtracted. The answers y are not in that formula at all:
how sure the model is depends only on where you measured, and on the settings.

The inverse is never calculated. The Cholesky factor L, a triangular matrix
with L @ L.T = C, does the same job with smaller rounding errors. The work
grows with the cube of the number of rows, so this suits small data.
"""

import numpy as np

from mlscratch.kernel_svm import rbf_kernel


class GaussianProcess:
    """Scale the columns first, as one length is used for all of them."""

    def __init__(self, length=1.0, height=1.0, noise=0.1):
        if length <= 0 or height <= 0 or noise <= 0:
            raise ValueError("length, height and noise must be above 0")
        self.length = length
        self.height = height
        self.noise = noise

    def _kernel(self, X, Z):
        return self.height**2 * rbf_kernel(X, Z, 1 / (2 * self.length**2))

    def fit(self, X, y):
        self.X_, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.mean_ = y.mean()
        C = self._kernel(self.X_, self.X_) + self.noise**2 * np.eye(len(y))
        self._L = np.linalg.cholesky(C)
        self._pull = np.linalg.solve(self._L.T, np.linalg.solve(self._L, y - self.mean_))  # C^-1 y
        return self

    def predict(self, X, return_spread=False):
        """The mean at each row and, if asked, the spread of the true curve there.

        A new measurement also has its own noise. Its spread is
        sqrt(spread^2 + noise^2).
        """
        k = self._kernel(X, self.X_)
        mean = self.mean_ + k @ self._pull
        if not return_spread:
            return mean
        half = np.linalg.solve(self._L, k.T)  # its squares add up to k . C^-1 k
        return mean, np.sqrt(np.maximum(self.height**2 - (half**2).sum(axis=0), 0))

    def sample(self, X, n=1, seed=0):
        """Draw n whole curves that fit the data, one per row of the result.

        Each is one way the truth could look. Where they fan out, the model
        does not know.
        """
        k = self._kernel(X, self.X_)
        half = np.linalg.solve(self._L, k.T)
        together = self._kernel(X, X) - half.T @ half  # how the unsure parts move together
        # Eigenvectors cope with a matrix that rounding made slightly improper.
        values, vectors = np.linalg.eigh(together)
        luck = np.random.default_rng(seed).normal(size=(n, len(values)))
        return self.predict(X) + (luck * np.sqrt(np.maximum(values, 0))) @ vectors.T
