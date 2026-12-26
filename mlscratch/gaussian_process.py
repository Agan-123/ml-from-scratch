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

Which length, height and noise should you use? With other models you would try
some and compare them on rows kept aside. Here the training rows are enough.
The settings say how likely every set of answers is, so ask which settings
make the answers we got most likely. The logarithm of that is

    log likelihood = -1/2 y . C^-1 y  -  1/2 log det C  -  n/2 log(2 pi)

The first part rewards settings that fit the answers. The second punishes
settings that would fit nearly anything, such as a very short length. So the
two keep each other in balance. tune() climbs to the top with Adam, using the
slope for each setting s:

    slope = 1/2 * sum of (p p.T - C^-1) * (slope of C for s),   p = C^-1 y

It climbs from the settings you gave. There can be more than one top, for
example "a smooth curve with noise" and "a wild curve without noise", so other
starting points may end somewhere else. Compare them by log_likelihood_.
"""

import numpy as np

from mlscratch.kernel_svm import rbf_kernel
from mlscratch.optimisers import Adam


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
        # The determinant of C is the squared product of the diagonal of L.
        self.log_likelihood_ = float(-(y - self.mean_) @ self._pull / 2 - np.log(np.diag(self._L)).sum()
                                     - len(y) / 2 * np.log(2 * np.pi))
        return self

    def _slopes(self):
        """The slope of the log likelihood for the logs of length, height and noise."""
        K = self._kernel(self.X_, self.X_)
        square = -2 * np.log(rbf_kernel(self.X_, self.X_, 1 / (2 * self.length**2)) + 1e-300)
        inverse = np.linalg.solve(self._L.T, np.linalg.solve(self._L, np.eye(len(K))))
        A = np.outer(self._pull, self._pull) - inverse
        # square holds |x - z|^2 / length^2, which is the slope of log K for log length.
        return np.array([(A * K * square).sum() / 2, (A * K).sum(), self.noise**2 * np.trace(A)])

    def tune(self, X, y, steps=500, learning_rate=0.05):
        """Change length, height and noise to the most likely ones, and fit.

        It moves the logarithms, so that the settings stay above 0 and a step
        means "a few percent more" for each of them, whatever their size.
        """
        logs = np.log([self.length, self.height, self.noise])
        optimiser = Adam(learning_rate)
        best, best_logs = -np.inf, logs.copy()
        for _ in range(steps):
            self.length, self.height, self.noise = (float(s) for s in np.exp(logs))
            self.fit(X, y)
            if self.log_likelihood_ > best:
                best, best_logs = self.log_likelihood_, logs.copy()
            optimiser.step([logs], [-self._slopes()])  # minus, as Adam walks downhill
            # Noise far below the height gives nothing but rounding errors.
            logs[2] = max(logs[2], logs[1] - np.log(1e4))
        self.length, self.height, self.noise = (float(s) for s in np.exp(best_logs))
        return self.fit(X, y)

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
