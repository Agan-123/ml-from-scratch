"""Kernel PCA: PCA that can follow rings and moons.

PCA (pca.py) looks for straight directions with much spread. Take a small ring
inside a large one. Every straight direction runs through both rings, so no
single PCA column tells them apart. With more columns, such as the distance
from the middle, a straight direction would do. As in kernel_svm.py, a kernel
gives the effect of such extra columns without ever making them.

It works because PCA can be done with dot products alone. Say the columns of X
have mean 0. PCA finds the directions v of X.T @ X. The matrix of dot products
between rows, K = X @ X.T, has the same information: if K @ a = value * a, then
v = X.T @ a / sqrt(value) is a PCA direction of length 1, and

    the position of row i along v  =  x[i] . v  =  sqrt(value) * a[i]
    the position of a new row z    =  sum over i of (z . x[i]) * a[i] / sqrt(value)

Now replace each dot product by a kernel. The RBF kernel, exp(-gamma * squared
distance), is 1 for equal rows and near 0 for rows far apart, so only close
rows count as alike.

One step needs care: the hidden columns must have mean 0 too, and we cannot
subtract a mean from columns we never see. But it can be done on K itself:

    K centred = K - mean of its row - mean of its column + mean of everything

What you pay: K holds a number for every pair of rows, so this suits a few
thousand rows. The columns have no simple meaning any more, and there is no
direct way back from a position to a row. And the result depends on gamma:
too small and it is like plain PCA, too large and every row is alone.
"""

import numpy as np

from mlscratch.kernel_svm import rbf_kernel


class KernelPCA:
    """kernel is "rbf", or "linear", which gives the same as PCA.

    gamma=None uses 1 / (columns * variance of X), as in KernelSVM.
    """

    def __init__(self, n_components=2, kernel="rbf", gamma=None):
        if kernel not in ("rbf", "linear"):
            raise ValueError('kernel must be "rbf" or "linear"')
        if gamma is not None and gamma <= 0:
            raise ValueError("gamma must be above 0")
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma

    def _kernel(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.X_.T if self.kernel == "linear" else rbf_kernel(X, self.X_, self.gamma_)

    def _centre(self, K):
        """Subtract the training means, as if from the hidden columns."""
        return K - K.mean(axis=1, keepdims=True) - self._column_means + self._column_means.mean()

    def fit(self, X):
        self.X_ = X = np.asarray(X, dtype=float)
        if not 1 <= self.n_components < len(X):
            raise ValueError("n_components must be at least 1 and below the number of rows")
        variance = X.var()
        self.gamma_ = self.gamma or (1 / (X.shape[1] * variance) if variance else 1.0)
        K = self._kernel(X)
        self._column_means = K.mean(axis=0)
        values, vectors = np.linalg.eigh(self._centre(K))  # smallest value first
        values, vectors = np.maximum(values[::-1], 0), vectors[:, ::-1]
        self.explained_ratio_ = (values / max(values.sum(), 1e-300))[: self.n_components]
        self.values_ = values[: self.n_components]
        # A direction without any spread is only rounding errors. It gets positions of 0.
        real = self.values_ > 1e-10 * max(values[0], 1e-300)
        self._weights = vectors[:, : self.n_components] * np.where(real, 1, 0)
        self._weights = self._weights / np.sqrt(np.where(real, self.values_, 1))
        return self

    def transform(self, X):
        return self._centre(self._kernel(X)) @ self._weights

    def fit_transform(self, X):
        return self.fit(X).transform(X)
