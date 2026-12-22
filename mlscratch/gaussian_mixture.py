"""Gaussian mixture model: soft clustering with bell-shaped groups.

K-means puts every point in exactly one group, and every group is round. A
Gaussian mixture says instead that the data came from k bell curves, each with
its own centre (mean), shape and tilt (covariance), and share of the points
(weight). A point between two groups belongs partly to each.

The model is fitted with expectation maximisation (EM), which repeats two
steps:

    E step: for every point, work out how responsible each group is for it,
            given the current groups. These responsibilities add up to 1.
    M step: move each group to fit the points it is responsible for, counting
            every point by its responsibility.

Each round can only raise the likelihood of the data, so it is tracked to see
when the model has stopped improving.
"""

import numpy as np

from mlscratch.kmeans import KMeans


def _log_bell(X, mean, cov):
    """log of the bell curve's height at each row of X.

    The Cholesky factor L of the covariance (cov = L @ L.T) gives both the
    squared distance in the curve's own shape and its log determinant, without
    inverting the covariance.
    """
    L = np.linalg.cholesky(cov)
    solved = np.linalg.solve(L, (X - mean).T)
    log_det = 2 * np.log(np.diag(L)).sum()
    return -0.5 * (X.shape[1] * np.log(2 * np.pi) + log_det + (solved**2).sum(axis=0))


def _logsumexp(a):
    top = a.max(axis=1, keepdims=True)
    return (top + np.log(np.exp(a - top).sum(axis=1, keepdims=True)))[:, 0]


class GaussianMixture:
    """reg adds a little to each covariance's diagonal, so that a group that
    collapses onto a few points cannot make its curve infinitely tall."""

    def __init__(self, k=2, max_steps=500, tol=1e-6, reg=1e-6, seed=0):
        self.k = k
        self.max_steps = max_steps
        self.tol = tol
        self.reg = reg
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.k <= len(X):
            raise ValueError("k must be between 1 and the number of rows")
        # Start from k-means groups: a good first guess makes EM much faster.
        labels = KMeans(k=self.k, seed=self.seed).fit(X).labels_
        self._m_step(X, np.eye(self.k)[labels])
        self.log_likelihoods_ = []
        for _ in range(self.max_steps):
            log_joint = self._log_joint(X)
            total = _logsumexp(log_joint)
            self.log_likelihoods_.append(float(total.mean()))
            if len(self.log_likelihoods_) > 1 and (
                self.log_likelihoods_[-1] - self.log_likelihoods_[-2] < self.tol
            ):
                break
            self._m_step(X, np.exp(log_joint - total[:, None]))
        return self

    def _m_step(self, X, resp):
        amount = resp.sum(axis=0) + 1e-12  # how many points each group has
        self.weights_ = amount / len(X)
        self.means_ = resp.T @ X / amount[:, None]
        self.covariances_ = np.empty((self.k, X.shape[1], X.shape[1]))
        for i in range(self.k):
            diff = X - self.means_[i]
            cov = (resp[:, i, None] * diff).T @ diff / amount[i]
            self.covariances_[i] = cov + self.reg * np.eye(X.shape[1])

    def _log_joint(self, X):
        return np.column_stack(
            [np.log(w) + _log_bell(X, m, c)
             for w, m, c in zip(self.weights_, self.means_, self.covariances_)]
        )

    def predict_proba(self, X):
        """How much each group is responsible for each row; rows add up to 1."""
        log_joint = self._log_joint(np.asarray(X, dtype=float))
        return np.exp(log_joint - _logsumexp(log_joint)[:, None])

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X):
        """Average log-likelihood per row: higher means the model fits better."""
        return float(_logsumexp(self._log_joint(np.asarray(X, dtype=float))).mean())
