"""Independent component analysis (ICA): take apart signals that were mixed together.

Two people talk at the same time, and two microphones in the room record them. Each
recording is a different mix of the two voices. Can you get the voices back, without
knowing where the people stood, or what they said? In a table:

    X = S @ A        S  the hidden sources, one column each, one row per moment
                     A  the unknown mixing: how loud each source is in each recording

It sounds impossible, as both S and A are unknown. But one assumption is enough: the
sources are independent, which means that knowing one tells you nothing about the others.

PCA is not enough. It finds columns without correlation, and there are many of those.
Take two of them, turn them by any angle, and there is still no correlation. So PCA
solves half of the problem, and only the right angle is missing.

The missing half comes from a surprising fact, the central limit theorem: a mix of
independent things looks more like a bell curve than the things themselves. One die
gives a flat curve, and the sum of several dice nearly a bell. So turn the axes until
every column looks as little like a bell curve as possible. Then nothing is mixed.

    1. Whiten: use PCA to get columns without correlation, all with spread 1.
    2. For each direction w, look at the projection p = Z @ w. FastICA repeats

           w = mean of Z * tanh(p)  -  mean of (1 - tanh(p) ** 2) * w

       which is Newton's method for a score of how far p is from a bell curve. It
       usually needs only a few steps.
    3. After every step, make the directions perpendicular again. Otherwise they
       would all run to the same source.

Some things cannot be known. The order of the sources is lost, and so is their size
and sign, because a source twice as loud, mixed in half as strongly, gives the same X.
And if two or more sources are bell curves themselves, they cannot be told apart: a
mix of bell curves is a bell curve, whatever the angle.
"""

import numpy as np


def _perpendicular(W):
    """The perpendicular directions of length 1 that are closest to the rows of W."""
    u, _, vt = np.linalg.svd(W, full_matrices=False)
    return u @ vt


class FastICA:
    """transform gives the sources, each with mean 0 and spread 1. mixing_ says how much
    of every source (row) is in every column of X."""

    def __init__(self, n_components, max_steps=200, tol=1e-6, seed=0):
        self.n_components = n_components
        self.max_steps = max_steps
        self.tol = tol
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        k = self.n_components
        self.mean_ = X.mean(axis=0)
        _, strength, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        # A strength of nearly 0 is a direction without any data, only rounding errors.
        if not 1 <= k <= np.sum(strength > 1e-10 * strength[0]):
            raise ValueError("n_components must be between 1 and the number of independent columns")
        spread = strength[:k] / np.sqrt(len(X))
        whiten = vt[:k].T / spread
        Z = (X - self.mean_) @ whiten

        W = _perpendicular(np.random.default_rng(self.seed).normal(size=(k, k)))
        for self.steps_ in range(1, self.max_steps + 1):
            bent = np.tanh(Z @ W.T)
            new = _perpendicular(bent.T @ Z / len(Z) - (1 - bent**2).mean(axis=0)[:, None] * W)
            # A direction and its opposite are the same answer, so the sign does not count.
            turned = np.abs(1 - np.abs((new * W).sum(axis=1))).max()
            W = new
            if turned < self.tol:
                break
        self.unmixing_ = whiten @ W.T
        self.mixing_ = W * spread @ vt[:k]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.unmixing_

    def inverse_transform(self, S):
        """Mix sources again, for example after setting an unwanted one to zero."""
        return np.asarray(S) @ self.mixing_ + self.mean_
