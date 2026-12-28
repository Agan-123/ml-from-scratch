"""Non-negative matrix factorisation (NMF): build rows from parts that can only be added.

PCA (pca.py) describes a digit as the mean digit plus some of this pattern minus some
of that one. It is the most exact way with a given number of patterns, but the
patterns are hard to read. They are full of positive and negative values that cancel
each other, and nobody draws a digit by first adding ink and then taking it away.

NMF allows no minus signs. A table X without negative numbers is split into two
smaller tables, also without negative numbers:

    X (rows x columns)  is close to  W (rows x parts) @ H (parts x columns)

Each row of H is a part, such as a stroke of ink. Each row of W says how much of every
part to add up. As nothing can be taken away again, a part must only hold what is
really in the rows that use it. So the parts tend to be small pieces with many zeros.

To learn them, start with random positive numbers and repeat two updates:

    W = W * (X @ H.T) / (W @ H @ H.T)
    H = H * (W.T @ X) / (W.T @ W @ H)

Look at the first one. It compares what the parts find in X with what they find in the
copy W @ H. If the copy has too little of a part, the fraction is above 1 and the
number grows. If it has too much, the number shrinks. If the copy is right, nothing
changes. The numbers are only ever multiplied by something positive, so they can never
become negative. And one can prove that the squared error never rises.

There are two things to know. The answer depends on the start, as with k-means, because
there are many valleys. And a number that is exactly 0 stays 0 for ever, so the start
must not hold any zeros.
"""

import numpy as np

_TINY = 1e-12  # against division by zero


class NMF:
    """X must not hold negative numbers. Do not scale it to mean 0.

    parts_ is the table H and losses_ the squared error after every step."""

    def __init__(self, parts=10, steps=300, seed=0):
        if parts < 1:
            raise ValueError("parts must be at least 1")
        self.parts = parts
        self.steps = steps
        self.seed = seed

    def _check(self, X):
        X = np.asarray(X, dtype=float)
        if (X < 0).any():
            raise ValueError("X must not hold negative numbers")
        return X

    def _start(self, X, rows):
        """Random positive numbers of the right size: W @ H is about as large as X."""
        size = np.sqrt(X.mean() / self.parts)
        return size * np.random.default_rng(self.seed).uniform(0.5, 1.5, (rows, self.parts))

    def fit(self, X):
        self.fit_transform(X)
        return self

    def fit_transform(self, X):
        """Learn the parts, and return how much of each part every row uses."""
        X = self._check(X)
        W, H = self._start(X, len(X)), self._start(X, X.shape[1]).T
        self.losses_ = []
        for _ in range(self.steps):
            W = W * (X @ H.T) / (W @ (H @ H.T) + _TINY)
            H = H * (W.T @ X) / (W.T @ W @ H + _TINY)
            self.losses_.append(float(np.sum((X - W @ H) ** 2)))
        self.parts_ = H
        return W

    def transform(self, X):
        """How much of each part new rows use. The parts stay as they are."""
        X = self._check(X)
        W, H = self._start(X, len(X)), self.parts_
        for _ in range(self.steps):
            W = W * (X @ H.T) / (W @ (H @ H.T) + _TINY)
        return W

    def inverse_transform(self, W):
        return np.asarray(W) @ self.parts_
