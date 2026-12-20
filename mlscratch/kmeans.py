"""K-means: find k groups in data that has no labels."""

import numpy as np


def _squared_distances(X, centers):
    return ((X[:, None, :] - centers) ** 2).sum(axis=2)


class KMeans:
    """Runs several times from different starts and keeps the tightest result."""

    def __init__(self, k=3, restarts=10, max_steps=300, seed=0):
        self.k = k
        self.restarts = restarts
        self.max_steps = max_steps
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.k <= len(X):
            raise ValueError("k must be between 1 and the number of rows")
        rng = np.random.default_rng(self.seed)
        self.inertia_ = np.inf
        for _ in range(self.restarts):
            centers = self._run(X, self._start(X, rng))
            distances = _squared_distances(X, centers)
            inertia = distances.min(axis=1).sum()
            if inertia < self.inertia_:
                self.inertia_, self.centers_ = float(inertia), centers
                self.labels_ = distances.argmin(axis=1)
        return self

    def _start(self, X, rng):
        """k-means++: prefer starting points far from those already chosen."""
        centers = [X[rng.integers(len(X))]]
        while len(centers) < self.k:
            distance = _squared_distances(X, np.array(centers)).min(axis=1)
            total = distance.sum()
            chance = distance / total if total else None
            centers.append(X[rng.choice(len(X), p=chance)])
        return np.array(centers)

    def _run(self, X, centers):
        for _ in range(self.max_steps):
            labels = _squared_distances(X, centers).argmin(axis=1)
            # A group that lost all its points keeps its old centre.
            new = np.array(
                [X[labels == i].mean(axis=0) if (labels == i).any() else centers[i]
                 for i in range(self.k)]
            )
            if np.allclose(new, centers, rtol=0, atol=1e-10):
                break
            centers = new
        return centers

    def predict(self, X):
        return _squared_distances(np.asarray(X, dtype=float), self.centers_).argmin(axis=1)
