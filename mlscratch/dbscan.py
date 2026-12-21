"""DBSCAN: groups are crowded areas, separated by empty space.

K-means needs to be told how many groups to find, and it always draws round,
equally sized groups. DBSCAN instead looks at how crowded each point's
neighbourhood is, so it finds groups of any shape, works out how many there
are, and can call lonely points noise.

Two settings decide what "crowded" means:

- eps: how far away a point can be and still count as a neighbour.
- min_samples: how many neighbours, the point itself included, make a
  point a core point.

A group grows from a core point: all its neighbours join, and every core
point that joins brings its own neighbours too. Points that join but are not
core themselves are border points: they belong to the group but do not grow
it. A point that no group reaches is noise, labelled -1.
"""

import numpy as np


class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        if eps <= 0 or min_samples < 1:
            raise ValueError("eps must be above 0 and min_samples at least 1")
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        # Every distance at once: fine for a few thousand points.
        distances = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
        neighbours = [np.flatnonzero(row <= self.eps) for row in distances]
        core = np.array([len(n) >= self.min_samples for n in neighbours], dtype=bool)

        labels = np.full(len(X), -1)
        group = 0
        for start in range(len(X)):
            if labels[start] != -1 or not core[start]:
                continue
            labels[start] = group
            to_visit = [start]
            while to_visit:
                point = to_visit.pop()
                if not core[point]:
                    continue  # a border point joins but does not spread the group
                for other in neighbours[point]:
                    if labels[other] == -1:
                        labels[other] = group
                        to_visit.append(other)
            group += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core)
        self.n_clusters_ = group
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
