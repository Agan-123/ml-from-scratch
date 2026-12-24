"""Mean shift: every point climbs to the most crowded place near it.

Put a circle around a point and move the circle's middle to the mean of all
the points inside. There are more points on the crowded side, so the mean
lies that way, and the circle moves uphill. Repeat until it stops. It
now sits on a local peak of the crowd.

Do this from every point. Points that end on the same peak form a group, so
the number of groups comes out by itself, unlike in k-means. The one setting
is the size of the circle:

    bandwidth  the radius. Too small, and every little clump becomes a group
               of its own. Too large, and separate groups melt into one.

Circles that belong to one peak can stop at slightly different places. So the
places are sorted by how many points they hold, and each one is kept only if
no fuller place already kept lies within one bandwidth of it.

Every round compares every circle with every point, so this is slower than
k-means and suits a few thousand points at most.
"""

import numpy as np


def _distances(X, Z):
    return np.sqrt(((X[:, None, :] - Z) ** 2).sum(axis=2))


class MeanShift:
    def __init__(self, bandwidth=1.0, max_steps=300):
        if bandwidth <= 0:
            raise ValueError("bandwidth must be above 0")
        self.bandwidth = bandwidth
        self.max_steps = max_steps

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        places = X.copy()
        moving = np.arange(len(X))  # circles that have not stopped yet
        for _ in range(self.max_steps):
            inside = _distances(places[moving], X) <= self.bandwidth
            new = inside @ X / inside.sum(axis=1, keepdims=True)
            shift = np.linalg.norm(new - places[moving], axis=1)
            places[moving] = new
            moving = moving[shift > 1e-9 * self.bandwidth]
            if len(moving) == 0:
                break

        crowd = (_distances(places, X) <= self.bandwidth).sum(axis=1)
        centers = []
        for place in places[np.argsort(-crowd, kind="stable")]:
            if all(np.linalg.norm(place - centre) > self.bandwidth for centre in centers):
                centers.append(place)
        self.centers_ = np.array(centers)
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        """The number of the nearest centre for each row."""
        return _distances(np.asarray(X, dtype=float), self.centers_).argmin(axis=1)
