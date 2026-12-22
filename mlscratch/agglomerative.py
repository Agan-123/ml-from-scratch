"""Agglomerative clustering: start with every point alone, keep joining.

Every point starts as its own group. Each step joins the two closest groups,
until k groups are left. The distances at which groups were joined tell how
many groups the data really has: a big jump means that two groups which are
far apart had to be forced together.

"Closest" between two groups can mean different things (the linkage):

    single    the closest pair of points, one from each group. Follows
              chains, so it finds long winding shapes, but one stray point
              between two groups can join them.
    complete  the furthest pair of points. Gives compact, similar-sized groups.
    average   the average over all pairs of points.
    ward      how much joining them would raise the spread within groups
              (the sum of squared distances to the group means, as k-means
              uses). Usually the best default.

After a join, the distance from the new group to every other group follows
from the old distances (the Lance-Williams update), so the points never have
to be looked at again. Each step still scans all the distances, so this is
slow for many thousands of points.
"""

import numpy as np

LINKAGES = ("single", "complete", "average", "ward")


class AgglomerativeClustering:
    def __init__(self, k=2, linkage="ward"):
        if linkage not in LINKAGES:
            raise ValueError(f"linkage must be one of {LINKAGES}")
        self.k = k
        self.linkage = linkage

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n = len(X)
        if not 1 <= self.k <= n:
            raise ValueError("k must be between 1 and the number of rows")
        D = np.sqrt(((X[:, None, :] - X) ** 2).sum(axis=2))
        if self.linkage == "ward":
            D = D**2 / 2  # in this form, D between two groups is the spread a join adds
        np.fill_diagonal(D, np.inf)
        size = np.ones(n)
        group = np.arange(n)  # which group each point is in, named by one of its points
        self.join_distances_ = []
        for _ in range(n - self.k):
            i, j = np.unravel_index(np.argmin(D), D.shape)
            if self.linkage == "ward":
                self.join_distances_.append(float(np.sqrt(2 * D[i, j])))
            else:
                self.join_distances_.append(float(D[i, j]))
            D[i] = D[:, i] = self._joined(D, i, j, size)
            D[i, i] = np.inf
            D[j] = D[:, j] = np.inf  # group j no longer exists
            size[i] += size[j]
            group[group == j] = i
        self.labels_ = np.unique(group, return_inverse=True)[1]
        return self

    def _joined(self, D, i, j, size):
        """Distance from the group i + j to every other group."""
        if self.linkage == "single":
            return np.minimum(D[i], D[j])
        if self.linkage == "complete":
            # inf marks groups that are gone, and must stay inf.
            return np.where(np.isinf(D[i]) | np.isinf(D[j]), np.inf, np.maximum(D[i], D[j]))
        if self.linkage == "average":
            return (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j])
        total = size[i] + size[j] + size
        with np.errstate(invalid="ignore"):  # inf - inf for groups that are gone
            new = ((size[i] + size) * D[i] + (size[j] + size) * D[j] - size * D[i, j]) / total
        return np.where(np.isinf(D[i]) | np.isinf(D[j]), np.inf, new)
