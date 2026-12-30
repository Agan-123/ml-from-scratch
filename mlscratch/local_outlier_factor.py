"""Local outlier factor: a point is odd if it is lonelier than its own neighbours.

A simple way to find odd points is to measure how far away their neighbours are. That
goes wrong when some areas are crowded and others are not. In a village, 100 metres to
the next house is normal. In a city centre, a house like that would be very strange. One
limit for the whole map calls the village odd, or misses the strange house in the city.

So compare every point only with the points around it:

    1. Find the k nearest neighbours of the point, and the distance to each.
    2. Work out how crowded it is there: 1 / (mean distance to these neighbours).
    3. Do the same for each of the neighbours, and compare:

           score = mean crowdedness of the neighbours / crowdedness of the point

A score near 1 means that the point lives as its neighbours do. A score of 3 means that
it is three times as crowded around the neighbours as around the point. That is odd.

One detail makes the scores calmer. Among very close points, tiny distances would make
the crowdedness jump up and down by luck. So no distance to a neighbour counts as less
than the distance from that neighbour to its own k-th neighbour. This is called the
reachability distance.

k decides what counts as a group. With k = 10, a small group of 5 odd points is noticed,
because each of them has to look outside the group for neighbours. A group of 20 is not:
its points have enough company, so for this method they are a normal, small crowd.

All pairs of rows are compared, so this gets slow and needs much memory for many
thousands of rows. isolation_forest.py does not have that problem.
"""

import numpy as np


class LocalOutlierFactor:
    """After fit, scores_ has the score of every training row. Higher means odder."""

    def __init__(self, k=20):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k

    def fit(self, X):
        self.X_ = np.asarray(X, dtype=float)
        if len(self.X_) <= self.k:
            raise ValueError("there must be more rows than k")
        distance = self._distances(self.X_)
        np.fill_diagonal(distance, np.inf)  # a row is not its own neighbour
        near = self._nearest(distance)
        self.reach_ = np.take_along_axis(distance, near[:, -1:], axis=1)[:, 0]  # to the k-th neighbour
        self.crowded_ = self._crowdedness(distance, near)
        self.scores_ = self.crowded_[near].mean(axis=1) / self.crowded_
        return self

    def _distances(self, X):
        squares = np.sum(X**2, axis=1)[:, None] + np.sum(self.X_**2, axis=1) - 2 * X @ self.X_.T
        return np.sqrt(np.maximum(squares, 0))  # rounding can make a zero slightly negative

    def _nearest(self, distance):
        """The k nearest training rows of each row, nearest first."""
        return np.argsort(distance, axis=1, kind="stable")[:, : self.k]

    def _crowdedness(self, distance, near):
        reachability = np.maximum(np.take_along_axis(distance, near, axis=1), self.reach_[near])
        # The tiny number is for rows with k exact copies, where every distance is 0.
        return 1 / (reachability.mean(axis=1) + 1e-10)

    def score(self, X):
        """The scores of new rows, which are only compared with the training rows.

        Do not use this for the training rows: each would find itself as its nearest
        neighbour. Their scores are in scores_.
        """
        distance = self._distances(np.asarray(X, dtype=float))
        near = self._nearest(distance)
        return self.crowded_[near].mean(axis=1) / self._crowdedness(distance, near)
