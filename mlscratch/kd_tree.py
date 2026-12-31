"""K-d tree: find the nearest neighbours without measuring all distances.

Many methods in this folder ask for the nearest rows, and measure the distance to every row
to find them. Yet to find the nearest bakery, you do not measure the way to bakeries in
other countries.

Build the tree once: take the column in which the rows are spread out the most, and cut them
into two equal halves there. Do the same with each half, until only a few rows are left in
each part, a leaf. With 1000 times more rows, the tree is only 10 cuts deeper.

To find the neighbours of a new point:

    1. Walk down to the leaf where the point belongs, and measure the rows there. This
       already gives a good guess.
    2. Walk back up. At every cut, ask how far it is to the other side. If the cut itself is
       further away than the worst neighbour found so far, nothing behind it can be better,
       and all of it is left out. If not, look there too.

The answer is exact, not a guess. Only the work gets less.

This works very well with a few columns. With many, it stops working: each cut looks at only
one column, and the distance in one column is small next to the distance in all of them. So
no cut is ever far enough away, and in the end every row is measured. With more than about
10 columns, measuring everything at once is often faster. After query, measured_ says how
many distances were needed.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Leaf:
    rows: np.ndarray


@dataclass
class Cut:
    column: int
    value: float
    below: "Cut | Leaf"
    above: "Cut | Leaf"


class KDTree:
    def __init__(self, X, leaf_size=16):
        self.X = np.asarray(X, dtype=float)
        if self.X.ndim != 2 or len(self.X) == 0:
            raise ValueError("X must be a table with at least one row")
        if leaf_size < 1:
            raise ValueError("leaf_size must be at least 1")
        self.leaf_size = leaf_size
        self.root_ = self._grow(np.arange(len(self.X)))

    def _grow(self, rows):
        if len(rows) <= self.leaf_size:
            return Leaf(rows)
        part = self.X[rows]
        column = int(np.argmax(np.ptp(part, axis=0)))
        # Cut by place in the order and not by value, so copies cannot all land on one side.
        half = len(rows) // 2
        order = np.argpartition(part[:, column], half)
        value = float(part[order[half], column])
        return Cut(column, value, self._grow(rows[order[:half]]), self._grow(rows[order[half:]]))

    def query(self, points, k=1):
        """The distances to the k nearest rows of each point, nearest first, and which rows they are."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.X.shape[1]:
            raise ValueError("points must be a table with the same columns as X")
        if not 1 <= k <= len(self.X):
            raise ValueError("k must be at least 1 and at most the number of rows")
        self.measured_ = 0
        distances, rows = np.empty((len(points), k)), np.empty((len(points), k), dtype=int)
        for i, point in enumerate(points):
            # Squared distances are enough to compare, and save the square roots.
            best = np.full(k, np.inf), np.full(k, -1)
            squares, rows[i] = self._search(self.root_, point, best)
            distances[i] = np.sqrt(squares)
        return distances, rows

    def _search(self, node, point, best):
        """Improve best, the squared distances and the rows found so far, with what is below node."""
        if isinstance(node, Leaf):
            self.measured_ += len(node.rows)
            squares = np.concatenate([best[0], np.sum((self.X[node.rows] - point) ** 2, axis=1)])
            rows = np.concatenate([best[1], node.rows])
            nearest = np.argsort(squares, kind="stable")[: len(best[0])]
            return squares[nearest], rows[nearest]
        gap = point[node.column] - node.value
        near, far = (node.below, node.above) if gap < 0 else (node.above, node.below)
        best = self._search(near, point, best)
        if gap**2 < best[0][-1]:
            best = self._search(far, point, best)
        return best
