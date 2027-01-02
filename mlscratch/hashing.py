"""Locality-sensitive hashing: put similar rows in the same drawer.

To find the rows most like a new one, you can measure all of them. A k-d tree (kd_tree.py)
saves that work, but only with a few columns. With hundreds of columns, as in texts or images,
nothing exact is much faster. So give up on exact, and be right most of the time.

Cut space in two with a random plane through the middle, and ask on which side a row lies.
Rows in a similar direction are mostly on the same side:

    chance of the same side = 1 - angle / 180 degrees

One plane says little. Use 12 of them, and the 12 yes/no answers name a drawer. Rows that are
very different almost never share one: at 90 degrees, 1 time in 4096. But good neighbours at 20
degrees also get separated, 3 times out of 4. So make many cupboards, each with its own planes.
A good neighbour only has to share a drawer in one of them.

To search, open the drawer of the new row in each cupboard, and measure only what lies there.

More planes make the drawers smaller: less to measure, more is missed. More cupboards find more,
and need more memory. Nothing tells you that a neighbour was missed. And if all rows lie in
about the same direction they share a few full drawers: take the mean off every column first.

It compares directions, not lengths: the cosine, as in projects/note_search.py.
"""

from collections import defaultdict

import numpy as np


class HashedNeighbours:
    def __init__(self, n_planes=12, n_tables=10, seed=0):
        if not 1 <= n_planes <= 62 or n_tables < 1:
            raise ValueError("n_planes must be 1 to 62, and n_tables at least 1")
        self.n_planes = n_planes
        self.n_tables = n_tables
        self.seed = seed

    def fit(self, X):
        self.X_ = _length_one(X)
        rng = np.random.default_rng(self.seed)
        self.planes_ = rng.normal(size=(self.n_tables, self.n_planes, self.X_.shape[1]))
        self.tables_ = []
        for drawers in self.drawers(self.X_).T:
            table = defaultdict(list)
            for row, drawer in enumerate(drawers):
                table[int(drawer)].append(row)
            self.tables_.append(dict(table))
        return self

    def drawers(self, X):
        """The number of the drawer of each row, with a column for each table."""
        sides = np.einsum("tpc,rc->rtp", self.planes_, np.asarray(X, dtype=float)) > 0
        return sides @ (1 << np.arange(self.n_planes, dtype=np.int64))

    def query(self, points, k=1):
        """The cosines of the k most similar rows that were found, best first, and which rows.

        If the drawers hold fewer than k rows, the rest is filled with -inf and row -1.
        measured_ says how many rows had to be compared.
        """
        points = _length_one(points)
        if points.shape[1] != self.X_.shape[1]:
            raise ValueError("points must have the same columns as X")
        if k < 1:
            raise ValueError("k must be at least 1")
        cosines, rows = np.full((len(points), k), -np.inf), np.full((len(points), k), -1)
        self.measured_ = 0
        for i, (point, drawers) in enumerate(zip(points, self.drawers(points))):
            found = sorted({row for table, drawer in zip(self.tables_, drawers) for row in table.get(int(drawer), ())})
            self.measured_ += len(found)
            if found:
                found = np.array(found)
                cosine = self.X_[found] @ point
                best = np.argsort(-cosine, kind="stable")[:k]
                cosines[i, : len(best)], rows[i, : len(best)] = cosine[best], found[best]
        return cosines, rows


def _length_one(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("the data must be a table with at least one row")
    length = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(length == 0):
        raise ValueError("a row of only zeros has no direction")
    return X / length
