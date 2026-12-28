"""Spectral clustering: find groups by cutting a graph of neighbours.

K-means looks for round groups, so it cuts two moons straight through the middle.
But to our eyes a moon is one group, because you can walk along it in small steps
without ever making a large jump. Spectral clustering uses that idea.

    1. Draw a line between every point and its nearest neighbours. Now the data is
       a graph, and it does not matter any more what shape the groups have.
    2. Find groups with many lines inside them and few lines between them.

Trying all ways to cut the graph would take for ever. Here is the trick. Give every
point i a number f[i], and let lines pull their two ends together:

    tension = sum over all lines (i, j) of (f[i] - f[j]) ** 2

If the graph falls apart into two pieces, then the numbers can be 0 on one piece and
1 on the other, with no tension at all. If a few lines join the pieces, the best f
still is nearly flat on each piece and changes in between. So the numbers with the
least tension show where to cut.

The tension can be written as f . L f, where L = D - W is called the Laplacian. W
holds the weights of the lines and D the number of lines at every point. Dividing by
the square roots of D gives crowded and lonely points the same say:

    L = I - D^(-1/2) W D^(-1/2)

The least tension is then found exactly, without any search: the answers are the
eigenvectors of L with the smallest eigenvalues, and the eigenvalue is the tension.
All eigenvalues lie between 0 and 2. The number of zeros is the number of pieces the
graph falls into. A jump after the k-th one hints that there are k groups.

    3. Describe every point by its numbers in the k flattest eigenvectors. In these
       new columns each group shrinks to nearly one spot, whatever its shape was, and
       now k-means has an easy job.

The price: a table of all pairs of points, and its eigenvectors, so a few thousand
rows are the limit. And everything depends on the graph. With too few neighbours a
group falls into pieces, and with too many there are lines from one group to the next.
"""

import numpy as np

from mlscratch.kmeans import KMeans


def neighbour_graph(X, neighbours):
    """The weights of the lines: 1 if both points name each other, 1/2 if only one does."""
    X = np.asarray(X, dtype=float)
    square = (X**2).sum(axis=1)
    distance = square[:, None] + square - 2 * X @ X.T
    np.fill_diagonal(distance, np.inf)  # a point is not its own neighbour
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :neighbours]
    named = np.zeros((len(X), len(X)))
    np.put_along_axis(named, nearest, 1, axis=1)
    return (named + named.T) / 2


class SpectralClustering:
    """After fit, eigenvalues_ holds the tensions, smallest first, and embedding_ the
    new columns. Scale the columns of X first."""

    def __init__(self, k=2, neighbours=10, seed=0):
        if k < 1 or neighbours < 1:
            raise ValueError("k and neighbours must be at least 1")
        self.k = k
        self.neighbours = neighbours
        self.seed = seed

    def fit(self, X):
        if max(self.k, self.neighbours + 1) > len(X):
            raise ValueError("there must be at least k rows, and more rows than neighbours")
        W = neighbour_graph(X, self.neighbours)
        root = np.sqrt(W.sum(axis=1))  # never 0, as every point names its neighbours
        laplacian = np.eye(len(W)) - W / root[:, None] / root
        self.eigenvalues_, vectors = np.linalg.eigh(laplacian)  # sorted, smallest first
        # Dividing by the root again gives the f from the text, flat on every piece.
        self.embedding_ = vectors[:, : self.k] / root[:, None]
        self.labels_ = KMeans(k=self.k, seed=self.seed).fit(self.embedding_).labels_
        return self
