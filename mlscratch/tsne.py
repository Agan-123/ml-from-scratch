"""t-SNE: draw data with many columns as a flat map where neighbours stay neighbours.

PCA (pca.py) looks at the data from one straight angle, so groups that are
apart in 64 columns can land on top of each other in 2. t-SNE gives up on
keeping all distances right. It only tries to keep neighbours close.

1. In the original data, turn distances into chances. Every point i picks a
   neighbour, and close points are picked more often, following a bell curve
   around i:

       p(j given i) is proportional to exp(-distance(i, j)^2 / (2 * sigma_i^2))

   Each point gets its own width sigma_i, found by trying values, so that it
   has about `perplexity` real neighbours. In crowded areas the bell is
   narrow, in empty areas wide. Then P[i, j] is the mean of both directions,
   scaled so that the whole table adds up to 1.

2. On the map, do the same with another curve:

       Q[i, j] is proportional to 1 / (1 + map distance(i, j)^2)

   This curve has a longer tail than the bell. Many points can be at a medium
   distance from one point in 64 columns, but a flat map has no room for them
   all. The long tail lets the map place them further away at no cost.

3. Move the map points downhill on the Kullback-Leibler divergence,
   sum of P * ln(P / Q), which is 0 when both tables agree. The gradient is

       4 * sum over j of (P[i, j] - Q[i, j]) * (y_i - y_j) / (1 + distance^2)

   True neighbours pull on each other, and all other points push.

The gradients are tiny in some places and large in others, so every
coordinate has its own gain that multiplies its steps. The gain grows while
the coordinate keeps moving downhill, and shrinks when it has overshot.

For the first steps P is multiplied by 12 (early exaggeration). The strong
pull lets groups gather while the map is still small and easy to cross.

How to read the map: points that are close together really are alike. But the
size of a group, and the distance between two far groups, mean little. There
is also no transform for new rows, because the map is not a formula.

Every pair of points is compared in every step, so keep to about 1000 rows.
"""

import numpy as np

from mlscratch.pca import PCA


def _squared_distances(X):
    square = (X**2).sum(axis=1)
    D = np.maximum(square[:, None] + square - 2 * X @ X.T, 0)
    np.fill_diagonal(D, 0)
    return D


def neighbour_chances(D, perplexity, steps=60):
    """Row i holds the chance that point i picks each other point as its neighbour.

    The perplexity of a row is exp(entropy). It is k when k points are equally
    likely, so it counts the neighbours that matter. A wider bell always has a
    higher perplexity, so the right width is found by halving the interval.
    Here beta is 1 / (2 * sigma^2): a large beta is a narrow bell.
    """
    n = len(D)
    # Only differences matter. Taking off the nearest distance stops exp from giving all zeros.
    others = D + np.diag(np.full(n, np.inf))
    others = others - others.min(axis=1, keepdims=True)
    mean = D.sum(axis=1) / (n - 1)
    log_low, log_high = np.full(n, -30.0), np.full(n, 30.0)  # beta * mean distance, as a power of e
    scale = 1 / np.where(mean > 0, mean, 1)
    finite = np.where(np.isfinite(others), others, 0)
    for _ in range(steps):
        middle = (log_low + log_high) / 2
        beta = np.exp(middle) * scale
        P = np.exp(-others * beta[:, None])
        total = P.sum(axis=1)
        entropy = np.log(total) + beta * (P * finite).sum(axis=1) / total
        too_wide = entropy > np.log(perplexity)
        log_low = np.where(too_wide, middle, log_low)
        log_high = np.where(too_wide, log_high, middle)
    return P / total[:, None]


def divergence_and_gradient(P, Y):
    """How much the map's chances differ from P, and which way to move each point."""
    closeness = 1 / (1 + _squared_distances(Y))
    np.fill_diagonal(closeness, 0)
    Q = np.maximum(closeness / closeness.sum(), 1e-12)
    divergence = np.sum(P * np.log(np.maximum(P, 1e-12) / Q))
    pull = (P - Q) * closeness
    # The sum over j of pull[i, j] * (y_i - y_j), for all i at once.
    return float(divergence), 4 * (pull.sum(axis=1)[:, None] * Y - pull @ Y)


class TSNE:
    """perplexity is about the number of neighbours each point cares about: 5 to 50."""

    def __init__(self, dimensions=2, perplexity=30.0, steps=750, learning_rate=None):
        self.dimensions = dimensions
        self.perplexity = perplexity
        self.steps = steps
        self.learning_rate = learning_rate

    def fit_transform(self, X):
        X = np.asarray(X, dtype=float)
        n = len(X)
        if not 1 < self.perplexity < n - 1:
            raise ValueError("perplexity must be above 1 and below the number of rows - 1")
        P = neighbour_chances(_squared_distances(X), self.perplexity)
        P = (P + P.T) / (2 * n)

        # Starting from a tiny PCA map keeps the large layout sensible, and
        # gives the same map every time.
        Y = PCA(self.dimensions).fit(X).transform(X)
        Y = Y / Y[:, 0].std() * 1e-4
        rate = self.learning_rate or max(n / 48, 50)
        velocity, gains = np.zeros_like(Y), np.ones_like(Y)
        self.divergences_ = []
        early = min(250, self.steps // 3)
        for step in range(self.steps):
            exaggeration, momentum = (12, 0.5) if step < early else (1, 0.8)
            _, gradient = divergence_and_gradient(P * exaggeration, Y)
            downhill = velocity * gradient < 0
            gains = np.maximum(np.where(downhill, gains + 0.2, gains * 0.8), 0.01)
            velocity = momentum * velocity - rate * gains * gradient
            Y = Y + velocity
            if step % 50 == 49:
                self.divergences_.append(divergence_and_gradient(P, Y)[0])
        self.divergence_ = divergence_and_gradient(P, Y)[0]
        return Y - Y.mean(axis=0)
