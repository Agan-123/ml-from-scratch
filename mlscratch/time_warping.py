"""Dynamic time warping: compare two curves when one of them is slower.

Two people say the same word, one of them slowly. As curves, the two recordings have the
same bumps, but at different times. Compared point by point they look very different: where
one has a bump, the other is still flat.

So let time stretch. Give every point of one curve at least one partner on the other. The
partners must stay in order, and nobody may be left out. A point can have several partners,
and this is where one curve waits for the other. The cost is the sum of the distances
between all partners. Of all ways to pair them up, take the cheapest one.

There are far too many ways to try them all. But the best way to get to the pair (i, j) must
come from one of three pairs, and only the best way to each of those matters:

    cost(i, j) = distance(i, j) + min(cost(i-1, j), cost(i, j-1), cost(i-1, j-1))

So fill in a table, row by row. The last corner has the answer, and walking back from there
gives the pairs. This is called dynamic programming. The Viterbi algorithm
(hidden_markov.py) works in the same way.

Too much freedom can be bad: a long flat piece can be squeezed into a single point, and then
curves look alike that are not. window says how far apart in time partners may be. 0 compares
point by point. A small window is also faster, because less of the table is needed.

Only time is stretched, not height. If one curve is louder, or starts from a higher level,
scale both first.
"""

import numpy as np


def time_warping(a, b, window=None):
    """Return the cost of the best way to pair up two curves, and the pairs as rows (i, j).

    A curve is a list of numbers, or a table with a row for each moment.
    """
    a, b = (np.asarray(curve, dtype=float) for curve in (a, b))
    a, b = (curve[:, None] if curve.ndim == 1 else curve for curve in (a, b))
    if len(a) == 0 or len(b) == 0 or a.shape[1:] != b.shape[1:]:
        raise ValueError("both curves need at least one point, and the same columns")
    n, m = len(a), len(b)
    window = max(n, m) if window is None else window
    if window < abs(n - m):
        raise ValueError("window must be at least the difference in length, or the ends cannot meet")

    distance = np.linalg.norm(a[:, None] - b, axis=2)
    # A border of infinities stands for "outside the table". Pair (i, j) is at [i + 1, j + 1].
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0
    for i in range(n):
        for j in range(max(0, i - window), min(m, i + window + 1)):
            cost[i + 1, j + 1] = distance[i, j] + min(cost[i, j], cost[i, j + 1], cost[i + 1, j])

    i, j = n - 1, m - 1
    path = [(i, j)]
    while i or j:
        # Of the three pairs that can come before this one, take the cheapest.
        before = [(i - 1, j - 1), (i - 1, j), (i, j - 1)]
        i, j = min(before, key=lambda pair: cost[pair[0] + 1, pair[1] + 1])
        path.append((i, j))
    return float(cost[n, m]), np.array(path[::-1])
