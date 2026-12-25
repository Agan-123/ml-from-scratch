"""Isotonic regression: the best fit that never goes down.

Sometimes all we know is the direction: a higher x never means a lower y.
Isotonic regression finds the rising staircase with the smallest squared
error, without assuming a straight line or any other shape.

The method is called pool adjacent violators. Go through the points from the
smallest x to the largest, and give each its own step at height y. If a new
step is lower than the one before it, the pair breaks the rule. The best
repair is to pool the two into one step at their mean. The pooled step may
now be lower than the one before that, so keep pooling backwards until the
staircase rises again.

    y = 1  3  2  4        3 and 2 break the rule
        1  2.5  2.5  4    pooled into their mean

An important use is making probabilities honest. A classifier may rank rows
well, yet say 99 % when it is right only 80 % of the time. Fit this model
with x = the classifier's probability and y = the true answer (0 or 1), and it
learns what each probability is really worth. The order of the rows stays the
same, apart from new ties. Use rows that the classifier was not trained on:
on its own training rows it looks better than it is.
calibration_curve in metrics.py shows how honest the probabilities are.
"""

import numpy as np


class IsotonicRegression:
    def fit(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape or not len(x):
            raise ValueError("x and y must be two lists of the same length, with at least one value")
        # Rows with the same x must get the same answer, so start from their mean.
        self.x_, codes = np.unique(x, return_inverse=True)
        counts = np.bincount(codes)
        means = np.bincount(codes, weights=y) / counts

        steps = []  # each step: [height, number of rows, number of distinct x values]
        for mean, count in zip(means, counts):
            steps.append([mean, count, 1])
            while len(steps) > 1 and steps[-2][0] >= steps[-1][0]:
                height, rows, width = steps.pop()
                before = steps[-1]
                before[0] = (before[0] * before[1] + height * rows) / (before[1] + rows)
                before[1] += rows
                before[2] += width
        self.y_ = np.repeat([s[0] for s in steps], [s[2] for s in steps])
        return self

    def predict(self, x):
        """Between two known x values, draw a straight line. Outside the known
        range, repeat the first or the last height."""
        return np.interp(np.asarray(x, dtype=float), self.x_, self.y_)
