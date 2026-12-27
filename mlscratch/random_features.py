"""Random Fourier features: the power of a kernel for data with many rows.

A kernel method compares every row with every other row. For 100,000 rows that
is a table of 10 billion numbers, or 80 gigabytes. Yet the RBF kernel

    K(x, z) = exp(-gamma * |x - z| ** 2)

equals a dot product in a space with infinitely many columns (kernel_svm.py).
What if we picked a few hundred of those columns at random, and really made
them? Then the table is not needed, and any fast linear model will do.

It works because the RBF kernel is an average of waves. Draw a direction w from
a bell curve with spread sqrt(2 * gamma), and a shift b between 0 and 2 pi:

    the mean of  2 * cos(w . x + b) * cos(w . z + b)  over all w and b  is  K(x, z)

So draw a number of waves, and let each one make a column:

    column j of x = sqrt(2 / waves) * cos(w[j] . x + b[j])

The dot product of two such rows is the mean over the waves we drew, and that
is close to K(x, z). The typical error falls with the square root of the number
of waves: four times as many waves halve it. It does not depend on the number
of rows.

A large gamma gives large w, so quick waves that can follow small details. A
small gamma gives slow waves and smooth models. gamma means the same as it does
for the kernel.
"""

import numpy as np


class RandomFourierFeatures:
    """Use it like a scaler: fit on the training rows, then transform any rows.

    gamma=None uses 1 / (columns * variance of X), as in KernelSVM.
    """

    def __init__(self, waves=300, gamma=None, seed=0):
        if waves < 1:
            raise ValueError("waves must be at least 1")
        if gamma is not None and gamma <= 0:
            raise ValueError("gamma must be above 0")
        self.waves = waves
        self.gamma = gamma
        self.seed = seed

    def fit(self, X):
        """Only the number of columns is used, and their variance if gamma is None."""
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        variance = X.var()
        self.gamma_ = self.gamma or (1 / (X.shape[1] * variance) if variance else 1.0)
        self.directions_ = rng.normal(0, np.sqrt(2 * self.gamma_), (X.shape[1], self.waves))
        self.shifts_ = rng.uniform(0, 2 * np.pi, self.waves)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.sqrt(2 / self.waves) * np.cos(X @ self.directions_ + self.shifts_)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
