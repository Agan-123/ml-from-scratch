"""A variational autoencoder: an autoencoder that can make up new rows.

An autoencoder (autoencoder.py) can turn any code into a row. So why not pick a random
code, and get a new row? Because nobody told it where to put the codes. They may lie
far from 0, in odd shapes with holes in between, and a code from a hole gives nonsense.

The variational autoencoder changes two things:

    1. The encoder does not give one code, but a small cloud: a mean and a variance for
       every code number. The decoder gets a random point from that cloud. It must
       rebuild the row from any point in it, so nearby codes must give similar rows.
    2. Every cloud pays for being different from the standard bell curve, with mean 0
       and variance 1. So together the clouds fill the area around 0 without big holes.

Now a random code from the standard bell curve lands where the decoder knows its way.
The loss for one row is

    sum((row - rebuilt) ** 2) / (2 * spread ** 2)              rebuild the row
    + sum(mean ** 2 + variance - 1 - log(variance)) / 2        stay near the bell curve

The second part is called the Kullback-Leibler divergence. It is 0 if the mean is 0 and
the variance is 1, but then the code says nothing about the row. The two parts pull in
opposite directions, and `spread` decides who wins: it says how far a real row may lie
from the rebuilt one. If it is small, rebuilding counts for more.

One trick is needed for backpropagation. You cannot take the gradient of "draw a random
number". So draw the luck first, and then calculate with it:

    code = mean + sqrt(variance) * luck,   luck from the standard bell curve

For a given luck, this is ordinary arithmetic, and the chain rule goes through it. The
encoder gives log(variance) instead of the variance, as that may be any number.
"""

import numpy as np

from mlscratch.autoencoder import Autoencoder
from mlscratch.optimisers import make_optimiser


class VariationalAutoencoder(Autoencoder):
    """The options are those of Autoencoder, with spread instead of noise.

    transform gives the mean of every cloud. losses_ holds the mean loss of each pass."""

    def __init__(self, code=2, hidden=(32,), learning_rate=0.001, epochs=100, batch_size=32,
                 optimiser="adam", spread=0.1, seed=0):
        super().__init__(code, hidden, learning_rate, epochs, batch_size, optimiser, seed=seed)
        if spread <= 0:
            raise ValueError("spread must be above 0")
        self.spread = spread

    def _shapes(self, n_columns):
        shapes = super()._shapes(n_columns)
        rows, _ = shapes[self._middle - 1]
        shapes[self._middle - 1] = (rows, 2 * self.code)  # a mean and a log variance for each number
        return shapes

    def clouds(self, X):
        """The mean and the variance of the code of every row."""
        out = self._run(X, 0, self._middle)[-1]
        return out[:, : self.code], np.exp(out[:, self.code :])

    def transform(self, X):
        return self.clouds(X)[0]

    def loss_and_gradients(self, X, luck):
        """luck has a random number for every row and code number."""
        n = len(X)
        down = self._run(X, 0, self._middle)
        mean, log_variance = down[-1][:, : self.code], down[-1][:, self.code :]
        variance = np.exp(log_variance)
        up = self._run(mean + np.sqrt(variance) * luck, self._middle, 2 * self._middle)
        difference = up[-1] - down[0]
        rebuild = np.sum(difference**2) / (2 * self.spread**2)
        stay_near = np.sum(mean**2 + variance - 1 - log_variance) / 2

        grads = [None] * len(self.params_)
        error = self._back(up, difference / (self.spread**2 * n), self._middle, grads)
        for_mean = error + mean / n
        for_log_variance = error * np.sqrt(variance) * luck / 2 + (variance - 1) / (2 * n)
        self._back(down, np.column_stack([for_mean, for_log_variance]), 0, grads)
        return float((rebuild + stay_near) / n), grads

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        self._start(X.shape[1], rng)
        optimiser = make_optimiser(self.optimiser, self.learning_rate)
        self.losses_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(X))
            total = 0.0
            for start in range(0, len(X), self.batch_size):
                batch = X[order[start : start + self.batch_size]]
                loss, grads = self.loss_and_gradients(batch, rng.normal(size=(len(batch), self.code)))
                optimiser.step(self.params_, grads)
                total += loss * len(batch)
            self.losses_.append(total / len(X))
        return self

    def sample(self, n, seed=0):
        """n new rows, from random codes. They are the decoder's best guess for each code,
        without the noise that real rows have around it."""
        return self.inverse_transform(np.random.default_rng(seed).normal(size=(n, self.code)))
