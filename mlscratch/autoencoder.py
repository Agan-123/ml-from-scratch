"""An autoencoder: a network that learns to compress, without any labels.

The network has one task: give back its own input. That would be easy, if the
data did not have to pass through a narrow layer in the middle:

    64 pixels -> 32 units -> 2 numbers -> 32 units -> 64 pixels
                 encoder      the code     decoder

Only what fits in the code can be used to rebuild the input. So the network
must find out what the rows have in common, which the decoder can know by
heart, and what makes each row different, which must go into the code.

The loss is the mean squared difference between the input and the output, and
backpropagation works as in neural_network.py. The hidden layers use ReLU. The
code and the output do not, because they must be free to be any number.

Compare PCA (pca.py), which also squeezes rows into a few numbers. PCA can
only use straight directions. Without hidden layers an autoencoder can do no
better: its lowest possible error is that of PCA. With hidden layers it can
follow the data around bends, so the same number of code numbers can hold
more. The price is that it needs many small steps where PCA has an exact
answer, and that with little data it can learn the rows by heart.

With `noise` above 0 it learns to clean instead of to copy. Every batch gets
fresh random noise, but the target stays the clean row. The network never sees
the same noise twice, so all it can learn is what clean rows look like, and to
move its input towards that. This is called a denoising autoencoder. Afterwards
reconstruct(X) returns cleaned rows.
"""

import numpy as np

from mlscratch.optimisers import make_optimiser


class Autoencoder:
    """code is the number of values in the middle, and hidden the sizes of the
    layers before it. The decoder has the same layers in reverse order.
    Columns should have similar scales, as every column counts equally.

    noise is the spread of the random numbers added to the input in training.
    losses_ holds the error on the rows as they are, without added noise."""

    def __init__(self, code=2, hidden=(32,), learning_rate=0.001, epochs=100, batch_size=32,
                 optimiser="adam", noise=0.0, seed=0):
        if code < 1:
            raise ValueError("code must be at least 1")
        if noise < 0:
            raise ValueError("noise must be 0 or more")
        self.code = code
        self.hidden = tuple(hidden)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.optimiser = optimiser
        self.noise = noise
        self.seed = seed

    def _shapes(self, n_columns):
        """The number of inputs and outputs of every layer."""
        sizes = (n_columns, *self.hidden, self.code, *self.hidden[::-1], n_columns)
        return list(zip(sizes[:-1], sizes[1:]))

    def _start(self, n_columns, rng):
        self._middle = len(self.hidden) + 1  # the number of layers in the encoder
        self.params_ = []
        for layer, (a, b) in enumerate(self._shapes(n_columns)):
            # ReLU throws half of the signal away, so its layers start twice as strong.
            strength = 2 if self._bends(layer) else 1
            self.params_ += [rng.normal(0, np.sqrt(strength / a), (a, b)), np.zeros(b)]

    def _bends(self, layer):
        """ReLU after every layer, except the ones that give the code and the output."""
        return layer not in (self._middle - 1, 2 * self._middle - 1)

    def _run(self, X, first, last):
        """The input of layers first to last - 1, and then the output of the last one."""
        steps = [np.asarray(X, dtype=float)]
        for layer in range(first, last):
            out = steps[-1] @ self.params_[2 * layer] + self.params_[2 * layer + 1]
            steps.append(np.maximum(0, out) if self._bends(layer) else out)
        return steps

    def loss_and_gradients(self, X, target=None):
        """The target is what the output should be: X itself, unless you give another."""
        steps = self._run(X, 0, 2 * self._middle)
        difference = steps[-1] - (steps[0] if target is None else target)
        grads = [None] * len(self.params_)
        self._back(steps, 2 * difference / difference.size, 0, grads)
        return float(np.mean(difference**2)), grads

    def _back(self, steps, error, first, grads):
        """Backpropagation through the layers that _run went through, from layer `first` on.
        Fills in their gradients, and returns the error for the input."""
        for i in reversed(range(len(steps) - 1)):
            layer = first + i
            if self._bends(layer):
                error = error * (steps[i + 1] > 0)
            grads[2 * layer] = steps[i].T @ error
            grads[2 * layer + 1] = error.sum(axis=0)
            error = error @ self.params_[2 * layer].T
        return error

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        self._start(X.shape[1], rng)
        optimiser = make_optimiser(self.optimiser, self.learning_rate)
        self.losses_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                clean = X[order[start : start + self.batch_size]]
                seen = clean + rng.normal(0, self.noise, clean.shape) if self.noise else clean
                _, grads = self.loss_and_gradients(seen, clean)
                optimiser.step(self.params_, grads)
            self.losses_.append(float(np.mean((self.reconstruct(X) - X) ** 2)))
        return self

    def transform(self, X):
        """The code of every row."""
        return self._run(X, 0, self._middle)[-1]

    def inverse_transform(self, Z):
        """Rows rebuilt from codes. The codes may be made up, too."""
        return self._run(Z, self._middle, 2 * self._middle)[-1]

    def reconstruct(self, X):
        return self.inverse_transform(self.transform(X))
