"""A transformer block: attention, then a small network, with two tricks for stability.

Language models are tall stacks of the same block. A block has two parts:

    attention      positions exchange information (attention.py)
    feed-forward   a small ReLU network that every position goes through on
                   its own, to work on what it just gathered

Two tricks make it possible to stack many blocks:

Residual connections. Each part does not replace its input, it adds to it:

    X = X + attention(norm(X))
    X = X + feed_forward(norm(X))

Going backwards, the gradient of a sum passes through unchanged. So even the
lowest block gets a clear error signal, however tall the stack is.

Layer normalisation. The sums can grow with every block, so each part first
rescales its input. For each position, over the numbers in its own row:

    z   = (x - mean) / sqrt(variance + a tiny number)
    out = scale * z + shift

This looks like batch normalisation (neural_network.py), turned on its side.
Batch normalisation measures one unit over many rows, so a row's result
depends on the others in the batch, and predicting needs running averages.
Layer normalisation measures one row over all its units. Nothing depends on
the batch, so training and predicting work in exactly the same way.

Backward pass of the normalisation, where e is the error for z and each mean
is over the numbers of one row:

    error for x = (e - mean(e) - z * mean(e * z)) / sqrt(variance + tiny)
"""

import numpy as np

from mlscratch.attention import MultiHeadAttention


class LayerNorm:
    def __init__(self, size):
        self.scale, self.shift = np.ones(size), np.zeros(size)

    @property
    def params(self):
        return [self.scale, self.shift]

    def forward(self, X):
        self._spread = np.sqrt(X.var(axis=-1, keepdims=True) + 1e-5)
        self._z = (X - X.mean(axis=-1, keepdims=True)) / self._spread
        return self.scale * self._z + self.shift

    def backward(self, grad_out):
        z = self._z
        all_but_last = tuple(range(grad_out.ndim - 1))
        self.grads_ = [(grad_out * z).sum(axis=all_but_last), grad_out.sum(axis=all_but_last)]
        e = grad_out * self.scale
        e = e - e.mean(axis=-1, keepdims=True) - z * (e * z).mean(axis=-1, keepdims=True)
        return e / self._spread


class FeedForward:
    """One hidden ReLU layer. Every position goes through it separately."""

    def __init__(self, d_model, hidden, seed=0):
        rng = np.random.default_rng(seed)
        self.into, self.bias = rng.normal(0, np.sqrt(2 / d_model), (d_model, hidden)), np.zeros(hidden)
        self.out, self.out_bias = rng.normal(0, 1 / np.sqrt(hidden), (hidden, d_model)), np.zeros(d_model)

    @property
    def params(self):
        return [self.into, self.bias, self.out, self.out_bias]

    def forward(self, X):
        self._X = X
        self._hidden = np.maximum(0, X @ self.into + self.bias)
        return self._hidden @ self.out + self.out_bias

    def backward(self, grad_out):
        error = (grad_out @ self.out.T) * (self._hidden > 0)
        self.grads_ = [np.einsum("spi,spo->io", self._X, error), error.sum(axis=(0, 1)),
                       np.einsum("spi,spo->io", self._hidden, grad_out), grad_out.sum(axis=(0, 1))]
        return error @ self.into.T


class TransformerBlock:
    """X and the output both have shape (sequences, positions, d_model).

    hidden is the size of the feed-forward layer, 4 * d_model by default.
    As with the other layers: call forward, then backward with the gradient
    of the loss for the output. The gradients of params end up in grads_.
    """

    def __init__(self, d_model, heads, hidden=None, causal=False, seed=0):
        self.norm1, self.norm2 = LayerNorm(d_model), LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, heads, causal, seed)
        self.feed_forward = FeedForward(d_model, hidden or 4 * d_model, seed)
        self._parts = [self.norm1, self.attention, self.norm2, self.feed_forward]

    @property
    def params(self):
        return [p for part in self._parts for p in part.params]

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        X = X + self.attention.forward(self.norm1.forward(X))
        return X + self.feed_forward.forward(self.norm2.forward(X))

    def backward(self, grad_out):
        # The error takes both roads of each sum: straight on, and through the part.
        grad = grad_out + self.norm2.backward(self.feed_forward.backward(grad_out))
        grad = grad + self.norm1.backward(self.attention.backward(grad))
        self.grads_ = [g for part in self._parts for g in part.grads_]
        return grad
