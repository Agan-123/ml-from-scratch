"""Attention, the building block of transformers: a single head, then several.

The input is a sequence: one row of numbers per position, such as one per
word. Attention lets every position gather information from the others, and
it learns which others are worth looking at.

Each position makes three vectors from its own row, with three learned
weight matrices:

    query  what am I looking for?
    key    what do I contain?
    value  what do I pass on if someone looks at me?

Position i compares its query with the key of every position j. A big dot
product means a good match. Softmax turns the scores of row i into weights
that are positive and add up to 1, and the output of position i is the
weighted mean of all the values:

    scores  = Q @ K.T / sqrt(d)      one score per pair (i, j)
    weights = softmax(scores)        along each row
    output  = weights @ V

Dividing by sqrt(d), the length of each query and key, stops the scores from
growing with d. Very large scores would make softmax put all the weight on one
position, where its gradient is almost 0 and learning stalls.

A causal head only lets position i look at positions 0 to i, never ahead.
That is what a model that writes text one word at a time needs. The scores
of later positions are set to minus infinity, which softmax turns into 0.

Attention does not know where anything is. Shuffle the positions, and the
outputs are shuffled in the same way and nothing else changes. When order
matters, the position must be added to each row of the input.

Backward pass, for a loss L with known gradient dO for the output:

    dV = weights.T @ dO                     dweights = dO @ V.T
    dscores = weights * (dweights - (dweights * weights).sum(along the row))
    dQ = dscores @ K / sqrt(d)              dK = dscores.T @ Q / sqrt(d)

The middle line is the gradient of softmax. The weight matrices then get
X.T @ dQ, X.T @ dK and X.T @ dV, as in any linear layer.
"""

import numpy as np

from mlscratch.softmax_regression import softmax


class AttentionHead:
    """X has shape (sequences, positions, d_in); the output (sequences, positions, d_head).

    As in convolution.py: call forward, then backward with the gradient of
    the loss for the output. backward stores the gradients of the weight
    matrices in grads_ and returns the gradient for the input.
    """

    def __init__(self, d_in, d_head, causal=False, seed=0):
        self.causal = causal
        rng = np.random.default_rng(seed)
        # Spread 1 / sqrt(d_in) keeps the queries, keys and values about as big as the input.
        self.query, self.key, self.value = (rng.normal(0, 1 / np.sqrt(d_in), (d_in, d_head))
                                            for _ in range(3))

    @property
    def params(self):
        return [self.query, self.key, self.value]

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        Q, K, V = X @ self.query, X @ self.key, X @ self.value
        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(Q.shape[-1])
        if self.causal:
            n = X.shape[1]
            scores = np.where(np.tri(n, dtype=bool), scores, -np.inf)
        self.weights_ = softmax(scores.reshape(-1, scores.shape[-1])).reshape(scores.shape)
        self._saved = X, Q, K, V
        return self.weights_ @ V

    def backward(self, grad_out):
        X, Q, K, V = self._saved
        A = self.weights_
        dV = A.transpose(0, 2, 1) @ grad_out
        dA = grad_out @ V.transpose(0, 2, 1)
        dscores = A * (dA - (dA * A).sum(axis=-1, keepdims=True)) / np.sqrt(Q.shape[-1])
        dQ = dscores @ K
        dK = dscores.transpose(0, 2, 1) @ Q
        # Sum over the sequences, as a linear layer sums over its rows.
        self.grads_ = [np.einsum("spi,spo->io", X, d) for d in (dQ, dK, dV)]
        return dQ @ self.query.T + dK @ self.key.T + dV @ self.value.T


class MultiHeadAttention:
    """Several attention heads side by side, each free to look somewhere else.

    One head gives each position a single weighted mean. If it has to look at
    two places, it must blend what it finds there. On small tasks that can
    still work, because the size of each share carries information too. But
    with several heads there is no need to blend: each brings back its own
    answer. The answers are put next to each other, and a last weight matrix
    mixes them:

        output = [head 1, head 2, ...] @ mix

    Each head works with d_model / heads numbers, so all heads together cost
    about as much as one big head. The output has the same shape as the input,
    (sequences, positions, d_model), so these layers can be stacked.
    """

    def __init__(self, d_model, heads, causal=False, seed=0):
        if heads < 1 or d_model % heads:
            raise ValueError("d_model must be a multiple of heads")
        # Each head needs its own seed, so that the heads start out different
        # and can learn to look at different things.
        self.heads = [AttentionHead(d_model, d_model // heads, causal, seed=(seed, h)) for h in range(heads)]
        self.mix = np.random.default_rng((seed, heads)).normal(0, 1 / np.sqrt(d_model), (d_model, d_model))

    @property
    def params(self):
        return [p for head in self.heads for p in head.params] + [self.mix]

    def forward(self, X):
        self._joined = np.concatenate([head.forward(X) for head in self.heads], axis=-1)
        return self._joined @ self.mix

    def backward(self, grad_out):
        # Each head gets the part of the error that belongs to its own columns.
        parts = np.split(grad_out @ self.mix.T, len(self.heads), axis=-1)
        grad_X = sum(head.backward(part) for head, part in zip(self.heads, parts))
        grad_mix = np.einsum("spi,spo->io", self._joined, grad_out)
        self.grads_ = [g for head in self.heads for g in head.grads_] + [grad_mix]
        return grad_X
