"""A recurrent layer: a network with a memory, for data that comes in order.

A plain network sees all its input at once. A recurrent layer reads a sequence
one step at a time and keeps a memory, a row of numbers h. At every step it
mixes what it sees now with what it remembers:

    h[t] = tanh(x[t] @ into + h[t - 1] @ again + bias)

The same three parameters are used at every step, so the layer can read
sequences of any length. tanh keeps the memory between -1 and 1.

Backpropagation through time finds the gradients. Unroll the loop, and it is
a tall network with one layer per step, all sharing their weights. So walk
back from the last step to the first. The error of h[t] has two sources: the
output at step t, and the next step, which used h[t] as its memory:

    error at h[t] = (gradient of output t) + inner[t + 1] @ again.T
    inner[t]      = (error at h[t]) * (1 - h[t]^2)        the slope of tanh

Because the weights are shared, their gradients are summed over all steps.

The weak point is in the first line. To reach a step that is 50 steps back,
the error is multiplied by again.T, and by slopes of at most 1, 50 times. If
that usually shrinks it, it vanishes, and the layer cannot learn that an
early step mattered. If it usually grows, it explodes, and one update can
ruin the weights. Two simple remedies are used here:

- `again` starts as an orthogonal matrix: it turns the memory around without
  making it longer or shorter.
- clip_gradients scales the gradients down when together they are too long.

They help, but do not cure it: the slopes of tanh still shrink the error.
Attention (attention.py) avoids the problem by looking back in one jump.
"""

import numpy as np


def clip_gradients(grads, longest=1.0):
    """Scale all gradients by one factor, so that their joint length is at most `longest`.

    One factor for all keeps the direction of the step and only shortens it.
    """
    length = np.sqrt(sum((g**2).sum() for g in grads))
    return [g * longest / length for g in grads] if length > longest else list(grads)


class RecurrentLayer:
    """X has shape (sequences, steps, d_in); the output (sequences, steps, size).

    The output is the memory after every step. For one answer per sequence,
    use the last step. As in attention.py: call forward, then backward with
    the gradient of the loss for the output. The gradients of params end up
    in grads_, and backward returns the gradient for the input.
    """

    def __init__(self, d_in, size, seed=0):
        rng = np.random.default_rng(seed)
        self.into = rng.normal(0, 1 / np.sqrt(d_in), (d_in, size))
        self.again = np.linalg.qr(rng.normal(size=(size, size)))[0]
        self.bias = np.zeros(size)

    @property
    def params(self):
        return [self.into, self.again, self.bias]

    def forward(self, X):
        self._X = X = np.asarray(X, dtype=float)
        memory = np.zeros((len(X), X.shape[1] + 1, len(self.bias)))  # memory[:, 0] is empty
        for t in range(X.shape[1]):
            memory[:, t + 1] = np.tanh(X[:, t] @ self.into + memory[:, t] @ self.again + self.bias)
        self._memory = memory
        return memory[:, 1:]

    def backward(self, grad_out):
        inner = np.zeros_like(grad_out, dtype=float)
        later = 0.0  # the error that comes back from the next step
        for t in reversed(range(grad_out.shape[1])):
            inner[:, t] = (grad_out[:, t] + later) * (1 - self._memory[:, t + 1] ** 2)
            later = inner[:, t] @ self.again.T
        # Sum over the sequences and the steps.
        self.grads_ = [np.einsum("sti,sto->io", self._X, inner),
                       np.einsum("sti,sto->io", self._memory[:, :-1], inner), inner.sum(axis=(0, 1))]
        return inner @ self.into.T
