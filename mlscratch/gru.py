"""A gated recurrent unit (GRU): a memory that can choose to keep what it knows.

The plain recurrent layer (recurrent.py) writes its whole memory anew at every
step. Old news is squeezed through tanh again and again, and on the way back so
is the error: it shrinks at every step, until nothing is left to learn from.

A GRU has gates. A gate is a row of numbers between 0 and 1, one for each
number in the memory, worked out from the input and the memory itself:

    keep   = sigmoid(x[t] @ into_k + h[t - 1] @ again_k + bias_k)
    use    = sigmoid(x[t] @ into_u + h[t - 1] @ again_u + bias_u)
    new    = tanh(x[t] @ into_n + (use * h[t - 1]) @ again_n + bias_n)
    h[t]   = keep * h[t - 1] + (1 - keep) * new

    keep  how much of the old memory stays. 1 means: change nothing.
    use   how much of the old memory may have a say in the new one.

The last line is what matters. Where keep is near 1, the memory is copied, not
calculated again. So the error goes back through a plain copy too: it is
multiplied by keep, which can stay near 1 for as long as needed, and not by a
weight matrix and the slope of tanh. An early step can then be blamed for a
mistake made much later.

The gates are learned like everything else. At first the layer knows nothing
about what is worth keeping, so the bias of the keep gate starts above 0
(keep_bias). The memory then holds on to things from the beginning, and the
error can reach the early steps before anything has been learned.

Books often swap the roles of keep and 1 - keep, and call the gates "update"
and "reset". The other well-known layer of this kind, the LSTM, has three gates
and two memories, and works for the same reason.
"""

import numpy as np

from mlscratch.logistic_regression import sigmoid


class GRULayer:
    """X has shape (sequences, steps, d_in); the output (sequences, steps, size).

    It is used just like RecurrentLayer: forward, then backward with the
    gradient of the loss for the output. The three sets of weights lie side by
    side in each parameter, in the order keep, use, new.
    """

    def __init__(self, d_in, size, keep_bias=1.0, seed=0):
        rng = np.random.default_rng(seed)
        self.size = size
        self.into = rng.normal(0, 1 / np.sqrt(d_in), (d_in, 3 * size))
        self.again = np.hstack([np.linalg.qr(rng.normal(size=(size, size)))[0] for _ in range(3)])
        self.bias = np.zeros(3 * size)
        self.bias[:size] = keep_bias

    @property
    def params(self):
        return [self.into, self.again, self.bias]

    def forward(self, X):
        self._X = X = np.asarray(X, dtype=float)
        n, steps, size = len(X), X.shape[1], self.size
        gates = 2 * size  # the first columns belong to the two gates, the rest to new
        memory = np.zeros((n, steps + 1, size))  # memory[:, 0] is empty
        self._keep, self._use, self._new = (np.zeros((n, steps, size)) for _ in range(3))
        from_input = X @ self.into + self.bias
        for t in range(steps):
            h = memory[:, t]
            both = sigmoid(from_input[:, t, :gates] + h @ self.again[:, :gates])
            keep, use = both[:, :size], both[:, size:]
            new = np.tanh(from_input[:, t, gates:] + (use * h) @ self.again[:, gates:])
            memory[:, t + 1] = keep * h + (1 - keep) * new
            self._keep[:, t], self._use[:, t], self._new[:, t] = keep, use, new
        self._memory = memory
        return memory[:, 1:]

    def backward(self, grad_out):
        size, gates = self.size, 2 * self.size
        inner = np.zeros((*grad_out.shape[:2], 3 * size))  # the error inside each sigmoid and tanh
        later = 0.0  # the error that comes back from the next step
        for t in reversed(range(grad_out.shape[1])):
            h, keep, use, new = self._memory[:, t], self._keep[:, t], self._use[:, t], self._new[:, t]
            error = grad_out[:, t] + later
            in_new = error * (1 - keep) * (1 - new**2)
            in_keep = error * (h - new) * keep * (1 - keep)
            at_used = in_new @ self.again[:, gates:].T  # the error at use * h
            in_use = at_used * h * use * (1 - use)
            inner[:, t] = np.hstack([in_keep, in_use, in_new])
            # Four ways lead back to h: the plain copy, the new memory, and the two gates.
            later = error * keep + at_used * use + inner[:, t, :gates] @ self.again[:, :gates].T
        before = self._memory[:, :-1]
        self.grads_ = [
            np.einsum("sti,sto->io", self._X, inner),
            np.hstack([np.einsum("sti,sto->io", before, inner[..., :gates]),
                       np.einsum("sti,sto->io", self._use * before, inner[..., gates:])]),
            inner.sum(axis=(0, 1)),
        ]
        return inner @ self.into.T
