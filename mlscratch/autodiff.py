"""A tiny automatic differentiation engine.

In neural_network.py and convolution.py we worked out every gradient by hand.
That is fine for one model, but slow and easy to get wrong. Libraries such as
PyTorch do it automatically, and this short file shows how.

A Tensor holds a NumPy array. Every calculation with Tensors gives a new
Tensor that remembers which Tensors it was made from, and how to send a
gradient back to them. So a calculation builds a graph as it runs:

    a = Tensor(2.0)
    b = Tensor(3.0)
    c = a * b + a          c remembers (a * b) and a; a * b remembers a and b

c.backward() then walks that graph from the end to the start, which is called
reverse mode. Each step uses the chain rule: if c depends on x, and x on a,
then (c grad of a) = (c grad of x) * (x grad of a). When a Tensor is used in
several places, as a is above, the gradients from every place are added up:

    a.grad = b + 1 = 4     b.grad = a = 2

Each operation needs only its own local rule. For example, for out = x * y:

    x.grad += out.grad * y        y.grad += out.grad * x

Broadcasting. NumPy lets a (3,) bias be added to a (5, 3) array, as if the
bias were copied into all 5 rows. Each copy then gets its own gradient, so the
gradient of the bias is their sum over the rows.
"""

import numpy as np


def _unbroadcast(grad, shape):
    """Sum grad over the axes that broadcasting added or stretched."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, parents=()):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self._parents = parents
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor({self.data})"

    # ---- operations: each one sets how to send its gradient back ----

    def __add__(self, other):
        other = _tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def backward():
            self.grad += _unbroadcast(out.grad, self.shape)
            other.grad += _unbroadcast(out.grad, other.shape)

        out._backward = backward
        return out

    def __mul__(self, other):
        other = _tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def backward():
            self.grad += _unbroadcast(out.grad * other.data, self.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.shape)

        out._backward = backward
        return out

    def __pow__(self, power):
        """Only a plain number as the power, such as x ** 2 or x ** -1."""
        out = Tensor(self.data**power, (self,))

        def backward():
            self.grad += out.grad * power * self.data ** (power - 1)

        out._backward = backward
        return out

    def __matmul__(self, other):
        """Matrix product of two 2-dimensional Tensors."""
        other = _tensor(other)
        out = Tensor(self.data @ other.data, (self, other))

        def backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,))

        def backward():
            self.grad += out.grad * (self.data > 0)

        out._backward = backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data), (self,))

        def backward():
            self.grad += out.grad * out.data  # exp is its own slope

        out._backward = backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), (self,))

        def backward():
            self.grad += out.grad / self.data

        out._backward = backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def backward():
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            # Every summed number moved the total by the same amount.
            self.grad += np.broadcast_to(grad, self.shape)

        out._backward = backward
        return out

    # ---- operations built from the ones above, so they need no rule ----

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-_tensor(other))

    def __truediv__(self, other):
        return self * _tensor(other) ** -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return _tensor(other) - self

    def __rtruediv__(self, other):
        return _tensor(other) / self

    def mean(self):
        return self.sum() / self.data.size

    # ---- the backward pass ----

    def backward(self):
        """Fill in .grad of every Tensor this one was calculated from.

        A Tensor must send its gradient back only after it has received all
        of it, so the graph is put in topological order first: every Tensor
        comes after all the Tensors it was made from. Old gradients are reset
        to 0 first, so calling backward again does not add them up twice.
        """
        order, seen = [], set()

        def visit(tensor):
            if id(tensor) not in seen:
                seen.add(id(tensor))
                for parent in tensor._parents:
                    visit(parent)
                order.append(tensor)

        visit(self)
        for tensor in order:
            tensor.grad = np.zeros_like(tensor.data)
        self.grad = np.ones_like(self.data)
        for tensor in reversed(order):
            tensor._backward()


def _tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def cross_entropy(scores, onehot):
    """Mean cross-entropy of softmax(scores), built only from the operations above.

    Subtracting each row's largest score keeps exp from overflowing. It does
    not change the answer, so that number is used as a plain constant.
    """
    onehot = np.asarray(onehot, dtype=float)
    shift = Tensor(scores.data.max(axis=1, keepdims=True))
    shifted = scores - shift
    log_proba = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
    return -(log_proba * onehot).sum() / len(onehot)
