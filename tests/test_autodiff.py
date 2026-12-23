import numpy as np
import pytest

from mlscratch.autodiff import Tensor, cross_entropy
from mlscratch.neural_network import MLPClassifier
from mlscratch.optimisers import SGD


def numerical_gradient(f, array):
    grad = np.zeros_like(array)
    for i in np.ndindex(array.shape):
        old = array[i]
        array[i] = old + 1e-6
        up = f()
        array[i] = old - 1e-6
        down = f()
        array[i] = old
        grad[i] = (up - down) / 2e-6
    return grad


def test_the_example_in_the_docstring():
    a, b = Tensor(2.0), Tensor(3.0)
    c = a * b + a
    c.backward()
    assert c.data == 8 and a.grad == 4 and b.grad == 2


FUNCTIONS = {
    "add and multiply with broadcasting": lambda x, w, b, m: ((x * w + b) * x).sum(),
    "matrix product": lambda x, w, b, m: (x @ (m * 2) + w @ m).mean(),
    "subtract, divide and power": lambda x, w, b, m: ((x - b) ** 2 / (w * w + 1)).sum() + (1 / (b * b + 1)).sum(),
    "exp and log": lambda x, w, b, m: (x.exp() + 1).log().sum(axis=1).mean(),
    "relu": lambda x, w, b, m: ((x @ m).relu() - 2 * x.sum(axis=1, keepdims=True)).sum(),
    "sum along an axis": lambda x, w, b, m: (x.sum(axis=0) * b).sum() + (3 - x.sum(axis=1)).relu().sum(),
    "cross entropy": lambda x, w, b, m: cross_entropy(x * w + b, np.eye(3)[[0, 2, 1, 1]]),
}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_gradients_match_numerical_ones(name):
    rng = np.random.default_rng(0)
    tensors = [Tensor(rng.normal(size=shape)) for shape in [(4, 3), (1, 3), (3,), (3, 2)]]
    f = FUNCTIONS[name]
    f(*tensors).backward()
    for t in tensors:
        np.testing.assert_allclose(t.grad, numerical_gradient(lambda: f(*tensors).data, t.data), atol=1e-6)


def test_matches_the_hand_written_backpropagation():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 4))
    onehot = np.eye(3)[rng.integers(3, size=10)]
    network = MLPClassifier(hidden=(6,), l2=0.1)
    network._start(4, 3, rng)
    loss, grads = network.loss_and_gradients(X, onehot)

    w1, b1, w2, b2 = (Tensor(p) for p in network.params_)
    scores = (Tensor(X) @ w1 + b1).relu() @ w2 + b2
    ours = cross_entropy(scores, onehot) + 0.1 / 2 * ((w1 * w1).sum() + (w2 * w2).sum())
    ours.backward()
    assert ours.data == pytest.approx(loss)
    for tensor, grad in zip((w1, b1, w2, b2), grads):
        np.testing.assert_allclose(tensor.grad, grad, atol=1e-12)


def test_backward_twice_gives_the_same_gradients():
    x = Tensor([1.0, 2.0])
    y = (x * x).sum()
    y.backward()
    y.backward()
    np.testing.assert_array_equal(x.grad, [2, 4])


def test_trains_a_network_on_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    onehot = np.eye(2)[[0, 1, 1, 0]]
    rng = np.random.default_rng(0)
    params = [Tensor(rng.normal(0, 1, (2, 8))), Tensor(np.zeros(8)),
              Tensor(rng.normal(0, 0.5, (8, 2))), Tensor(np.zeros(2))]
    optimiser = SGD(learning_rate=0.5)
    for _ in range(500):
        w1, b1, w2, b2 = params
        loss = cross_entropy((Tensor(X) @ w1 + b1).relu() @ w2 + b2, onehot)
        loss.backward()
        optimiser.step([p.data for p in params], [p.grad for p in params])
    w1, b1, w2, b2 = params
    scores = (Tensor(X) @ w1 + b1).relu() @ w2 + b2
    assert loss.data < 0.05
    np.testing.assert_array_equal(scores.data.argmax(axis=1), [0, 1, 1, 0])
