import numpy as np

from mlscratch.gru import GRULayer
from mlscratch.optimisers import Adam
from mlscratch.recurrent import RecurrentLayer, clip_gradients
from mlscratch.softmax_regression import softmax


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def test_two_steps_by_hand():
    layer = GRULayer(1, 1)
    layer.into[:], layer.again[:], layer.bias[:] = [[1, 2, 3]], [[0.5, -1, 2]], [0.1, 0.2, 0.3]
    out = layer.forward([[[1.0], [-1.0]]])
    # The memory starts empty, so in step 1 only the input counts.
    first = (1 - sigmoid(1.1)) * np.tanh(3.3)
    keep, use = sigmoid(-1 + 0.5 * first + 0.1), sigmoid(-2 - first + 0.2)
    second = keep * first + (1 - keep) * np.tanh(-3 + 2 * use * first + 0.3)
    np.testing.assert_allclose(out[0, :, 0], [first, second])


def test_backward_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 5, 3))
    layer = GRULayer(3, 4)
    layer.bias += rng.normal(0, 0.3, 12)
    out_grad = rng.normal(size=(2, 5, 4))

    def loss():
        return (layer.forward(X) * out_grad).sum()

    loss()
    grad_X = layer.backward(out_grad)
    for array, grad in [*zip(layer.params, layer.grads_), (X, grad_X)]:
        numerical = np.zeros_like(array)
        for i in np.ndindex(array.shape):
            old = array[i]
            array[i] = old + 1e-6
            up = loss()
            array[i] = old - 1e-6
            down = loss()
            array[i] = old
            numerical[i] = (up - down) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-7)


def test_with_the_keep_gate_open_the_memory_stays():
    layer = GRULayer(2, 6)
    X = np.random.default_rng(1).normal(size=(3, 60, 2))
    X[:, 0] *= 10
    layer.into[:, :6] = 0
    layer.into[0, :6] = -5  # the first column decides: a large value lets news in
    X[:, 0, 0], X[:, 1:, 0] = 5, -5
    layer.bias[:6] = 0
    out = layer.forward(X)
    assert np.abs(out[:, 0]).max() > 0.5
    np.testing.assert_allclose(out[:, -1], out[:, 0], atol=1e-6)


def test_the_error_gets_further_back_than_in_a_plain_layer():
    X = np.random.default_rng(2).normal(size=(20, 50, 4))
    last_step_only = np.zeros((20, 50, 16))
    last_step_only[:, -1] = 1
    left = {}
    for name, layer in [("plain", RecurrentLayer(4, 16)), ("gated", GRULayer(4, 16, keep_bias=4))]:
        layer.forward(X)
        size = np.linalg.norm(layer.backward(last_step_only), axis=(0, 2))
        left[name] = size[0] / size[-1]
    assert left["gated"] > 0.05
    assert left["plain"] < left["gated"] / 1000


def test_learns_to_remember_the_first_step():
    """Which of two values came first, 25 steps ago? All later steps are noise."""
    rng = np.random.default_rng(0)
    layer, readout = GRULayer(1, 12, keep_bias=3), rng.normal(0, 0.3, (12, 2))
    optimiser = Adam(learning_rate=0.01)

    def batch(n):
        bits = rng.integers(2, size=(n, 25))
        return bits[:, :, None] * 2.0 - 1, bits[:, 0]

    for _ in range(300):
        X, first = batch(64)
        last = layer.forward(X)[:, -1]
        error = (softmax(last @ readout) - np.eye(2)[first]) / 64
        grad = np.zeros((64, 25, 12))
        grad[:, -1] = error @ readout.T
        layer.backward(grad)
        optimiser.step(layer.params + [readout], clip_gradients(layer.grads_ + [last.T @ error]))

    X, first = batch(500)
    assert np.mean((layer.forward(X)[:, -1] @ readout).argmax(axis=1) == first) > 0.95
