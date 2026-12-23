import numpy as np
import pytest

from mlscratch.convolution import Conv2D


def slow_convolution(X, weights, bias, padding):
    """The plain definition, one output pixel at a time."""
    X = np.pad(X, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    n, _, h, w = X.shape
    f, _, k, _ = weights.shape
    out = np.zeros((n, f, h - k + 1, w - k + 1))
    for row in range(n):
        for filt in range(f):
            for y in range(h - k + 1):
                for x in range(w - k + 1):
                    patch = X[row, :, y : y + k, x : x + k]
                    out[row, filt, y, x] = (patch * weights[filt]).sum() + bias[filt]
    return out


@pytest.mark.parametrize("size, padding", [(3, 0), (3, 1), (2, 0), (5, 2)])
def test_matches_the_slow_definition(size, padding):
    X = np.random.default_rng(0).normal(size=(2, 3, 7, 6))
    layer = Conv2D(3, 4, size=size, padding=padding)
    layer.bias[:] = [0.1, -0.2, 0.3, 0.0]
    np.testing.assert_allclose(layer.forward(X), slow_convolution(X, layer.weights, layer.bias, padding))


def test_output_size():
    X = np.zeros((5, 1, 8, 8))
    assert Conv2D(1, 6, size=3).forward(X).shape == (5, 6, 6, 6)
    assert Conv2D(1, 6, size=3, padding=1).forward(X).shape == (5, 6, 8, 8)


@pytest.mark.parametrize("padding", [0, 1])
def test_backward_matches_numerical_gradients(padding):
    """Nudge every weight and every input pixel and compare the change in loss.

    The loss is (output * fixed random numbers).sum(), so its gradient for the
    output is exactly those numbers.
    """
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2, 2, 5, 4))
    layer = Conv2D(2, 3, size=3, padding=padding, seed=1)
    layer.bias[:] = rng.normal(size=3)
    out_grad = rng.normal(size=layer.forward(X).shape)

    def loss():
        return (layer.forward(X) * out_grad).sum()

    layer.forward(X)
    grad_X = layer.backward(out_grad)
    for array, grad in [(layer.weights, layer.grads_[0]), (layer.bias, layer.grads_[1]), (X, grad_X)]:
        numerical = np.zeros_like(array)
        for i in np.ndindex(array.shape):
            old = array[i]
            array[i] = old + 1e-6
            up = loss()
            array[i] = old - 1e-6
            down = loss()
            array[i] = old
            numerical[i] = (up - down) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-6)


def test_an_edge_filter_finds_the_edge_wherever_it_is():
    image = np.zeros((1, 1, 6, 6))
    image[..., 3:] = 1  # dark on the left, bright on the right
    layer = Conv2D(1, 1, size=3)
    layer.weights[0, 0] = [[-1, 0, 1]] * 3  # bright right of the centre, dark left
    out = layer.forward(image)[0, 0]
    # Only the windows that straddle the edge light up, in every row.
    np.testing.assert_array_equal(out, [[0, 3, 3, 0]] * 4)
    moved = np.roll(image, -2, axis=3)
    moved[..., -2:] = 1
    np.testing.assert_array_equal(layer.forward(moved)[0, 0], [[3, 0, 0, 0]] * 4)


def test_wrong_number_of_channels_is_refused():
    with pytest.raises(ValueError):
        Conv2D(3, 2).forward(np.zeros((1, 1, 5, 5)))
