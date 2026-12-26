import numpy as np

from mlscratch.optimisers import Adam
from mlscratch.recurrent import RecurrentLayer, clip_gradients
from mlscratch.softmax_regression import softmax


def test_two_steps_by_hand():
    layer = RecurrentLayer(1, 1)
    layer.into[:], layer.again[:], layer.bias[:] = 2, 0.5, 0.1
    out = layer.forward([[[1.0], [-1.0]]])
    first = np.tanh(2.1)
    np.testing.assert_allclose(out[0, :, 0], [first, np.tanh(-2 + 0.5 * first + 0.1)])


def test_backward_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 5, 3))
    layer = RecurrentLayer(3, 4)
    layer.bias += rng.normal(0, 0.3, 4)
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


def test_a_step_changes_the_future_but_not_the_past():
    X = np.random.default_rng(1).normal(size=(1, 6, 3))
    changed = X.copy()
    changed[0, 3] += 1
    layer = RecurrentLayer(3, 8)
    before, after = layer.forward(X), layer.forward(changed)
    np.testing.assert_array_equal(before[0, :3], after[0, :3])
    assert (np.abs(before[0, 3:] - after[0, 3:]).max(axis=1) > 1e-3).all()


def test_the_error_vanishes_or_explodes_on_its_way_back():
    X = np.zeros((1, 40, 2))  # the memory stays 0, where the slope of tanh is 1
    last_step_only = np.zeros((1, 40, 8))
    last_step_only[0, -1] = 1
    sizes = {}
    for stretch in (0.8, 1.0, 1.2):
        layer = RecurrentLayer(2, 8)
        layer.again *= stretch
        layer.forward(X)
        grad = np.linalg.norm(layer.backward(last_step_only)[0], axis=1)
        sizes[stretch] = grad[0] / grad[-1]
    assert sizes[0.8] < 1e-3 and 0.1 < sizes[1.0] < 10 and sizes[1.2] > 1e2


def test_clipping_shortens_long_gradients_and_leaves_short_ones():
    grads = [np.array([3.0, 0.0]), np.array([[4.0]])]  # joint length 5
    clipped = clip_gradients(grads, longest=1)
    np.testing.assert_allclose(clipped[0], [0.6, 0])
    np.testing.assert_allclose(clipped[1], [[0.8]])
    for same, grad in zip(clip_gradients(grads, longest=10), grads):
        np.testing.assert_array_equal(same, grad)


def test_learns_to_count_odd_or_even_and_can_read_longer_sequences():
    """Is the number of ones so far odd? Every bit counts, so it needs a memory.

    It trains on 8 steps. The same rule must then hold for longer sequences.
    """
    rng = np.random.default_rng(0)
    layer, readout, shift = RecurrentLayer(1, 16), rng.normal(0, 0.3, (16, 2)), np.zeros(2)
    optimiser = Adam(learning_rate=0.01)

    def batch(n, steps):
        bits = rng.integers(2, size=(n, steps))
        return bits[:, :, None] * 2.0 - 1, (bits.cumsum(axis=1) % 2).ravel()

    for _ in range(1200):
        X, odd = batch(64, 8)
        out = layer.forward(X).reshape(-1, 16)
        error = (softmax(out @ readout + shift) - np.eye(2)[odd]) / len(odd)
        layer.backward((error @ readout.T).reshape(64, 8, 16))
        grads = clip_gradients(layer.grads_ + [out.T @ error, error.sum(axis=0)])
        optimiser.step(layer.params + [readout, shift], grads)

    for length in (8, 30):
        X, odd = batch(300, length)
        guess = (layer.forward(X).reshape(-1, 16) @ readout + shift).argmax(axis=1)
        assert np.mean(guess == odd) > 0.95
