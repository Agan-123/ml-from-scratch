import numpy as np
import pytest

from mlscratch.optimisers import Adam
from mlscratch.softmax_regression import softmax
from mlscratch.transformer import FeedForward, LayerNorm, TransformerBlock


@pytest.mark.parametrize("layer", [LayerNorm(4), FeedForward(4, 7), TransformerBlock(4, heads=2, hidden=6),
                                   TransformerBlock(4, heads=2, causal=True)])
def test_backward_matches_numerical_gradients(layer):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 3, 4))
    for param in layer.params:  # away from the plain starting values 0 and 1
        param += rng.normal(0, 0.1, param.shape)
    out_grad = rng.normal(size=X.shape)

    def loss():
        return (layer.forward(X) * out_grad).sum()

    loss()
    grad_X = layer.backward(out_grad)
    assert len(layer.params) == len(layer.grads_)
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
        np.testing.assert_allclose(grad, numerical, atol=1e-6)


def test_layer_norm_gives_every_row_mean_0_and_spread_1():
    X = np.random.default_rng(1).normal(50, 20, size=(3, 5, 8))
    out = LayerNorm(8).forward(X)
    np.testing.assert_allclose(out.mean(axis=-1), 0, atol=1e-9)
    np.testing.assert_allclose(out.std(axis=-1), 1, atol=1e-4)
    # A row's result does not depend on the other rows, unlike batch normalisation.
    np.testing.assert_allclose(LayerNorm(8).forward(X[:1]), out[:1])


def test_a_causal_block_never_uses_later_positions():
    X = np.random.default_rng(2).normal(size=(1, 6, 8))
    changed = X.copy()
    changed[0, 4:] += 3
    block = TransformerBlock(8, heads=2, causal=True)
    before, after = block.forward(X), block.forward(changed)
    np.testing.assert_allclose(before[0, :4], after[0, :4])
    assert not np.allclose(before[0, 4:], after[0, 4:])


def test_errors_reach_the_bottom_of_a_tall_stack():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2, 4, 8))
    blocks = [TransformerBlock(8, heads=2, seed=s) for s in range(20)]
    for block in blocks:
        X = block.forward(X)
    grad = top = rng.normal(size=X.shape)
    for block in reversed(blocks):
        grad = block.backward(grad)
    assert 0.1 < np.abs(grad).mean() / np.abs(top).mean() < 1000


def test_learns_whether_the_first_and_last_bit_differ():
    """Attention must fetch two bits, and the answer (XOR) is not a weighted sum of them."""
    rng = np.random.default_rng(0)
    n, length = 200, 5
    bits = rng.integers(2, size=(n, length))
    X = np.concatenate([np.eye(2)[bits], np.broadcast_to(np.eye(length), (n, length, length)),
                        np.zeros((n, length, 1))], axis=2)
    answer = np.repeat(bits[:, 0] ^ bits[:, -1], length)
    block, readout = TransformerBlock(8, heads=2, hidden=16), rng.normal(0, 0.3, (8, 2))
    optimiser = Adam(learning_rate=0.01)
    for _ in range(200):
        out = block.forward(X).reshape(-1, 8)
        error = (softmax(out @ readout) - np.eye(2)[answer]) / len(answer)
        block.backward((error @ readout.T).reshape(X.shape))
        optimiser.step(block.params + [readout], block.grads_ + [out.T @ error])
    guess = (block.forward(X).reshape(-1, 8) @ readout).argmax(axis=1)
    assert np.mean(guess == answer) > 0.99
