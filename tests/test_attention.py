import numpy as np
import pytest

from mlscratch.attention import AttentionHead, MultiHeadAttention
from mlscratch.optimisers import Adam
from mlscratch.softmax_regression import softmax


def check_gradient(array, grad, loss):
    """Move each number a little both ways, and see how much the loss changes."""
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


@pytest.mark.parametrize("causal", [False, True])
def test_backward_matches_numerical_gradients(causal):
    """The loss is (output * fixed random numbers).sum(), as in test_convolution."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 5, 4))
    head = AttentionHead(4, 3, causal=causal)
    out_grad = rng.normal(size=(2, 5, 3))

    def loss():
        return (head.forward(X) * out_grad).sum()

    head.forward(X)
    grad_X = head.backward(out_grad)
    for array, grad in [*zip(head.params, head.grads_), (X, grad_X)]:
        check_gradient(array, grad, loss)


def test_weights_add_up_to_one_and_causal_heads_never_look_ahead():
    X = np.random.default_rng(1).normal(size=(3, 6, 4))
    for causal in (False, True):
        head = AttentionHead(4, 2, causal=causal)
        head.forward(X)
        np.testing.assert_allclose(head.weights_.sum(axis=-1), 1)
    assert np.all(np.triu(head.weights_, k=1) == 0)
    assert np.all(head.weights_[:, np.tri(6, dtype=bool)] > 0)
    # The first position can only look at itself, so it gets its own value back.
    np.testing.assert_allclose(head.forward(X)[:, 0], X[:, 0] @ head.value)


def test_shuffling_the_positions_shuffles_the_output_in_the_same_way():
    X = np.random.default_rng(2).normal(size=(1, 7, 4))
    order = np.random.default_rng(3).permutation(7)
    head = AttentionHead(4, 3)
    np.testing.assert_allclose(head.forward(X[:, order]), head.forward(X)[:, order])


def test_learns_to_copy_the_first_token_to_every_position():
    """Each input row is a one-hot token (4 kinds) followed by a one-hot position.

    The answer at every position is the token at position 0. To get it, every
    query has to find the key of position 0 and read its value: the head must
    learn where to look.
    """
    rng = np.random.default_rng(0)
    n, length, kinds = 300, 6, 4
    tokens = rng.integers(kinds, size=(n, length))
    X = np.concatenate([np.eye(kinds)[tokens], np.broadcast_to(np.eye(length), (n, length, length))], axis=2)
    onehot = np.eye(kinds)[np.repeat(tokens[:, :1], length, axis=1)].reshape(-1, kinds)

    head = AttentionHead(kinds + length, 8)
    readout = rng.normal(0, 0.3, (8, kinds))
    optimiser = Adam(learning_rate=0.05)
    for _ in range(300):
        out = head.forward(X).reshape(-1, 8)
        error = (softmax(out @ readout) - onehot) / len(onehot)
        head.backward((error @ readout.T).reshape(n, length, 8))
        optimiser.step(head.params + [readout], head.grads_ + [out.T @ error])

    guesses = softmax(head.forward(X).reshape(-1, 8) @ readout).argmax(axis=1)
    assert np.mean(guesses == onehot.argmax(axis=1)) == 1
    # The head learned where to look: most of the weight is on position 0.
    share = head.weights_.mean(axis=(0, 1))
    assert share[0] > 0.5 and share.argmax() == 0


def test_multi_head_backward_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 4, 6))
    layer = MultiHeadAttention(6, heads=3, causal=True)
    out_grad = rng.normal(size=X.shape)
    layer.forward(X)
    grad_X = layer.backward(out_grad)
    assert len(layer.params) == len(layer.grads_) == 3 * 3 + 1
    for array, grad in [*zip(layer.params, layer.grads_), (X, grad_X)]:
        check_gradient(array, grad, lambda: (layer.forward(X) * out_grad).sum())


def test_without_mixing_each_head_fills_its_own_columns():
    X = np.random.default_rng(4).normal(size=(2, 5, 4))
    layer = MultiHeadAttention(4, heads=2)
    layer.mix = np.eye(4)
    out = layer.forward(X)
    np.testing.assert_allclose(out[:, :, :2], layer.heads[0].forward(X))
    np.testing.assert_allclose(out[:, :, 2:], layer.heads[1].forward(X))


def test_heads_start_out_different():
    first, second = MultiHeadAttention(8, heads=2).heads
    assert not np.allclose(first.query, second.query)


def test_model_size_must_divide_by_the_heads():
    with pytest.raises(ValueError):
        MultiHeadAttention(8, heads=3)


def test_two_heads_learn_to_name_the_first_and_the_last_token():
    """Every position must name both tokens, so the layer has to look at two places."""
    rng = np.random.default_rng(0)
    n, length, kinds = 300, 4, 4
    tokens = rng.integers(kinds, size=(n, length))
    X = np.concatenate([np.eye(kinds)[tokens], np.broadcast_to(np.eye(length), (n, length, length))], axis=2)
    answers = [np.repeat(tokens[:, [place]], length, axis=1).ravel() for place in (0, -1)]
    size = kinds + length

    layer = MultiHeadAttention(size, heads=2)
    readouts = [rng.normal(0, 0.3, (size, kinds)) for _ in range(2)]
    optimiser = Adam(learning_rate=0.02)
    for _ in range(400):
        out = layer.forward(X).reshape(-1, size)
        errors = [(softmax(out @ r) - np.eye(kinds)[a]) / len(out) for r, a in zip(readouts, answers)]
        layer.backward(sum(e @ r.T for e, r in zip(errors, readouts)).reshape(X.shape))
        optimiser.step(layer.params + readouts, layer.grads_ + [out.T @ e for e in errors])
    out = layer.forward(X).reshape(-1, size)
    for readout, answer in zip(readouts, answers):
        assert np.mean((out @ readout).argmax(axis=1) == answer) > 0.99
