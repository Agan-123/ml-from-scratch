import numpy as np
import pytest

from mlscratch.attention import AttentionHead
from mlscratch.optimisers import Adam
from mlscratch.softmax_regression import softmax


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
