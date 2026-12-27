import numpy as np
import pytest
from sklearn.datasets import load_digits

from mlscratch.autoencoder import Autoencoder
from mlscratch.pca import PCA


def error(model, X):
    return np.mean((model.inverse_transform(model.transform(X)) - X) ** 2)


@pytest.mark.parametrize("hidden", [(), (6,), (6, 5)])
def test_backpropagation_matches_numerical_gradients(hidden):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(7, 4))
    model = Autoencoder(code=2, hidden=hidden)
    model._start(4, rng)
    for bias in model.params_[1::2]:  # keep units off ReLU's corner
        bias[:] = rng.normal(0, 0.5, bias.shape)
    _, grads = model.loss_and_gradients(X)
    for param, grad in zip(model.params_, grads):
        numerical = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + 1e-6
            up = model.loss_and_gradients(X)[0]
            param[i] = old - 1e-6
            down = model.loss_and_gradients(X)[0]
            param[i] = old
            numerical[i] = (up - down) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-7)


def test_without_hidden_layers_it_finds_the_same_as_pca():
    # Three strong directions and little noise. If the third and the fourth were
    # about equally strong, either would do, and the two could disagree.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3)) @ rng.normal(size=(3, 10)) + rng.normal(0, 0.3, (500, 10))
    pca = PCA(3).fit(X)
    # All rows in one batch: small batches would keep it jittering around the best answer.
    model = Autoencoder(code=3, hidden=(), epochs=2000, learning_rate=0.01, batch_size=500).fit(X)
    assert error(pca, X) <= error(model, X) < 1.02 * error(pca, X)
    # Not only an equal error: the rebuilt rows themselves are nearly the same.
    apart = np.mean((model.reconstruct(X) - pca.inverse_transform(pca.transform(X))) ** 2)
    assert apart < 0.02 * error(pca, X)


def test_follows_a_bend_that_pca_cannot():
    """Points on a half circle: one number, the angle, says where each one is."""
    angle = np.random.default_rng(0).uniform(0, np.pi, 400)
    X = np.column_stack([np.cos(angle), np.sin(angle)])
    model = Autoencoder(code=1, hidden=(32,), epochs=100, learning_rate=0.005).fit(X)
    assert error(model, X) < error(PCA(1).fit(X), X) / 10


def test_beats_pca_on_digits_it_has_not_seen():
    X = load_digits().data / 16
    model = Autoencoder(code=2, hidden=(64,), epochs=60, learning_rate=0.003).fit(X[:1300])
    assert model.losses_[-1] < model.losses_[0]
    assert error(model, X[1300:]) < 0.9 * error(PCA(2).fit(X[:1300]), X[1300:])


def test_backpropagation_with_another_target():
    rng = np.random.default_rng(0)
    X, target = rng.normal(size=(2, 7, 4))
    model = Autoencoder(code=2, hidden=())
    model._start(4, rng)
    loss, grads = model.loss_and_gradients(X, target)
    assert loss == pytest.approx(np.mean((model.reconstruct(X) - target) ** 2))
    model.params_[0][1, 1] += 1e-6
    assert model.loss_and_gradients(X, target)[0] - loss == pytest.approx(1e-6 * grads[0][1, 1], rel=1e-3)


def test_with_noise_it_learns_to_move_points_back_to_the_clean_shape():
    """Clean rows lie on a circle, so the cleaned rows should be near length 1."""
    rng = np.random.default_rng(0)
    angle = rng.uniform(0, 2 * np.pi, 600)
    X = np.column_stack([np.cos(angle), np.sin(angle)])
    noisy = X + rng.normal(0, 0.3, X.shape)
    options = dict(code=8, hidden=(32,), epochs=60, learning_rate=0.005)
    copier, cleaner = Autoencoder(**options).fit(X), Autoencoder(noise=0.3, **options).fit(X)

    def off_the_circle(rows):
        return np.mean((np.linalg.norm(rows, axis=1) - 1) ** 2)

    assert off_the_circle(cleaner.reconstruct(noisy)) < off_the_circle(noisy) / 3
    assert np.mean((cleaner.reconstruct(noisy) - X) ** 2) < 0.8 * np.mean((copier.reconstruct(noisy) - X) ** 2)


def test_noise_must_not_be_negative():
    with pytest.raises(ValueError):
        Autoencoder(noise=-0.1)


def test_shapes_and_seed():
    X = np.random.default_rng(0).normal(size=(20, 5))
    model = Autoencoder(code=3, hidden=(8, 4), epochs=2).fit(X)
    assert model.transform(X).shape == (20, 3)
    assert model.inverse_transform(np.zeros((1, 3))).shape == (1, 5)
    again = Autoencoder(code=3, hidden=(8, 4), epochs=2).fit(X)
    np.testing.assert_array_equal(model.reconstruct(X), again.reconstruct(X))
    with pytest.raises(ValueError):
        Autoencoder(code=0)
