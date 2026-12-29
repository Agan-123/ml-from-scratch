import numpy as np
import pytest

from mlscratch.autoencoder import Autoencoder
from mlscratch.variational_autoencoder import VariationalAutoencoder


@pytest.mark.parametrize("hidden", [(), (6, 5)])
def test_backpropagation_matches_numerical_gradients(hidden):
    rng = np.random.default_rng(0)
    X, luck = rng.normal(size=(7, 4)), rng.normal(size=(7, 2))
    model = VariationalAutoencoder(code=2, hidden=hidden, spread=0.7)
    model._start(4, rng)
    for bias in model.params_[1::2]:  # keep units off ReLU's corner
        bias[:] = rng.normal(0, 0.5, bias.shape)
    _, grads = model.loss_and_gradients(X, luck)
    for param, grad in zip(model.params_, grads):
        numerical = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + 1e-6
            up = model.loss_and_gradients(X, luck)[0]
            param[i] = old - 1e-6
            down = model.loss_and_gradients(X, luck)[0]
            param[i] = old
            numerical[i] = (up - down) / 2e-6
        np.testing.assert_allclose(grad, numerical, rtol=1e-5, atol=1e-5)


def test_the_price_of_a_cloud_is_its_distance_from_the_bell_curve():
    """The price is the mean of log(cloud / bell curve) over points of the cloud."""
    model = VariationalAutoencoder(code=1, hidden=())
    model._start(1, np.random.default_rng(0))
    model.params_ = [np.zeros((1, 2)), np.array([0.8, np.log(0.25)]), np.zeros((1, 1)), np.zeros(1)]
    loss, _ = model.loss_and_gradients(np.zeros((1, 1)), np.zeros((1, 1)))  # nothing to rebuild
    points = np.random.default_rng(1).normal(0.8, 0.5, 200_000)
    log_cloud = -((points - 0.8) ** 2) / (2 * 0.25) - np.log(0.5)
    assert loss == pytest.approx(np.mean(log_cloud + points**2 / 2), abs=0.01)


def test_new_rows_spread_like_the_real_ones():
    # Without hidden layers the best answer is known: the new rows, plus the noise
    # that `spread` stands for, have the same covariance as the real rows.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2)) @ np.array([[2.0, 0, 1, 1], [0, 1.0, 1, -1]]) + rng.normal(0, 0.5, (2000, 4))
    X -= X.mean(axis=0)
    # Large batches: small ones would keep it jittering around the best answer. And many
    # steps: the loss hardly changes while the code turns to the two main directions.
    model = VariationalAutoencoder(code=2, hidden=(), spread=0.5, epochs=1000, learning_rate=0.02,
                                   batch_size=500).fit(X)
    made_up = np.cov(model.sample(20000).T) + 0.25 * np.eye(4)
    np.testing.assert_allclose(made_up, np.cov(X.T), atol=0.15)
    assert model.losses_[-1] < model.losses_[0]


def test_new_rows_keep_the_shape_where_a_plain_autoencoder_leaves_it():
    """Real rows lie on a circle, so made-up ones should be near length 1."""
    angle = np.random.default_rng(0).uniform(0, 2 * np.pi, 1000)
    X = np.column_stack([np.cos(angle), np.sin(angle)])
    options = dict(code=2, hidden=(32,), epochs=60, learning_rate=0.005)
    new = VariationalAutoencoder(spread=0.1, **options).fit(X)
    plain = Autoencoder(**options).fit(X)
    codes = np.random.default_rng(0).normal(size=(1000, 2))

    def off_the_circle(rows):
        return np.mean(np.abs(np.linalg.norm(rows, axis=1) - 1))

    assert off_the_circle(new.sample(1000)) < 0.15
    assert off_the_circle(plain.inverse_transform(codes)) > 2 * off_the_circle(new.sample(1000))
    # The new rows come from all around the circle, not from one side.
    corners = np.sign(new.sample(1000)) @ [2, 1]
    assert np.unique(corners, return_counts=True)[1].min() > 100


def test_shapes_seed_and_bad_options():
    X = np.random.default_rng(0).normal(size=(20, 5))
    model = VariationalAutoencoder(code=3, hidden=(8,), epochs=2).fit(X)
    mean, variance = model.clouds(X)
    assert mean.shape == variance.shape == model.transform(X).shape == (20, 3)
    assert (variance > 0).all()
    assert model.reconstruct(X).shape == (20, 5)
    np.testing.assert_array_equal(model.sample(4, seed=1), model.sample(4, seed=1))
    with pytest.raises(ValueError):
        VariationalAutoencoder(spread=0)
