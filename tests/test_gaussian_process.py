import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from mlscratch.gaussian_process import GaussianProcess
from mlscratch.preprocessing import StandardScaler


def wave(n=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 6, (n, 1))
    return X, np.sin(X[:, 0]) + 5 + rng.normal(0, 0.1, n)


def test_one_measurement_by_hand():
    model = GaussianProcess(length=1, height=2, noise=1).fit([[0.0]], [3.0])
    model.mean_, model._pull = 0.0, np.array([3 / 5])  # as if the mean of y were 0
    mean, spread = model.predict([[0.0], [1.0]], return_spread=True)
    k = 4 * np.exp(-0.5)
    np.testing.assert_allclose(mean, [4 * 3 / 5, k * 3 / 5])
    np.testing.assert_allclose(spread, np.sqrt([4 - 16 / 5, 4 - k**2 / 5]))


def test_matches_sklearn():
    X, y = load_diabetes(return_X_y=True)
    X, y = StandardScaler().fit_transform(X)[:150], y[:150]
    ours = GaussianProcess(length=3, height=60, noise=50).fit(X[:100], y[:100])
    theirs = GaussianProcessRegressor(ConstantKernel(60**2) * RBF(3), alpha=50**2, optimizer=None)
    theirs.fit(X[:100], y[:100] - y[:100].mean())
    mean, spread = ours.predict(X[100:], return_spread=True)
    their_mean, their_spread = theirs.predict(X[100:], return_std=True)
    np.testing.assert_allclose(mean, their_mean + y[:100].mean(), rtol=1e-8)
    np.testing.assert_allclose(spread, their_spread, rtol=1e-6)


def test_sure_near_the_data_and_unsure_far_away():
    X, y = wave()
    mean, spread = GaussianProcess().fit(X, y).predict([[3.0], [100.0]], return_spread=True)
    assert spread[0] < 0.1
    assert abs(mean[0] - (np.sin(3) + 5)) < 3 * spread[0]
    assert mean[1] == pytest.approx(y.mean()) and spread[1] == pytest.approx(1)


def test_the_spread_does_not_depend_on_the_answers():
    X, y = wave()
    a = GaussianProcess().fit(X, y).predict([[2.5]], return_spread=True)[1]
    b = GaussianProcess().fit(X, y * -7).predict([[2.5]], return_spread=True)[1]
    np.testing.assert_allclose(a, b)


def test_the_spread_is_honest():
    """On curves that follow the assumptions, 95 % lie within 1.96 spreads."""
    X = np.random.default_rng(0).uniform(0, 10, (12, 1))
    new = np.linspace(0, 10, 40)[:, None]
    both = np.vstack([X, new])
    K = np.exp(-((both - both.T) ** 2) / 2) + 1e-9 * np.eye(len(both))
    rng = np.random.default_rng(1)
    inside = []
    for curve in rng.multivariate_normal(np.zeros(len(both)), K, size=300):
        model = GaussianProcess(noise=0.1).fit(X, curve[:12] + rng.normal(0, 0.1, 12))
        mean, spread = model.predict(new, return_spread=True)
        inside.append(np.abs(mean - curve[12:]) < 1.96 * spread)
    assert np.mean(inside) == pytest.approx(0.95, abs=0.03)


def test_samples_have_the_predicted_mean_and_spread():
    X, y = wave(8)
    model = GaussianProcess().fit(X, y)
    new = np.linspace(-1, 7, 20)[:, None]
    curves = model.sample(new, n=5000)
    mean, spread = model.predict(new, return_spread=True)
    assert curves.shape == (5000, 20)
    np.testing.assert_allclose(curves.mean(axis=0), mean, atol=0.06)
    np.testing.assert_allclose(curves.std(axis=0), spread, atol=0.04)


def test_slopes_of_the_log_likelihood_match_numerical_ones():
    X, y = wave()
    settings = np.log([0.7, 1.5, 0.3])

    def fitted(logs):
        return GaussianProcess(*np.exp(logs)).fit(X, y)

    numerical = [(fitted(settings + nudge).log_likelihood_ - fitted(settings - nudge).log_likelihood_) / 2e-5
                 for nudge in 1e-5 * np.eye(3)]
    np.testing.assert_allclose(fitted(settings)._slopes(), numerical, rtol=1e-5)


def test_tuning_finds_the_same_settings_as_sklearn():
    X, y = wave(60)
    ours = GaussianProcess().tune(X, y)
    kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.01)
    theirs = GaussianProcessRegressor(kernel).fit(X, y - y.mean())
    assert ours.log_likelihood_ == pytest.approx(theirs.log_marginal_likelihood_value_, abs=1e-3)
    settings = np.exp(theirs.kernel_.theta) ** [0.5, 1, 0.5]  # they keep squares of height and noise
    np.testing.assert_allclose([ours.height, ours.length, ours.noise], settings, rtol=0.02)
    assert ours.noise == pytest.approx(0.1, abs=0.02)  # the noise that wave() adds


def test_tuning_recovers_from_a_poor_start():
    X, y = wave(60)
    new = np.linspace(0.5, 5.5, 50)[:, None]
    truth = np.sin(new[:, 0]) + 5
    poor = GaussianProcess(length=0.1, height=1, noise=0.5)
    before = np.mean((poor.fit(X, y).predict(new) - truth) ** 2)
    after = np.mean((poor.tune(X, y).predict(new) - truth) ** 2)
    assert after < before / 5


def test_bad_settings_are_refused():
    for bad in ({"length": 0}, {"height": -1}, {"noise": 0}):
        with pytest.raises(ValueError):
            GaussianProcess(**bad)
