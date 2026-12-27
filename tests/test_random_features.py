import numpy as np
import pytest
from sklearn.datasets import make_circles
from sklearn.kernel_approximation import RBFSampler

from mlscratch.gaussian_process import GaussianProcess
from mlscratch.kernel_svm import rbf_kernel
from mlscratch.logistic_regression import LogisticRegression
from mlscratch.random_features import RandomFourierFeatures
from mlscratch.ridge import Ridge


@pytest.fixture(scope="module")
def rows():
    return np.random.default_rng(0).normal(size=(60, 3))


def typical_error(rows, waves):
    """How far the dot products are from the kernel, over 20 random draws."""
    exact = rbf_kernel(rows, rows, 0.4)
    errors = []
    for seed in range(20):
        Z = RandomFourierFeatures(waves, gamma=0.4, seed=seed).fit_transform(rows)
        errors.append(np.mean((Z @ Z.T - exact) ** 2))
    return np.sqrt(np.mean(errors))


def test_dot_products_come_close_to_the_kernel(rows):
    # Each wave is off by about 1, and the mean of 2000 of them by 1 / sqrt(2000) = 0.022.
    assert typical_error(rows, 2000) < 0.03


def test_four_times_as_many_waves_halve_the_error(rows):
    assert typical_error(rows, 100) / typical_error(rows, 400) == pytest.approx(2, rel=0.1)


def test_same_formula_as_sklearn(rows):
    theirs = RBFSampler(gamma=0.4, n_components=50, random_state=0).fit(rows)
    ours = RandomFourierFeatures(50, gamma=0.4).fit(rows)
    ours.directions_, ours.shifts_ = theirs.random_weights_, theirs.random_offset_
    np.testing.assert_allclose(ours.transform(rows), theirs.transform(rows))


def test_ridge_on_waves_comes_close_to_a_gaussian_process():
    rng = np.random.default_rng(1)
    X = rng.uniform(-3, 3, (80, 1))
    y = np.sin(2 * X[:, 0]) + rng.normal(0, 0.2, 80)
    new = np.linspace(-2.8, 2.8, 50)[:, None]
    exact = GaussianProcess(length=0.7, height=1, noise=0.2).fit(X, y).predict(new)
    waves = RandomFourierFeatures(1000,gamma=1 / (2 * 0.7**2)).fit(X)
    close = Ridge(alpha=0.2**2).fit(waves.transform(X), y).predict(waves.transform(new))
    np.testing.assert_allclose(close, exact, atol=0.1)


def test_a_linear_model_on_waves_can_tell_rings_apart():
    X, y = make_circles(400, factor=0.5, noise=0.08, random_state=0)
    train, test = slice(0, 300), slice(300, 400)
    waves = RandomFourierFeatures(100, gamma=2).fit(X[train])
    bent = LogisticRegression().fit(waves.transform(X[train]), y[train])
    straight = LogisticRegression().fit(X[train], y[train])
    assert np.mean(bent.predict(waves.transform(X[test])) == y[test]) > 0.95
    assert np.mean(straight.predict(X[test]) == y[test]) < 0.7


@pytest.mark.parametrize("options", [{"waves": 0}, {"gamma": -1}])
def test_bad_options_are_refused(options):
    with pytest.raises(ValueError):
        RandomFourierFeatures(**options)
