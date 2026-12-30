import numpy as np
import pytest
from sklearn.linear_model import BayesianRidge

from mlscratch.bayesian_regression import BayesianLinearRegression
from mlscratch.ridge import Ridge


def make_data(n, seed=0, noise=2.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    return X, X @ [1.0, -2.0, 0.5] + 4 + rng.normal(0, noise, n)


def log_evidence(X, y, weight_spread, noise):
    """The log chance of y with the weights averaged out, written as one large bell curve.

    The intercept may be anything, so only what is left without the mean counts.
    """
    ones = np.ones((len(X), 1))
    basis = np.linalg.svd(ones)[0][:, 1:]  # all directions that do not change the mean
    A, b = basis.T @ X, basis.T @ y
    cov = noise**2 * np.eye(len(b)) + weight_spread**2 * A @ A.T
    return -(b @ np.linalg.solve(cov, b) + np.linalg.slogdet(2 * np.pi * cov)[1]) / 2


def test_the_mean_of_all_lines_is_ridge_regression():
    X, y = make_data(30)
    model = BayesianLinearRegression(weight_spread=0.5, noise=2.0).fit(X, y)
    ridge = Ridge(alpha=2.0**2 / 0.5**2).fit(X, y)
    np.testing.assert_allclose(model.coef_, ridge.coef_)
    np.testing.assert_allclose(model.predict(X), ridge.predict(X))


def test_tuned_settings_are_the_most_likely_ones():
    X, y = make_data(25)
    model = BayesianLinearRegression().fit(X, y)
    best = log_evidence(X, y, model.weight_spread_, model.noise_)
    for a, b in [(1.05, 1), (0.95, 1), (1, 1.05), (1, 0.95)]:
        assert log_evidence(X, y, model.weight_spread_ * a, model.noise_ * b) < best


def test_agrees_with_sklearn_on_many_rows():
    X, y = make_data(2000)
    ours = BayesianLinearRegression().fit(X, y)
    theirs = BayesianRidge(alpha_1=0, alpha_2=0, lambda_1=0, lambda_2=0, tol=1e-8).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, rtol=1e-4)
    np.testing.assert_allclose(ours.cov_, theirs.sigma_, rtol=2e-3, atol=1e-8)
    guess, spread = ours.predict(X[:20], return_spread=True)
    their_guess, their_spread = theirs.predict(X[:20], return_std=True)
    np.testing.assert_allclose(guess, their_guess, rtol=1e-4)
    np.testing.assert_allclose(spread, their_spread, rtol=2e-3)


def test_sampled_lines_spread_as_much_as_the_formula_says():
    X, y = make_data(12)
    model = BayesianLinearRegression(1.0, 2.0).fit(X, y)
    new = np.array([[0.0, 0, 0], [3, 3, 3]])
    intercepts, weights = model.sample(20000)
    lines = intercepts + new @ weights.T
    guess, spread = model.predict(new, return_spread=True)
    np.testing.assert_allclose(lines.mean(axis=1), guess, atol=0.05)
    np.testing.assert_allclose(np.sqrt(lines.var(axis=1) + 2.0**2), spread, rtol=0.02)


def test_ranges_hold_the_truth_as_often_as_they_should():
    inside = []
    for seed in range(300):
        X, y = make_data(21, seed)
        guess, spread = BayesianLinearRegression(2.0, 2.0).fit(X[:20], y[:20]).predict(X[20:], return_spread=True)
        inside.append(abs(y[20] - guess[0]) < 1.96 * spread[0])
    assert np.mean(inside) == pytest.approx(0.95, abs=0.03)


def test_less_sure_far_from_the_data():
    X, y = make_data(30)
    _, spread = BayesianLinearRegression().fit(X, y).predict([[0, 0, 0], [10, 10, 10]], return_spread=True)
    assert spread[1] > 2 * spread[0]


def test_useless_columns_get_weights_near_zero():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(50, 4)), rng.normal(size=50)
    model = BayesianLinearRegression().fit(X, y)
    assert np.abs(model.coef_).max() < 0.5 * np.abs(np.linalg.lstsq(X - X.mean(0), y - y.mean(), rcond=None)[0]).max()
    assert np.isfinite(model.predict(X, return_spread=True)[1]).all()


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        BayesianLinearRegression(weight_spread=0)
    with pytest.raises(ValueError):
        BayesianLinearRegression(noise=-1)
