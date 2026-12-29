import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import HuberRegressor

from mlscratch.huber import HuberRegression
from mlscratch.linear_regression import LinearRegression
from mlscratch.quantile_regression import QuantileRegression


def line(rows, seed, wild=0):
    """y = 3 x + 1 with noise of spread 0.5. The rows with the largest x get a wild y."""
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(0, 10, (rows, 1)), axis=0)
    y = 3 * X[:, 0] + 1 + rng.normal(0, 0.5, rows)
    if wild:
        y[-wild:] = 1000
    return X, y


@pytest.mark.parametrize("limit", [1.1, 1.35, 2.5])
def test_matches_sklearn(limit):
    X, y = load_diabetes(return_X_y=True)
    X = X / X.std(axis=0)
    y[:20] += 800
    ours = HuberRegression(limit).fit(X, y)
    theirs = HuberRegressor(epsilon=limit, alpha=0, max_iter=10000, tol=1e-8).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), atol=0.02)
    assert ours.spread_ == pytest.approx(theirs.scale_, rel=1e-3)


def test_wild_values_hardly_move_it():
    X, y = line(100, seed=1, wild=5)
    model = HuberRegression().fit(X, y)
    assert model.coef_[0] == pytest.approx(3, abs=0.1)
    assert model.spread_ < 1
    assert model.wild_[-5:].all()
    assert LinearRegression().fit(X, y).coef_[0] > 20


def test_a_very_large_limit_gives_linear_regression():
    X, y = line(50, seed=0)
    ours, plain = HuberRegression(limit=100).fit(X, y), LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, plain.coef_)
    assert not ours.wild_.any()
    assert ours.spread_ == pytest.approx(np.std(y - plain.predict(X)))


def test_with_well_behaved_errors_it_is_nearly_as_exact_as_least_squares():
    def error(make_model):
        return np.mean([(make_model().fit(*line(60, seed)).coef_[0] - 3) ** 2 for seed in range(300)])

    squares, huber, median = map(error, (LinearRegression, HuberRegression, QuantileRegression))
    assert huber < 1.15 * squares
    assert median > 1.3 * squares


def test_rows_exactly_on_a_line():
    X = np.arange(8.0)[:, None]
    y = 2 * X[:, 0] - 1
    y[7] = 500
    model = HuberRegression().fit(X, y)
    np.testing.assert_allclose([model.intercept_, *model.coef_], [-1, 2], atol=1e-5)
    np.testing.assert_allclose(HuberRegression().fit(X, np.full(8, 4.0)).predict(X), 4)


def test_an_extreme_x_still_pulls_the_line():
    X, y = line(100, seed=2)
    X[0], y[0] = 1000, 0
    assert HuberRegression().fit(X, y).coef_[0] < 1


def test_small_limits_are_refused():
    with pytest.raises(ValueError):
        HuberRegression(limit=1)
