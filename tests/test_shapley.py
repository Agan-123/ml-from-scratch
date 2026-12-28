from itertools import permutations

import numpy as np
import pytest
from sklearn.datasets import load_diabetes

from mlscratch.gradient_boosting import GradientBoostingRegressor
from mlscratch.linear_regression import LinearRegression
from mlscratch.shapley import shapley_values


@pytest.fixture(scope="module")
def background():
    return np.random.default_rng(0).normal(size=(40, 4))


def wiggly(X):
    return X[:, 0] * X[:, 1] + np.sin(X[:, 2]) + np.maximum(X[:, 0], X[:, 3])


ROW = np.array([1.0, -2.0, 0.5, 3.0])


def test_a_linear_model_gives_weight_times_distance_from_the_mean():
    X, y = load_diabetes(return_X_y=True)
    X = X[:, :6]
    model = LinearRegression().fit(X, y)
    shares, start = shapley_values(model.predict, X[0], X[100:150])
    np.testing.assert_allclose(shares, model.coef_ * (X[0] - X[100:150].mean(axis=0)))
    assert start == pytest.approx(model.predict(X[100:150]).mean())


def test_matches_the_mean_over_all_orders(background):
    by_hand = np.zeros(4)
    for order in permutations(range(4)):
        mixed = background.copy()
        for column in order:
            before = wiggly(mixed).mean()
            mixed[:, column] = ROW[column]
            by_hand[column] += (wiggly(mixed).mean() - before) / 24
    np.testing.assert_allclose(shapley_values(wiggly, ROW, background)[0], by_hand)


def test_a_product_is_shared_equally():
    # Against a background of zeros, 2 * 3 = 6 needs both columns, so each gets half.
    shares, start = shapley_values(lambda X: X[:, 0] * X[:, 1], [2, 3, 9], np.zeros((1, 3)))
    np.testing.assert_allclose(shares, [3, 3, 0])
    assert start == 0


@pytest.mark.parametrize("orders", [None, 1, 7])
def test_the_shares_always_add_up_to_the_prediction(background, orders):
    shares, start = shapley_values(wiggly, ROW, background, orders)
    assert start + shares.sum() == pytest.approx(wiggly(ROW[None])[0])


def test_random_orders_come_close_to_the_exact_shares(background):
    exact, _ = shapley_values(wiggly, ROW, background)
    error = [np.abs(shapley_values(wiggly, ROW, background, n)[0] - exact).max() for n in (3, 2000)]
    assert error[1] < 0.1 < error[0]


def test_explains_trees_and_gives_unused_columns_nothing():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    X[:, 4] = 1.0  # never changes, so no tree can use it
    y = 5 * (X[:, 0] > 0) + X[:, 1]
    model = GradientBoostingRegressor(n_trees=30).fit(X, y)
    shares, _ = shapley_values(model.predict, X[0], X[:30])
    assert shares[4] == 0
    assert np.abs(shares).argmax() == 0
    assert np.sign(shares[0]) == np.sign(X[0, 0])


def test_bad_questions_are_refused(background):
    with pytest.raises(ValueError):
        shapley_values(wiggly, ROW[:3], background)
    with pytest.raises(ValueError):
        shapley_values(wiggly, ROW, background, orders=0)
    with pytest.raises(ValueError):
        shapley_values(lambda X: X[:, 0], np.zeros(16), np.zeros((5, 16)))
