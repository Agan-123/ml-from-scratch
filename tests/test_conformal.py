import numpy as np
import pytest

from mlscratch.conformal import ConformalQuantileRange, ConformalRange, conformal_radius
from mlscratch.linear_regression import LinearRegression
from mlscratch.quantile_regression import QuantileRegression
from mlscratch.regression_tree import DecisionTreeRegressor


def widening(rng, n):
    """A straight line whose spread grows with x."""
    x = rng.uniform(0, 10, n)
    return x[:, None], 2 * x + (0.2 + 0.5 * x) * rng.normal(size=n)


def share_inside(model, X, y):
    low, high = model.predict_range(X)
    return np.mean((low <= y) & (y <= high))


class AlwaysSeven:
    """A model that has learned nothing at all."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), 7.0)


def test_radius_is_the_right_error_in_the_row():
    errors = np.random.default_rng(0).permutation(np.arange(1, 100))  # 99 errors: 1 to 99
    assert conformal_radius(errors, miss=0.1) == 90  # number 100 * 0.9
    assert conformal_radius(errors, miss=0.25) == 75


def test_too_few_errors_promise_nothing():
    assert conformal_radius(np.arange(9), miss=0.1) == 8  # just enough
    assert conformal_radius(np.arange(8), miss=0.1) == np.inf


def test_a_new_error_stays_within_the_radius_as_often_as_promised():
    # 19 old errors and a radius at place 16 of 20: exactly 80 %, whatever the errors look like.
    rng = np.random.default_rng(0)
    errors = rng.exponential(size=(20000, 20)) ** 3
    inside = [new <= conformal_radius(old, miss=0.2) for *old, new in errors]
    assert np.mean(inside) == pytest.approx(0.8, abs=0.01)


@pytest.mark.parametrize("make_model", [LinearRegression, DecisionTreeRegressor,AlwaysSeven])
def test_the_promise_holds_for_good_and_bad_models(make_model):
    shares = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        model = ConformalRange(make_model, miss=0.1, seed=seed).fit(*widening(rng, 100))
        shares.append(share_inside(model, *widening(rng, 500)))
    # 50 rows are kept aside, so the exact chance is 46 / 51 = 0.902.
    assert np.mean(shares) == pytest.approx(0.902, abs=0.025)


def test_an_overfitted_tree_is_not_believed():
    # A full tree makes no mistake on its own training rows, so those errors promise nothing.
    rng = np.random.default_rng(0)
    X, y = widening(rng, 400)
    tree = DecisionTreeRegressor().fit(X, y)
    assert conformal_radius(np.abs(y - tree.predict(X))) == pytest.approx(0)
    assert ConformalRange(DecisionTreeRegressor).fit(X, y).radius_ > 3


def test_quantile_ranges_treat_easy_and_hard_rows_alike():
    rng = np.random.default_rng(0)
    X, y = widening(rng, 2000)
    X_new, y_new = widening(rng, 5000)
    easy, hard = X_new[:, 0] < 2, X_new[:, 0] > 8
    one_radius = ConformalRange(LinearRegression).fit(X, y)
    quantiles = ConformalQuantileRange(QuantileRegression).fit(X, y)
    for model in (one_radius, quantiles):
        assert share_inside(model, X_new, y_new) == pytest.approx(0.9, abs=0.025)
    # One radius holds for all easy rows and for far too few hard ones.
    assert share_inside(one_radius, X_new[easy], y_new[easy]) > 0.99
    assert share_inside(one_radius, X_new[hard], y_new[hard]) < 0.8
    for rows in (easy, hard):
        assert share_inside(quantiles, X_new[rows], y_new[rows]) == pytest.approx(0.9, abs=0.05)


def test_ranges_that_were_too_careful_get_narrower():
    rng = np.random.default_rng(0)
    X, y = widening(rng, 1000)
    far_too_wide = lambda q: QuantileRegression(0.001 if q < 0.5 else 0.999)
    model = ConformalQuantileRange(far_too_wide, miss=0.5).fit(X, y)
    assert model.radius_ < 0
    assert share_inside(model, *widening(rng, 5000)) == pytest.approx(0.5, abs=0.06)


@pytest.mark.parametrize("miss", [0, 1, 1.5])
def test_bad_promises_are_refused(miss):
    with pytest.raises(ValueError):
        conformal_radius([1, 2, 3], miss)
