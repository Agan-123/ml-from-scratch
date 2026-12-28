import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_pinball_loss

from mlscratch.linear_regression import LinearRegression
from mlscratch.quantile_regression import QuantileRegression, pinball_loss


@pytest.fixture(scope="module")
def widening():
    """The spread of y grows with x, so the quantiles are lines with different slopes."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 3000)
    return x[:, None], 2 * x + (1 + 0.5 * x) * rng.normal(size=3000)


def test_loss_matches_sklearn_and_a_sum_by_hand():
    # Too low by 2 costs 0.9 * 2, too high by 1 costs 0.1 * 1, and the mean is 0.95.
    assert pinball_loss([3, 1], [1, 2], 0.9) == pytest.approx(0.95)
    y, guess = np.random.default_rng(0).normal(size=(2, 50))
    assert pinball_loss(y, guess, 0.3) == pytest.approx(mean_pinball_loss(y, guess, alpha=0.3))


@pytest.mark.parametrize("q", [0.05, 0.5, 0.9])
def test_reaches_the_lowest_loss_sklearn_finds(q):
    X, y = load_diabetes(return_X_y=True)
    X = X / X.std(axis=0)
    ours = QuantileRegression(q).fit(X, y)
    theirs = QuantileRegressor(quantile=q, alpha=0, solver="highs").fit(X, y)
    best = pinball_loss(y, theirs.predict(X), q)
    assert best * (1 - 1e-9) <= pinball_loss(y, ours.predict(X), q) <= best * 1.0005


@pytest.mark.parametrize("q", [0.1, 0.5, 0.9])
def test_the_right_share_of_rows_lies_below(widening, q):
    X, y = widening
    assert np.mean(y < QuantileRegression(q).fit(X, y).predict(X)) == pytest.approx(q, abs=0.002)


def test_finds_that_the_range_gets_wider(widening):
    X, y = widening
    # The 0.9 quantile of a bell curve is 1.2816 spreads above the mean.
    low, high = QuantileRegression(0.1).fit(X, y), QuantileRegression(0.9).fit(X, y)
    assert low.coef_[0] == pytest.approx(2 - 1.2816 * 0.5, abs=0.12)
    assert high.coef_[0] == pytest.approx(2 + 1.2816 * 0.5, abs=0.12)


def test_the_loss_never_rises(widening):
    losses = np.array(QuantileRegression(0.8).fit(*widening).losses_)
    assert (np.diff(losses) <= 1e-9).all()


def test_wild_values_pull_the_mean_but_not_the_median():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 10, (100, 1))
    y = 3 * X[:, 0] + rng.normal(0, 0.5, 100)
    y[X[:, 0].argsort()[-5:]] = 1000  # five typing mistakes
    assert QuantileRegression(0.5).fit(X, y).coef_[0] == pytest.approx(3, abs=0.1)
    assert LinearRegression().fit(X, y).coef_[0] > 20


@pytest.mark.parametrize("q", [0, 1, -0.2])
def test_bad_quantiles_are_refused(q):
    with pytest.raises(ValueError):
        QuantileRegression(q)
