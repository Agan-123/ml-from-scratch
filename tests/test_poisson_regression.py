import numpy as np
import pytest
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance

from mlscratch.linear_regression import LinearRegression
from mlscratch.poisson_regression import PoissonRegression, poisson_deviance


@pytest.fixture(scope="module")
def counts():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    return X, rng.poisson(np.exp(0.5 + X @ [0.7, -0.4, 0.0]))


@pytest.mark.parametrize("l2", [0, 0.5])
def test_matches_sklearn(counts, l2):
    ours = PoissonRegression(l2=l2).fit(*counts)
    theirs = PoissonRegressor(alpha=l2, tol=1e-10, max_iter=10000).fit(*counts)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-4)
    assert ours.intercept_ == pytest.approx(theirs.intercept_, abs=1e-4)


def test_finds_the_weights_that_made_the_counts(counts):
    model = PoissonRegression().fit(*counts)
    np.testing.assert_allclose(model.coef_, [0.7, -0.4, 0], atol=0.05)
    assert model.intercept_ == pytest.approx(0.5, abs=0.05)
    # Without a penalty the predictions add up to the counts, as in linear regression.
    assert model.predict(counts[0]).sum() == pytest.approx(counts[1].sum())


def test_a_weight_multiplies_the_count():
    # A column with only 0 and 1 splits the rows into two groups, with means 3 and 6.
    X = np.array([[0], [0], [0], [1], [1]])
    model = PoissonRegression().fit(X, [2, 3, 4, 5, 7])
    np.testing.assert_allclose(model.predict([[0], [1]]), [3, 6], rtol=1e-6)
    assert np.exp(model.coef_[0]) == pytest.approx(2)


def test_never_predicts_less_than_nothing(counts):
    X, y = counts
    assert PoissonRegression().fit(X, y).predict(X).min() > 0
    assert LinearRegression().fit(X, y).predict(X).min() < 0


def test_the_loss_falls_even_when_the_first_jump_is_too_long():
    x = np.linspace(0, 1, 50)
    model = PoissonRegression().fit(x[:, None], np.round(np.exp(12 * x)))
    assert (np.diff(model.losses_) < 0).all()
    assert model.coef_[0] == pytest.approx(12, abs=0.01)


def test_deviance_matches_sklearn():
    y, mean = np.array([0, 1, 4, 10]), np.array([0.5, 1, 2, 12])
    assert poisson_deviance(y, mean) == pytest.approx(mean_poisson_deviance(y, mean))
    assert poisson_deviance([1, 2], [1, 2]) == 0


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        PoissonRegression(l2=-1)
    with pytest.raises(ValueError):
        PoissonRegression().fit([[1], [2]], [1, -1])
    with pytest.raises(ValueError):
        PoissonRegression().fit([[1], [2]], [0, 0])
