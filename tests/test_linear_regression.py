import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinear

from mlscratch.linear_regression import LinearRegression


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    return X, X @ [2.0, -1.0, 0.5] + 4 + rng.normal(0, 0.1, 100)


@pytest.mark.parametrize("method", ["exact", "gradient"])
def test_matches_sklearn(data, method):
    X, y = data
    ours, theirs = LinearRegression(method).fit(X, y), SkLinear().fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-6)
    assert ours.intercept_ == pytest.approx(theirs.intercept_, abs=1e-6)


def test_loss_never_goes_up(data):
    losses = LinearRegression("gradient", steps=100).fit(*data).losses_
    assert np.all(np.diff(losses) <= 1e-12)


def test_unknown_method_is_refused():
    with pytest.raises(ValueError):
        LinearRegression("magic")
