import numpy as np
import pytest
from sklearn.linear_model import Ridge as SkRidge

from mlscratch.linear_regression import LinearRegression
from mlscratch.ridge import Ridge


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(3, 1, size=(60, 4))
    return X, X @ [2.0, -1.0, 0.5, 0.0] + 4 + rng.normal(size=60)


@pytest.mark.parametrize("alpha", [0.1, 10, 1000])
def test_matches_sklearn(data, alpha):
    X, y = data
    ours, theirs = Ridge(alpha).fit(X, y), SkRidge(alpha).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-8)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), atol=1e-8)


def test_no_penalty_is_plain_linear_regression(data):
    np.testing.assert_allclose(Ridge(0).fit(*data).coef_, LinearRegression().fit(*data).coef_)


def test_twin_columns_share_the_weight():
    x = np.arange(10.0)
    coef = Ridge(0.001).fit(np.column_stack([x, x]), 6 * x).coef_
    np.testing.assert_allclose(coef, [3, 3], atol=1e-3)


def test_negative_penalty_is_refused():
    with pytest.raises(ValueError):
        Ridge(-1)
