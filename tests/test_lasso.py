import numpy as np
import pytest
from sklearn.linear_model import Lasso as SkLasso

from mlscratch.lasso import Lasso, soft_threshold


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(3, 1, size=(80, 5))
    X[:, 1] += X[:, 0]  # related columns make the weights depend on each other
    return X, X @ [2.0, -1.0, 0.0, 0.0, 0.5] + 4 + rng.normal(size=80)


def test_soft_threshold_shrinks_and_cuts_to_zero():
    assert [soft_threshold(v, 2) for v in (5, 1, -1, -5)] == [3, 0, 0, -3]


@pytest.mark.parametrize("alpha", [0.01, 0.1, 0.5])
def test_matches_sklearn(data, alpha):
    X, y = data
    ours, theirs = Lasso(alpha).fit(X, y), SkLasso(alpha, tol=1e-12).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-5)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), atol=1e-5)


def test_useless_columns_get_exactly_zero(data):
    coef = Lasso(0.3).fit(*data).coef_
    assert coef[2] == 0 and coef[3] == 0
    assert coef[0] != 0


def test_constant_column_gets_zero(data):
    X, y = data
    coef = Lasso(0.1).fit(np.column_stack([X, np.ones(len(X))]), y).coef_
    assert coef[-1] == 0
    assert np.isfinite(coef).all()


def test_negative_penalty_is_refused():
    with pytest.raises(ValueError):
        Lasso(-1)
