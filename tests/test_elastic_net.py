import numpy as np
import pytest
from sklearn.linear_model import ElasticNet as SkElasticNet

from mlscratch.elastic_net import ElasticNet
from mlscratch.lasso import Lasso
from mlscratch.ridge import Ridge


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(3, 1, size=(80, 5))
    X[:, 1] += X[:, 0]
    return X, X @ [2.0, -1.0, 0.0, 0.0, 0.5] + 4 + rng.normal(size=80)


@pytest.mark.parametrize("alpha", [0.05, 0.5])
@pytest.mark.parametrize("l1_ratio", [0.2, 0.5, 0.9])
def test_matches_sklearn(data, alpha, l1_ratio):
    X, y = data
    ours = ElasticNet(alpha, l1_ratio).fit(X, y)
    theirs = SkElasticNet(alpha=alpha, l1_ratio=l1_ratio, tol=1e-12, max_iter=100_000).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-5)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), atol=1e-5)


def test_the_two_ends_are_lasso_and_ridge(data):
    X, y = data
    np.testing.assert_allclose(ElasticNet(0.3, l1_ratio=1).fit(X, y).coef_, Lasso(0.3).fit(X, y).coef_)
    # Our ridge does not divide the squared errors by the rows, so its alpha is rows times larger.
    ridge = Ridge(0.3 * len(X)).fit(X, y)
    np.testing.assert_allclose(ElasticNet(0.3, l1_ratio=0).fit(X, y).coef_, ridge.coef_, atol=1e-7)


def test_look_alike_columns_share_the_weight_where_lasso_picks_one():
    rng = np.random.default_rng(1)
    signal, useless = rng.normal(size=(2, 200))
    X = np.column_stack([signal, signal, useless])  # an exact copy
    y = 3 * signal + 0.1 * rng.normal(size=200)
    lasso, net = Lasso(0.2).fit(X, y).coef_, ElasticNet(0.2, 0.5).fit(X, y).coef_
    assert lasso[0] > 2 and lasso[1] == pytest.approx(0, abs=1e-8)
    assert net[0] == pytest.approx(net[1], abs=1e-6) and net[0] > 1
    assert net[2] == 0  # and the useless column is still dropped


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        ElasticNet(-1)
    with pytest.raises(ValueError):
        ElasticNet(l1_ratio=1.5)
