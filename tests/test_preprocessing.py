import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler as SkScaler

from mlscratch.preprocessing import StandardScaler, train_test_split


def test_split_keeps_every_row_once_and_pairs_together():
    X = np.arange(20).reshape(-1, 1)
    X_train, X_test, y_train, y_test = train_test_split(X, X[:, 0] * 10)
    assert len(X_test) == 5
    assert sorted(np.concatenate([X_train, X_test])[:, 0]) == list(range(20))
    np.testing.assert_array_equal(X_train[:, 0] * 10, y_train)
    np.testing.assert_array_equal(X_test[:, 0] * 10, y_test)


def test_split_refuses_an_empty_part():
    with pytest.raises(ValueError):
        train_test_split([[1], [2]], [1, 2], test_size=0)


def test_scaler_matches_sklearn_on_unseen_data():
    rng = np.random.default_rng(0)
    train, new = rng.normal(5, 3, (40, 3)), rng.normal(5, 3, (10, 3))
    np.testing.assert_allclose(
        StandardScaler().fit(train).transform(new), SkScaler().fit(train).transform(new)
    )


def test_constant_column_becomes_zero():
    np.testing.assert_array_equal(StandardScaler().fit_transform([[7.0], [7.0]]), [[0], [0]])
