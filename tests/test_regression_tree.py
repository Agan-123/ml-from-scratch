import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.tree import DecisionTreeRegressor as SkTree

from mlscratch.metrics import r2_score
from mlscratch.preprocessing import train_test_split
from mlscratch.regression_tree import DecisionTreeRegressor


@pytest.fixture(scope="module")
def diabetes():
    X, y = load_diabetes(return_X_y=True)
    return train_test_split(X, y)


def test_learns_a_step():
    X = [[1], [2], [3], [10], [11], [12]]
    y = [5, 5, 5, 20, 20, 20]
    model = DecisionTreeRegressor().fit(X, y)
    assert model.depth() == 1
    np.testing.assert_allclose(model.predict([[0], [6], [7], [100]]), [5, 5, 20, 20])


@pytest.mark.parametrize("depth, leaf", [(2, 1), (4, 1), (4, 10)])
def test_matches_sklearn(diabetes, depth, leaf):
    X_train, X_test, y_train, _ = diabetes
    ours = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf).fit(X_train, y_train)
    theirs = SkTree(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X_train, y_train)
    np.testing.assert_allclose(ours.predict(X_test), theirs.predict(X_test))


def test_full_tree_remembers_the_training_data(diabetes):
    X_train, _, y_train, _ = diabetes
    model = DecisionTreeRegressor().fit(X_train, y_train)
    assert r2_score(y_train, model.predict(X_train)) == 1


def test_min_samples_leaf_keeps_leaves_large(diabetes):
    X_train, _, y_train, _ = diabetes
    model = DecisionTreeRegressor(min_samples_leaf=20).fit(X_train, y_train)
    assert model.n_leaves() <= len(y_train) // 20


def test_same_rows_make_a_leaf_with_their_mean():
    model = DecisionTreeRegressor().fit(np.ones((3, 2)), [1, 2, 6])
    assert model.depth() == 0
    np.testing.assert_allclose(model.predict([[1, 1]]), [3])
