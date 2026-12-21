import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor as SkBoosting

from mlscratch.gradient_boosting import GradientBoostingRegressor
from mlscratch.metrics import r2_score
from mlscratch.preprocessing import train_test_split
from mlscratch.regression_tree import DecisionTreeRegressor


@pytest.fixture(scope="module")
def diabetes():
    X, y = load_diabetes(return_X_y=True)
    return train_test_split(X, y)


def test_matches_sklearn(diabetes):
    X_train, X_test, y_train, _ = diabetes
    # scikit-learn trees round X to float32. Doing the same here keeps
    # nearly equal values from being split differently.
    X_train, X_test = X_train.astype(np.float32), X_test.astype(np.float32)
    ours = GradientBoostingRegressor(n_trees=30, max_depth=2).fit(X_train, y_train)
    theirs = SkBoosting(n_estimators=30, max_depth=2, random_state=0).fit(X_train, y_train)
    np.testing.assert_allclose(ours.predict(X_test), theirs.predict(X_test))


def test_beats_one_tree(diabetes):
    X_train, X_test, y_train, y_test = diabetes
    boosted = GradientBoostingRegressor(n_trees=100, learning_rate=0.05, max_depth=2)
    tree = DecisionTreeRegressor(max_depth=4)
    boosted_r2 = r2_score(y_test, boosted.fit(X_train, y_train).predict(X_test))
    tree_r2 = r2_score(y_test, tree.fit(X_train, y_train).predict(X_test))
    assert boosted_r2 > tree_r2 + 0.05


def test_training_error_never_rises(diabetes):
    X_train, _, y_train, _ = diabetes
    errors = GradientBoostingRegressor(n_trees=50).fit(X_train, y_train).train_errors_
    assert np.all(np.diff(errors) <= 1e-9)


def test_staged_predict_ends_at_predict(diabetes):
    X_train, X_test, y_train, _ = diabetes
    model = GradientBoostingRegressor(n_trees=10).fit(X_train, y_train)
    stages = list(model.staged_predict(X_test))
    assert len(stages) == 10
    np.testing.assert_allclose(stages[-1], model.predict(X_test))
    # The stages are snapshots, not one array changed in place.
    assert not np.allclose(stages[0], stages[-1])


def test_subsample_changes_with_seed_only(diabetes):
    X_train, X_test, y_train, _ = diabetes

    def fit(seed):
        model = GradientBoostingRegressor(n_trees=10, subsample=0.5, seed=seed)
        return model.fit(X_train, y_train).predict(X_test)

    np.testing.assert_array_equal(fit(1), fit(1))
    assert not np.allclose(fit(1), fit(2))


def test_no_trees_predicts_the_mean():
    model = GradientBoostingRegressor(n_trees=0).fit([[1], [2], [3]], [1, 2, 6])
    np.testing.assert_allclose(model.predict([[0], [9]]), [3, 3])


@pytest.mark.parametrize("option", [{"learning_rate": 0}, {"subsample": 1.5}])
def test_bad_options_are_refused(option):
    with pytest.raises(ValueError):
        GradientBoostingRegressor(**option)
