import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor as SkBoosting

from mlscratch.gradient_boosting import GradientBoostingClassifier, GradientBoostingRegressor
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


@pytest.fixture(scope="module")
def tumours():
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y)


def test_classifier_matches_sklearn(tumours):
    from sklearn.ensemble import GradientBoostingClassifier as SkClassifier

    X_train, _, y_train, _ = tumours
    X_train = X_train.astype(np.float32)
    ours = GradientBoostingClassifier(n_trees=30, max_depth=2).fit(X_train, y_train)
    theirs = SkClassifier(n_estimators=30, max_depth=2, random_state=0).fit(X_train, y_train)
    # Compared on the training rows: in a few small leaves, two questions on
    # different columns split those rows in exactly the same way, and
    # scikit-learn breaks such ties at random. Both choices give the same
    # answer for every training row, but not always for new rows.
    for ours_stage, theirs_stage in zip(
        ours.staged_log_odds(X_train), theirs.staged_decision_function(X_train)
    ):
        np.testing.assert_allclose(ours_stage, theirs_stage.ravel(), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(ours.predict_proba(X_train), theirs.predict_proba(X_train), rtol=1e-6)


def test_classifier_is_accurate_and_its_loss_falls(tumours):
    X_train, X_test, y_train, y_test = tumours
    model = GradientBoostingClassifier(n_trees=100, max_depth=2).fit(X_train, y_train)
    assert np.mean(model.predict(X_test) == y_test) > 0.93
    assert np.all(np.diff(model.train_losses_) < 0)


def test_classifier_keeps_the_class_names():
    X = [[0], [1], [2], [3], [4], [5]]
    y = ["no", "no", "no", "yes", "yes", "yes"]
    model = GradientBoostingClassifier(n_trees=20, max_depth=1).fit(X, y)
    assert list(model.predict([[0.5], [4.5]])) == ["no", "yes"]
    proba = model.predict_proba([[0.5], [4.5]])
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert proba[0, 1] < 0.5 < proba[1, 1]


def test_classifier_with_no_trees_predicts_the_share():
    model = GradientBoostingClassifier(n_trees=0).fit([[1], [2], [3], [4]], [0, 1, 1, 1])
    np.testing.assert_allclose(model.predict_proba([[9]])[:, 1], [0.75])


def test_classifier_needs_two_classes():
    with pytest.raises(ValueError):
        GradientBoostingClassifier().fit([[1], [2], [3]], [1, 1, 1])


@pytest.fixture(scope="module")
def wine():
    from sklearn.datasets import load_wine

    X, y = load_wine(return_X_y=True)
    return train_test_split(X.astype(np.float32), y)


def test_three_classes_match_sklearn(wine):
    from sklearn.ensemble import GradientBoostingClassifier as SkClassifier

    X_train, _, y_train, _ = wine
    ours = GradientBoostingClassifier(n_trees=15, max_depth=2).fit(X_train, y_train)
    theirs = SkClassifier(n_estimators=15, max_depth=2, random_state=0).fit(X_train, y_train)
    # Compared on the training rows, for the same reason as with two classes.
    np.testing.assert_allclose(ours.predict_proba(X_train), theirs.predict_proba(X_train), rtol=1e-5)


def test_three_classes_are_told_apart_and_the_loss_falls(wine):
    X_train, X_test, y_train, y_test = wine
    names = np.array(["red", "white", "rose"])
    model = GradientBoostingClassifier(n_trees=40, max_depth=2).fit(X_train, names[y_train])
    assert np.mean(model.predict(X_test) == names[y_test]) > 0.93
    assert np.all(np.diff(model.train_losses_) < 0)
    assert len(model.trees_) == 40 and len(model.trees_[0]) == 3
    assert model.decision_function(X_test).shape == (len(X_test), 3)
    np.testing.assert_allclose(model.predict_proba(X_test).sum(axis=1), 1)


def test_three_classes_with_no_trees_predict_the_shares():
    model = GradientBoostingClassifier(n_trees=0).fit([[1], [2], [3], [4]], [0, 1, 2, 2])
    np.testing.assert_allclose(model.predict_proba([[9]]), [[0.25, 0.25, 0.5]])
