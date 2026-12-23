import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier as SkAdaBoost
from sklearn.tree import DecisionTreeClassifier as SkTree

from mlscratch.adaboost import AdaBoostClassifier, best_stump
from mlscratch.metrics import accuracy
from mlscratch.preprocessing import train_test_split


def test_best_stump_matches_trying_every_threshold():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y = np.where(X[:, 1] + rng.normal(0, 0.5, 30) > 0, 1, -1)
    weights = rng.random(30)
    stump, error = best_stump(X, y, weights)

    def weighted_error(feature, threshold, sign):
        guess = np.where(X[:, feature] > threshold, sign, -sign)
        return weights[guess != y].sum() / weights.sum()

    slowest = min(weighted_error(f, t, s) for f in range(3) for t in X[:, f] for s in (1, -1))
    assert error == pytest.approx(slowest)
    assert weighted_error(stump.feature, stump.threshold, stump.sign) == pytest.approx(error)


def test_each_new_stump_faces_weights_where_the_last_one_is_a_coin_flip():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 2))
    y = np.where(X.sum(axis=1) > 0, 1, -1)
    weights = np.full(100, 0.01)
    stump, error = best_stump(X, y, weights)
    alpha = 0.5 * np.log((1 - error) / error)
    weights = weights * np.exp(-alpha * y * stump.predict(X))
    assert weights[stump.predict(X) != y].sum() / weights.sum() == pytest.approx(0.5)


def test_many_stumps_draw_a_diagonal_line_that_one_stump_cannot():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, (400, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    one = AdaBoostClassifier(rounds=1).fit(X_train, y_train)
    many = AdaBoostClassifier(rounds=200).fit(X_train, y_train)
    assert accuracy(y_test, one.predict(X_test)) < 0.8
    # Stumps only ask about one column, so together they draw the diagonal as
    # a staircase. That is close, but not exact, between training points.
    assert accuracy(y_test, many.predict(X_test)) > 0.9


def test_agrees_with_sklearn_on_tumours():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    ours = AdaBoostClassifier(rounds=50).fit(X_train, y_train).predict(X_test)
    theirs = SkAdaBoost(SkTree(max_depth=1), n_estimators=50).fit(X_train, y_train).predict(X_test)
    assert accuracy(y_test, ours) > 0.95
    assert abs(accuracy(y_test, ours) - accuracy(y_test, theirs)) < 0.02
    assert np.mean(ours == theirs) > 0.97


def test_stops_after_a_perfect_stump_and_keeps_the_labels():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array(["no", "no", "yes", "yes"])
    model = AdaBoostClassifier().fit(X, y)
    assert len(model.stumps_) == 1
    np.testing.assert_array_equal(model.predict([[0.0], [2.4], [2.6], [9.0]]), ["no", "no", "yes", "yes"])


def test_needs_two_classes():
    with pytest.raises(ValueError):
        AdaBoostClassifier().fit([[0.0], [1.0], [2.0]], [0, 1, 2])
