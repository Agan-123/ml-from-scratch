import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier as SkForest

from mlscratch.decision_tree import DecisionTreeClassifier
from mlscratch.metrics import accuracy
from mlscratch.preprocessing import train_test_split
from mlscratch.random_forest import RandomForestClassifier


@pytest.fixture(scope="module")
def cancer():
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y)


@pytest.fixture(scope="module")
def forest(cancer):
    X_train, _, y_train, _ = cancer
    return RandomForestClassifier(n_trees=50).fit(X_train, y_train)


def test_tree_with_few_columns_per_split_still_fits_its_data(cancer):
    X_train, _, y_train, _ = cancer
    tree = DecisionTreeClassifier(max_features=1).fit(X_train, y_train)
    assert accuracy(y_train, tree.predict(X_train)) == 1


def test_beats_one_tree_and_is_close_to_sklearn(cancer, forest):
    X_train, X_test, y_train, y_test = cancer
    ours = accuracy(y_test, forest.predict(X_test))
    tree = accuracy(y_test, DecisionTreeClassifier().fit(X_train, y_train).predict(X_test))
    theirs = SkForest(n_estimators=50, random_state=0).fit(X_train, y_train).score(X_test, y_test)
    assert ours > tree
    assert ours >= theirs - 0.03


def test_out_of_bag_score_estimates_test_accuracy(cancer, forest):
    _, X_test, _, y_test = cancer
    assert forest.oob_score_ == pytest.approx(accuracy(y_test, forest.predict(X_test)), abs=0.05)


def test_one_tree_without_randomness_is_a_plain_tree(cancer):
    X_train, X_test, y_train, _ = cancer
    one = RandomForestClassifier(n_trees=1, max_features=None, bootstrap=False)
    tree = DecisionTreeClassifier().fit(X_train, y_train)
    np.testing.assert_array_equal(one.fit(X_train, y_train).predict(X_test), tree.predict(X_test))


def test_probabilities_are_vote_shares_and_labels_are_kept():
    X = [[0], [1], [2], [10], [11], [12]]
    y = ["low"] * 3 + ["high"] * 3
    model = RandomForestClassifier(n_trees=20).fit(X, y)
    proba = model.predict_proba([[1], [11]])
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert list(model.predict([[1], [11]])) == ["low", "high"]


def test_same_seed_same_forest(cancer):
    X_train, X_test, y_train, _ = cancer
    a = RandomForestClassifier(n_trees=5, seed=3).fit(X_train, y_train).predict_proba(X_test)
    b = RandomForestClassifier(n_trees=5, seed=3).fit(X_train, y_train).predict_proba(X_test)
    np.testing.assert_array_equal(a, b)
