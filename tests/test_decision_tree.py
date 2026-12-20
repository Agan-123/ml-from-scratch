import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier as SkTree

from mlscratch.decision_tree import DecisionTreeClassifier
from mlscratch.metrics import accuracy
from mlscratch.preprocessing import train_test_split


def test_learns_xor_which_no_straight_line_can():
    X, y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]
    assert list(DecisionTreeClassifier().fit(X, y).predict(X)) == y


def test_about_as_good_as_sklearn():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    ours = DecisionTreeClassifier(max_depth=4).fit(X_train, y_train)
    theirs = SkTree(max_depth=4, random_state=0).fit(X_train, y_train)
    assert ours.depth() <= 4
    assert accuracy(y_test, ours.predict(X_test)) >= theirs.score(X_test, y_test) - 0.03


def test_full_tree_remembers_the_training_data():
    X, y = load_breast_cancer(return_X_y=True)
    assert accuracy(y, DecisionTreeClassifier().fit(X, y).predict(X)) == 1


def test_same_rows_with_different_labels_make_a_leaf():
    model = DecisionTreeClassifier().fit(np.ones((3, 2)), ["a", "b", "b"])
    assert model.depth() == 0
    assert list(model.predict([[1, 1]])) == ["b"]
