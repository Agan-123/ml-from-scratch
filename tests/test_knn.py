import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier

from mlscratch.knn import KNNClassifier
from mlscratch.preprocessing import train_test_split


def test_matches_sklearn_on_iris():
    X, y = load_iris(return_X_y=True)
    X = X + np.random.default_rng(0).normal(0, 1e-3, X.shape)  # no equal distances
    X_train, X_test, y_train, _ = train_test_split(X, y)
    for k in (1, 5, 9):
        theirs = KNeighborsClassifier(k).fit(X_train, y_train)
        np.testing.assert_array_equal(
            KNNClassifier(k).fit(X_train, y_train).predict(X_test), theirs.predict(X_test)
        )


def test_works_with_text_labels():
    model = KNNClassifier(k=1).fit([[0], [10]], ["cat", "dog"])
    assert list(model.predict([[1], [8]])) == ["cat", "dog"]


def test_bad_k_is_refused():
    with pytest.raises(ValueError):
        KNNClassifier(k=0)
    with pytest.raises(ValueError):
        KNNClassifier(k=3).fit([[1], [2]], [0, 1])
