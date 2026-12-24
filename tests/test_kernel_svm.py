import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_circles, make_moons
from sklearn.svm import SVC

from mlscratch.kernel_svm import KernelSVM, rbf_kernel
from mlscratch.metrics import accuracy
from mlscratch.preprocessing import StandardScaler, train_test_split
from mlscratch.svm import LinearSVM


def test_kernel_is_one_at_distance_zero_and_falls_with_distance():
    K = rbf_kernel([[0, 0]], [[0, 0], [1, 0], [3, 4]], gamma=0.1)
    np.testing.assert_allclose(K, [[1, np.exp(-0.1), np.exp(-2.5)]])


def test_separates_circles_where_a_straight_line_cannot():
    X, y = make_circles(200, noise=0.05, factor=0.5, random_state=0)
    assert accuracy(y, KernelSVM().fit(X, y).predict(X)) == 1
    assert accuracy(y, LinearSVM(steps=500).fit(X, y).predict(X)) < 0.7


@pytest.mark.parametrize("C, gamma", [(0.1, 1.0), (1, 0.5), (100, 5.0)])
def test_matches_sklearn(C, gamma):
    X, y = make_moons(200, noise=0.25, random_state=0)
    ours = KernelSVM(C=C, gamma=gamma, tol=1e-6).fit(X, y)
    theirs = SVC(C=C, gamma=gamma, tol=1e-6).fit(X, y)
    np.testing.assert_allclose(ours.decision_function(X), theirs.decision_function(X), atol=1e-3)
    np.testing.assert_array_equal(ours.support_, np.sort(theirs.support_))


def test_default_gamma_and_accuracy_match_sklearn_on_tumours():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    ours = KernelSVM().fit(X_train, y_train).predict(X_test)
    np.testing.assert_array_equal(ours, SVC().fit(X_train, y_train).predict(X_test))


def test_only_support_vectors_matter():
    X, y = make_moons(200, noise=0.2, random_state=1)
    model = KernelSVM(gamma=1.0, tol=1e-6).fit(X, y)
    assert len(model.support_) < len(X) / 2
    again = KernelSVM(gamma=1.0, tol=1e-6).fit(X[model.support_], y[model.support_])
    np.testing.assert_allclose(again.decision_function(X), model.decision_function(X), atol=1e-3)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        KernelSVM(C=0)
    with pytest.raises(ValueError):
        KernelSVM(gamma=-1)
    with pytest.raises(ValueError):
        KernelSVM().fit([[1], [2]], [1, 1])
