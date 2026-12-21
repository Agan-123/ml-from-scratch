import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC

from mlscratch.metrics import accuracy
from mlscratch.preprocessing import StandardScaler, train_test_split
from mlscratch.svm import LinearSVM


@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = (X @ [2, -1] + 0.5 * rng.normal(size=200) > 0).astype(int)
    return X, y


def sklearn_svm(X, y, l2):
    # scikit-learn sums the hinge losses and puts C in front of them,
    # so its C is 1 / (l2 * rows). Its linear SVC solves the problem exactly.
    return SVC(kernel="linear", C=1 / (l2 * len(X)), tol=1e-8).fit(X, y)


@pytest.mark.parametrize("l2", [0.1, 0.01])
def test_reaches_the_same_minimum_as_sklearn(blobs, l2):
    X, y = blobs
    ours, theirs = LinearSVM(l2=l2).fit(X, y), sklearn_svm(X, y, l2)
    best = ours.objective(X, y, theirs.coef_[0], theirs.intercept_[0])
    assert ours.objective(X, y) == pytest.approx(best, rel=1e-3)
    np.testing.assert_allclose(ours.coef_, theirs.coef_[0], rtol=0.05)


def test_only_support_vectors_matter(blobs):
    X, y = blobs
    model = LinearSVM(l2=0.01).fit(X, y)
    keep = model.support_vectors(X, y, tol=0.05)
    assert len(keep) < len(X) / 2
    # The loss is a mean, so fewer rows weigh more: scale l2 to match.
    again = LinearSVM(l2=0.01 * len(X) / len(keep)).fit(X[keep], y[keep])
    np.testing.assert_allclose(again.coef_, model.coef_, rtol=0.05)


def test_bigger_l2_gives_a_wider_margin(blobs):
    X, y = blobs
    narrow, wide = LinearSVM(l2=0.01).fit(X, y), LinearSVM(l2=1).fit(X, y)
    assert 2 / np.linalg.norm(wide.coef_) > 2 / np.linalg.norm(narrow.coef_)
    assert len(wide.support_vectors(X, y)) > len(narrow.support_vectors(X, y))


def test_about_as_accurate_as_sklearn_on_tumours():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    ours = accuracy(y_test, LinearSVM(l2=0.01).fit(X_train, y_train).predict(X_test))
    theirs = sklearn_svm(X_train, y_train, 0.01).score(X_test, y_test)
    assert ours >= theirs - 0.02


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        LinearSVM(l2=0)
    with pytest.raises(ValueError):
        LinearSVM().fit([[1], [2]], [-1, 1])
