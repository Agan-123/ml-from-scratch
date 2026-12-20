import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression as SkLogistic

from mlscratch.logistic_regression import LogisticRegression
from mlscratch.preprocessing import StandardScaler
from mlscratch.softmax_regression import SoftmaxRegression, softmax


@pytest.fixture
def iris():
    data = load_iris()
    return StandardScaler().fit_transform(data.data), data.target


def test_softmax_gives_probabilities_even_for_huge_scores():
    result = softmax(np.array([[0.0, 0.0], [1e9, 0.0], [np.log(3), 0.0]]))
    np.testing.assert_allclose(result, [[0.5, 0.5], [1, 0], [0.75, 0.25]])


@pytest.mark.filterwarnings("ignore:'C' was deprecated")
def test_matches_sklearn_with_the_same_penalty(iris):
    X, y = iris
    l2 = 0.01
    ours = SoftmaxRegression(steps=5000, l2=l2).fit(X, y)
    # scikit-learn sums the loss over rows, so its C is 1 / (l2 * rows).
    theirs = SkLogistic(C=1 / (l2 * len(X)), tol=1e-10, max_iter=1000).fit(X, y)
    np.testing.assert_allclose(ours.coef_.T, theirs.coef_, atol=1e-3)
    np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X), atol=1e-3)


def test_two_classes_give_logistic_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    y = (X @ [2, -1] + rng.normal(size=100) > 0).astype(int)
    # Softmax splits each weight over two classes, which halves the penalty.
    two = SoftmaxRegression(steps=5000, l2=0.02).fit(X, y)
    one = LogisticRegression(steps=5000, l2=0.01).fit(X, y)
    np.testing.assert_allclose(two.predict_proba(X)[:, 1], one.predict_proba(X), atol=1e-6)


def test_predicts_the_original_labels(iris):
    X, y = iris
    names = np.array(["setosa", "versicolor", "virginica"])[y]
    assert np.mean(SoftmaxRegression().fit(X, names).predict(X) == names) > 0.95


def test_loss_never_goes_up(iris):
    losses = SoftmaxRegression(steps=200).fit(*iris).losses_
    assert losses[0] == pytest.approx(np.log(3))  # knowing nothing: 1/3 each
    assert np.all(np.diff(losses) <= 1e-12)
