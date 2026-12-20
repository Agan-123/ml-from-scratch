import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SkLogistic

from mlscratch.logistic_regression import LogisticRegression, sigmoid


def test_sigmoid_handles_huge_numbers():
    np.testing.assert_allclose(sigmoid(np.array([-1e9, 0, 1e9])), [0, 0.5, 1], atol=1e-12)


def test_matches_sklearn_with_the_same_penalty():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = (X @ [2, -1] + rng.normal(size=200) > 0).astype(int)
    l2 = 0.01
    ours = LogisticRegression(steps=5000, l2=l2).fit(X, y)
    # scikit-learn sums the loss over rows, so its C is 1 / (l2 * rows).
    theirs = SkLogistic(C=1 / (l2 * len(X)), tol=1e-10).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_[0], atol=1e-4)
    np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X)[:, 1], atol=1e-4)


def test_other_labels_are_refused():
    with pytest.raises(ValueError):
        LogisticRegression().fit([[1], [2]], [1, 2])
