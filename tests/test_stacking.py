import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_wine
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression as SkLinear
from sklearn.linear_model import Ridge as SkRidge
from sklearn.neighbors import KNeighborsRegressor

from mlscratch.cross_validation import k_fold
from mlscratch.linear_regression import LinearRegression
from mlscratch.metrics import accuracy
from mlscratch.naive_bayes import GaussianNB
from mlscratch.preprocessing import train_test_split
from mlscratch.ridge import Ridge
from mlscratch.softmax_regression import SoftmaxRegression
from mlscratch.stacking import Stacking


class Memory:
    """Knows every training row by heart, and says 0 for all others."""

    def fit(self, X, y):
        self.seen_ = {tuple(row): value for row, value in zip(X, y)}
        return self

    def predict(self, X):
        return np.array([self.seen_.get(tuple(row), 0.0) for row in X])


class Neighbours(KNeighborsRegressor):
    def __init__(self):
        super().__init__(n_neighbors=10)


def test_matches_sklearn_with_the_same_folds():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, _ = train_test_split(X, y)
    ours = Stacking([lambda: Ridge(0.1), Neighbours], LinearRegression, k=5).fit(X_train, y_train)
    theirs = StackingRegressor(
        [("ridge", SkRidge(0.1)), ("neighbours", KNeighborsRegressor(10))], SkLinear(),
        cv=list(k_fold(len(X_train), 5)),
    ).fit(X_train, y_train)
    np.testing.assert_allclose(ours.final_.coef_, theirs.final_estimator_.coef_)
    np.testing.assert_allclose(ours.predict(X_test), theirs.predict(X_test))


def test_does_not_trust_a_model_that_only_remembers():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X @ [1.0, 2.0, 3.0] + rng.normal(0, 1, 200)
    model = Stacking([Memory, LinearRegression], LinearRegression).fit(X, y)
    # Memory is perfect on its training rows, but every row is judged by models that never saw it.
    assert model.final_.coef_[0] == pytest.approx(0, abs=1e-9)
    assert model.final_.coef_[1] == pytest.approx(1, abs=0.05)


def test_stacks_the_probabilities_of_classifiers():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X[:, :3], y)
    model = Stacking([GaussianNB, GaussianNB], SoftmaxRegression, use="predict_proba").fit(X_train, y_train)
    assert model.columns(X_test).shape == (len(X_test), 6)  # 3 classes from each of the 2 models
    alone = accuracy(y_test, GaussianNB().fit(X_train, y_train).predict(X_test))
    assert accuracy(y_test, model.predict(X_test)) >= alone - 0.05
    np.testing.assert_allclose(model.predict_proba(X_test).sum(axis=1), 1)


def test_a_fold_without_one_of_the_classes_is_reported():
    X, y = np.arange(20.0)[:, None], np.array(["a"] * 10 + ["b"] * 9 + ["c"])
    with pytest.raises(ValueError, match="class"):
        Stacking([GaussianNB], SoftmaxRegression, use="predict_proba").fit(X, y)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        Stacking([], LinearRegression)
    with pytest.raises(ValueError):
        Stacking([Ridge], LinearRegression, use="guess")
