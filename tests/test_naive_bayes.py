import numpy as np
from sklearn.datasets import load_digits, load_iris
from sklearn.naive_bayes import GaussianNB as SkNB

from mlscratch.naive_bayes import GaussianNB


def test_matches_sklearn_on_iris():
    X, y = load_iris(return_X_y=True)
    ours, theirs = GaussianNB().fit(X, y), SkNB().fit(X, y)
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))
    np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X), atol=1e-8)


def test_constant_columns_do_not_break_it():
    X, y = load_digits(return_X_y=True)  # some pixels are always 0
    proba = GaussianNB().fit(X, y).predict_proba(X)
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1)
