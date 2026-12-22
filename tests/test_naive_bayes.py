import numpy as np
import pytest
from sklearn.datasets import load_digits, load_iris
from sklearn.naive_bayes import GaussianNB as SkNB
from sklearn.naive_bayes import MultinomialNB as SkMultinomial

from mlscratch.naive_bayes import GaussianNB, MultinomialNB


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


def test_multinomial_matches_sklearn_on_counts():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 120)
    # Each class favours different "words" (columns).
    X = rng.poisson(1 + 3 * (np.arange(20) % 3 == y[:, None]))
    for alpha in (1.0, 0.1):
        ours, theirs = MultinomialNB(alpha).fit(X, y), SkMultinomial(alpha=alpha).fit(X, y)
        np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X), atol=1e-10)
        np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))
    with pytest.raises(ValueError):
        MultinomialNB().fit([[-1, 2]], [0])


def test_multinomial_smoothing_survives_an_unseen_word():
    # Class "a" never used word 2; one sighting must not make "a" impossible.
    X, y = [[3, 0, 0], [0, 3, 1]], ["a", "b"]
    proba = MultinomialNB().fit(X, y).predict_proba([[5, 0, 1]])
    assert 0 < proba[0, 0] < 1
    assert MultinomialNB().fit(X, y).predict([[5, 0, 1]])[0] == "a"
