import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.mixture import GaussianMixture as SkMixture

from mlscratch.gaussian_mixture import GaussianMixture
from mlscratch.kmeans import KMeans


@pytest.fixture
def stretched():
    """Two long, thin, crossing groups of different sizes."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(300, 2)) * [4, 0.3]
    b = rng.normal(size=(100, 2)) * [0.3, 4] + [0, 1]
    return np.vstack([a, b]), np.repeat([0, 1], [300, 100])


def test_matches_sklearn_on_stretched_groups(stretched):
    X, _ = stretched
    ours = GaussianMixture(k=2).fit(X)
    theirs = SkMixture(2, n_init=5, tol=1e-8, random_state=0).fit(X)
    order = np.argsort(ours.weights_), np.argsort(theirs.weights_)  # groups by size
    np.testing.assert_allclose(ours.weights_[order[0]], theirs.weights_[order[1]], atol=1e-3)
    np.testing.assert_allclose(ours.means_[order[0]], theirs.means_[order[1]], atol=1e-2)
    assert ours.score(X) == pytest.approx(theirs.score(X), abs=1e-4)


def test_finds_crossing_groups_that_kmeans_cannot(stretched):
    X, true = stretched

    def agreement(labels):  # group numbers are arbitrary
        return max(np.mean(labels == true), np.mean(labels != true))

    assert agreement(GaussianMixture(k=2).fit(X).predict(X)) > 0.95
    assert agreement(KMeans(k=2).fit(X).labels_) < 0.8


def test_likelihood_never_goes_down():
    X = load_iris().data
    steps = GaussianMixture(k=3).fit(X).log_likelihoods_
    assert len(steps) > 2
    assert np.all(np.diff(steps) >= -1e-10)


def test_responsibilities_are_probabilities():
    X = load_iris().data
    proba = GaussianMixture(k=3).fit(X).predict_proba(X)
    assert proba.min() >= 0
    np.testing.assert_allclose(proba.sum(axis=1), 1)


def test_repeated_points_do_not_crash():
    X = np.vstack([np.zeros((10, 2)), np.ones((10, 2))])
    model = GaussianMixture(k=2).fit(X)
    assert np.isfinite(model.score(X))


def test_bad_k_is_refused():
    with pytest.raises(ValueError):
        GaussianMixture(k=3).fit([[1.0], [2.0]])
