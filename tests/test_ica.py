import numpy as np
import pytest
from sklearn.decomposition import FastICA as SklearnICA

from mlscratch.ica import FastICA
from mlscratch.pca import PCA

MIXING = np.array([[1.0, 0.5, 1.5], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]])


@pytest.fixture(scope="module")
def signals():
    """A sine wave, a square wave and a saw, each with a little noise."""
    t = np.linspace(0, 8, 2000)
    S = np.column_stack([np.sin(2 * t), np.sign(np.sin(3 * t)), 2 * (t % 1) - 1])
    return S + np.random.default_rng(0).normal(0, 0.1, S.shape)


def match(true, found):
    """For every true source, the correlation with the found one most like it, without sign."""
    k = true.shape[1]
    return np.abs(np.corrcoef(true.T, found.T)[:k, k:]).max(axis=1)


def test_takes_mixed_signals_apart_where_pca_cannot(signals):
    X = signals @ MIXING
    assert match(signals, FastICA(3).fit(X).transform(X)).min() > 0.99
    assert match(signals, PCA(3).fit(X).transform(X)).min() < 0.9


def test_finds_the_same_sources_as_sklearn(signals):
    X = signals @ MIXING
    theirs = SklearnICA(3, whiten="unit-variance", tol=1e-8, max_iter=1000, random_state=0).fit_transform(X)
    assert match(theirs, FastICA(3, tol=1e-12).fit(X).transform(X)).min() > 1 - 1e-6


def test_sources_have_no_correlation_and_mix_back_to_the_data(signals):
    X = signals @ MIXING + 5
    model = FastICA(3).fit(X)
    S = model.transform(X)
    np.testing.assert_allclose(S.T @ S / len(S), np.eye(3), atol=1e-8)
    np.testing.assert_allclose(model.inverse_transform(S), X)


def test_more_recordings_than_sources(signals):
    X = signals @ np.random.default_rng(1).normal(size=(3, 6))
    assert match(signals, FastICA(3).fit(X).transform(X)).min() > 0.98


def test_the_size_of_the_mix_does_not_matter(signals):
    X = signals @ MIXING
    small = FastICA(3).fit(X * 1e-6).transform(X * 1e-6)
    np.testing.assert_allclose(np.abs(small), np.abs(FastICA(3).fit(X).transform(X)), atol=1e-6)


def test_bell_curves_cannot_be_told_apart():
    rng = np.random.default_rng(0)
    mix = np.array([[1, 1], [-1, 1]]) / np.sqrt(2)  # turned by 45 degrees
    worst = {}
    for name, draw in (("bells", rng.normal), ("flat", rng.uniform)):
        scores = []
        for _ in range(20):
            S = draw(size=(2000, 2))
            scores.append(match(S, FastICA(2).fit(S @ mix).transform(S @ mix)).min())
        worst[name] = min(scores)
    assert worst["flat"] > 0.98
    assert worst["bells"] < 0.85


def test_refuses_more_sources_than_there_are_directions():
    x = np.random.default_rng(0).uniform(size=(50, 1))
    with pytest.raises(ValueError):
        FastICA(2).fit(np.hstack([x, 2 * x]))  # the second column says nothing new
    with pytest.raises(ValueError):
        FastICA(0).fit(x)
