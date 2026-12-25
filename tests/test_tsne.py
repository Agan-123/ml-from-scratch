import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE as SkTSNE
from sklearn.manifold import trustworthiness

from mlscratch.pca import PCA
from mlscratch.tsne import TSNE, _squared_distances, divergence_and_gradient, neighbour_chances


def test_every_point_gets_the_asked_number_of_neighbours():
    rng = np.random.default_rng(0)
    # A crowded group and a spread-out one need very different bell widths.
    X = np.vstack([rng.normal(0, 0.01, (40, 3)), rng.normal(5, 3, (40, 3))])
    P = neighbour_chances(_squared_distances(X), perplexity=12)
    np.testing.assert_allclose(P.sum(axis=1), 1)
    assert np.all(np.diag(P) == 0)
    entropy = -(P * np.log(np.maximum(P, 1e-300))).sum(axis=1)
    np.testing.assert_allclose(np.exp(entropy), 12, rtol=1e-6)


def test_gradient_matches_numerical_gradient():
    rng = np.random.default_rng(1)
    P = rng.random((8, 8))
    np.fill_diagonal(P, 0)
    P = (P + P.T) / (P + P.T).sum()
    Y = rng.normal(size=(8, 2))
    _, gradient = divergence_and_gradient(P, Y)
    for i in np.ndindex(Y.shape):
        step = np.zeros_like(Y)
        step[i] = 1e-6
        up, down = (divergence_and_gradient(P, Y + s)[0] for s in (step, -step))
        assert gradient[i] == pytest.approx((up - down) / 2e-6, abs=1e-6)


def test_map_of_digits_is_as_good_as_sklearns_and_better_than_pca():
    X, _ = load_digits(return_X_y=True)
    X = X[:200]
    ours = TSNE(perplexity=15)
    Y = ours.fit_transform(X)
    theirs = SkTSNE(perplexity=15, method="exact", init="pca", max_iter=750, random_state=0).fit(X)
    assert ours.divergence_ < theirs.kl_divergence_ * 1.1
    # Trustworthiness: are the neighbours on the map real neighbours? 1 is best.
    assert trustworthiness(X, Y) > trustworthiness(X, PCA(2).fit(X).transform(X)) + 0.05


def test_same_data_gives_the_same_map_and_repeated_rows_are_fine():
    X = np.random.default_rng(2).normal(size=(30, 4))
    X[10:20] = X[0]
    first, second = (TSNE(perplexity=5, steps=100).fit_transform(X) for _ in range(2))
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)


def test_perplexity_must_fit_the_number_of_rows():
    with pytest.raises(ValueError):
        TSNE(perplexity=30).fit_transform(np.zeros((20, 3)))
