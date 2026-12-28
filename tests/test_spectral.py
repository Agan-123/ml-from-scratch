import numpy as np
import pytest
from sklearn.cluster import SpectralClustering as SklearnSpectral
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.neighbors import kneighbors_graph

from mlscratch.kmeans import KMeans
from mlscratch.metrics import adjusted_rand_index
from mlscratch.spectral import SpectralClustering, neighbour_graph


@pytest.mark.parametrize("make", [
    lambda: make_moons(200, noise=0.06, random_state=0),
    lambda: make_circles(200, noise=0.05, factor=0.4, random_state=0),
])
def test_follows_shapes_that_kmeans_cuts_in_two(make):
    X, y = make()
    assert adjusted_rand_index(y, SpectralClustering(k=2).fit(X).labels_) == 1
    assert adjusted_rand_index(y, KMeans(k=2).fit(X).labels_) < 0.6


def test_graph_matches_sklearn():
    X = np.random.default_rng(0).normal(size=(50, 3))
    named = kneighbors_graph(X, 6).toarray()
    np.testing.assert_array_equal(neighbour_graph(X, 6), (named + named.T) / 2)


def test_same_groups_as_sklearn_when_groups_touch():
    X, _ = make_blobs(200, centers=[[0, 0], [5, 0], [0, 5], [5, 5]], cluster_std=1.1, random_state=3)
    ours = SpectralClustering(k=4, neighbours=10).fit(X).labels_
    theirs = SklearnSpectral(4, affinity="precomputed", random_state=0).fit(neighbour_graph(X, 10)).labels_
    assert adjusted_rand_index(theirs, ours) > 0.95


def test_zeros_count_the_pieces_and_the_tension_is_the_eigenvalue():
    X, _ = make_blobs(90, centers=[[0, 0], [20, 0], [0, 20]], random_state=0)
    model = SpectralClustering(k=3, neighbours=8).fit(X)
    assert np.sum(model.eigenvalues_ < 1e-10) == 3
    assert model.eigenvalues_[3] > 0.01 and model.eigenvalues_[-1] <= 2

    X, _ = make_moons(100, noise=0.1, random_state=0)
    model = SpectralClustering(k=2, neighbours=10).fit(X)
    W, f = neighbour_graph(X, 10), model.embedding_[:, 1]
    # Every line appears twice in the table, hence the half.
    assert np.sum(W * (f[:, None] - f) ** 2) / 2 == pytest.approx(model.eigenvalues_[1])


def test_too_few_neighbours_break_groups_and_too_many_join_them():
    X, y = make_circles(300, noise=0.05, factor=0.4, random_state=0)
    few, right, many = (SpectralClustering(k=2, neighbours=n).fit(X) for n in (3, 10, 60))
    pieces = [np.sum(model.eigenvalues_ < 1e-10) for model in (few, right, many)]
    assert pieces[0] > 2 and pieces[1:] == [2, 1]
    scores = [adjusted_rand_index(y, model.labels_) for model in (few, right, many)]
    assert scores[1] == 1 and max(scores[0], scores[2]) < 0.5


def test_groups_in_separate_pieces_shrink_to_one_spot():
    X, y = make_blobs(60, centers=[[0, 0], [20, 0]], random_state=0)
    spots = SpectralClustering(k=2, neighbours=8).fit(X).embedding_
    for group in (0, 1):
        assert np.ptp(spots[y == group], axis=0).max() < 1e-8


@pytest.mark.parametrize("options", [{"k": 0}, {"neighbours": 0}, {"k": 9}, {"neighbours": 8}])
def test_bad_options_are_refused(options):
    with pytest.raises(ValueError):
        SpectralClustering(**{"k": 2, "neighbours": 3, **options}).fit(np.zeros((8, 2)))
