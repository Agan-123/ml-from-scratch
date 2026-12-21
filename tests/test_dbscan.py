import numpy as np
import pytest
from sklearn.cluster import DBSCAN as SkDBSCAN
from sklearn.datasets import make_moons

from mlscratch.dbscan import DBSCAN
from mlscratch.kmeans import KMeans


def same_groups(a, b):
    """True when both labellings put the same rows together."""
    return np.array_equal(a[:, None] == a, b[:, None] == b)


@pytest.fixture(scope="module")
def moons():
    return make_moons(n_samples=300, noise=0.05, random_state=0)


def test_finds_two_moons_where_kmeans_cannot(moons):
    X, y = moons
    labels = DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
    assert set(labels) == {0, 1}
    assert same_groups(labels, y)
    assert not same_groups(KMeans(k=2).fit(X).labels_, y)


@pytest.mark.parametrize("eps, min_samples", [(0.1, 5), (0.15, 10), (0.3, 3)])
def test_matches_sklearn(moons, eps, min_samples):
    X, _ = moons
    ours = DBSCAN(eps, min_samples).fit(X)
    theirs = SkDBSCAN(eps=eps, min_samples=min_samples).fit(X)
    np.testing.assert_array_equal(ours.labels_, theirs.labels_)
    np.testing.assert_array_equal(ours.core_sample_indices_, theirs.core_sample_indices_)


def test_lonely_point_is_noise():
    X = [[0, 0], [0, 0.1], [0.1, 0], [5, 5]]
    model = DBSCAN(eps=0.5, min_samples=3).fit(X)
    assert list(model.labels_) == [0, 0, 0, -1]
    assert model.n_clusters_ == 1


def test_border_point_joins_but_does_not_spread():
    # 0, 1 and 2 are crowded. 3 is close to 2 only, so it is a border point,
    # and 4 is close to 3 only, so it is not reached.
    X = [[0], [0.1], [0.2], [1.0], [1.9]]
    labels = DBSCAN(eps=0.85, min_samples=3).fit_predict(X)
    assert list(labels) == [0, 0, 0, 0, -1]


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        DBSCAN(eps=0)
