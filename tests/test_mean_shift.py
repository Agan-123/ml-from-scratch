import numpy as np
import pytest
from sklearn.cluster import MeanShift as SkMeanShift
from sklearn.datasets import make_blobs

from mlscratch.mean_shift import MeanShift


def same_groups(a, b):
    """True when both labellings put the same rows together."""
    return np.array_equal(a[:, None] == a, b[:, None] == b)


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(200, centers=[[0, 0], [6, 0], [0, 6]], cluster_std=0.8, random_state=0)


def test_finds_the_number_of_groups_by_itself(blobs):
    X, y = blobs
    model = MeanShift(bandwidth=2).fit(X)
    assert len(model.centers_) == 3
    assert same_groups(model.labels_, y)


@pytest.mark.parametrize("bandwidth", [2, 3])
def test_matches_sklearn(blobs, bandwidth):
    X, _ = blobs
    ours = MeanShift(bandwidth).fit(X)
    theirs = SkMeanShift(bandwidth=bandwidth).fit(X)
    assert same_groups(ours.labels_, theirs.labels_)
    # Put both lists of centres in the same order before comparing them.
    ours_sorted = ours.centers_[np.lexsort(ours.centers_.round().T)]
    theirs_sorted = theirs.cluster_centers_[np.lexsort(theirs.cluster_centers_.round().T)]
    np.testing.assert_allclose(ours_sorted, theirs_sorted, atol=0.05)


def test_a_huge_bandwidth_gives_one_group_at_the_mean(blobs):
    X, _ = blobs
    np.testing.assert_allclose(MeanShift(bandwidth=100).fit(X).centers_, [X.mean(axis=0)])


def test_a_tiny_bandwidth_leaves_every_point_alone():
    X = [[0.0], [1.0], [2.0]]
    assert len(MeanShift(bandwidth=0.5).fit(X).centers_) == 3


def test_centres_are_places_where_points_stop_climbing(blobs):
    X, _ = blobs
    for centre in MeanShift(bandwidth=2).fit(X).centers_:
        near = np.linalg.norm(X - centre, axis=1) <= 2
        np.testing.assert_allclose(X[near].mean(axis=0), centre, atol=1e-6)


def test_new_points_join_the_nearest_centre(blobs):
    X, _ = blobs
    model = MeanShift(bandwidth=2).fit(X)
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    assert model.predict([[6, 0.5]])[0] == model.predict([[5, -0.5]])[0]


def test_bad_bandwidth_is_refused():
    with pytest.raises(ValueError):
        MeanShift(bandwidth=0)
