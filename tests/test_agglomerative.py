import numpy as np
import pytest
from sklearn.cluster import AgglomerativeClustering as SkAgglomerative
from sklearn.datasets import make_blobs, make_moons

from mlscratch.agglomerative import LINKAGES, AgglomerativeClustering


def same_groups(a, b):
    """Group numbers are arbitrary, so compare which points are together."""
    return np.array_equal(a[:, None] == a, b[:, None] == b)


@pytest.mark.parametrize("linkage", LINKAGES)
def test_matches_sklearn(linkage):
    X, _ = make_blobs(120, centers=4, cluster_std=1.5, random_state=0)
    for k in (2, 4, 7):
        ours = AgglomerativeClustering(k, linkage).fit(X).labels_
        theirs = SkAgglomerative(k, linkage=linkage).fit(X).labels_
        assert same_groups(ours, theirs)


@pytest.mark.parametrize("linkage", LINKAGES)
def test_join_distances_never_go_down(linkage):
    X, _ = make_blobs(80, centers=3, random_state=1)
    joins = AgglomerativeClustering(1, linkage).fit(X).join_distances_
    assert len(joins) == 79
    assert np.all(np.diff(joins) >= -1e-9)


def test_join_distances_jump_where_real_groups_are_forced_together():
    X, _ = make_blobs(90, centers=3, cluster_std=0.5, random_state=2)
    joins = AgglomerativeClustering(1, "ward").fit(X).join_distances_
    # The last two joins force the 3 real groups together, and are several times
    # longer than every join inside a group before them.
    assert min(joins[-2:]) > 3 * max(joins[:-2])


def test_single_linkage_follows_the_moons():
    X, true = make_moons(200, noise=0.05, random_state=0)
    assert same_groups(AgglomerativeClustering(2, "single").fit(X).labels_, true)
    assert not same_groups(AgglomerativeClustering(2, "complete").fit(X).labels_, true)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        AgglomerativeClustering(linkage="nearest")
    with pytest.raises(ValueError):
        AgglomerativeClustering(3).fit([[0.0], [1.0]])
