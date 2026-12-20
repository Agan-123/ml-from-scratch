import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.datasets import load_iris

from mlscratch.kmeans import KMeans


def test_finds_three_clear_groups():
    rng = np.random.default_rng(0)
    true = np.repeat([0, 1, 2], 30)
    X = np.array([[0, 0], [10, 0], [0, 10]])[true] + rng.normal(size=(90, 2))
    labels = KMeans(k=3).fit(X).labels_
    # The group numbers are arbitrary, so check which rows are together.
    np.testing.assert_array_equal(labels[:, None] == labels, true[:, None] == true)


def test_as_tight_as_sklearn_on_iris():
    X = load_iris().data
    theirs = SkKMeans(3, n_init=10, random_state=0).fit(X)
    assert KMeans(k=3).fit(X).inertia_ <= theirs.inertia_ * 1.001


def test_identical_rows_do_not_crash():
    assert KMeans(k=2).fit(np.ones((5, 2))).inertia_ == 0


def test_bad_k_is_refused():
    with pytest.raises(ValueError):
        KMeans(k=4).fit([[1], [2]])
