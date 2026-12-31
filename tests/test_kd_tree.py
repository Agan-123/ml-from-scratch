import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.neighbors import NearestNeighbors

from mlscratch.kd_tree import KDTree


@pytest.mark.parametrize("columns", [1, 2, 5])
@pytest.mark.parametrize("k", [1, 7])
def test_matches_sklearn(columns, k):
    rng = np.random.default_rng(columns)
    X, new = rng.normal(size=(500, columns)), rng.normal(size=(50, columns)) * 1.5
    distances, rows = KDTree(X).query(new, k)
    right_distances, right_rows = NearestNeighbors(n_neighbors=k, algorithm="brute").fit(X).kneighbors(new)
    np.testing.assert_allclose(distances, right_distances, atol=1e-7)
    np.testing.assert_array_equal(rows, right_rows)


def test_is_exact_on_digits_too():
    X = load_digits().data
    distances, _ = KDTree(X[100:]).query(X[:100], 3)
    right, _ = NearestNeighbors(n_neighbors=3, algorithm="brute").fit(X[100:]).kneighbors(X[:100])
    np.testing.assert_allclose(distances, right, atol=1e-6)


@pytest.mark.parametrize("leaf_size", [1, 3, 1000])
def test_the_leaf_size_does_not_change_the_answer(leaf_size):
    rng = np.random.default_rng(0)
    X, new = rng.random((300, 2)), rng.random((20, 2))
    np.testing.assert_array_equal(KDTree(X, leaf_size).query(new, 4)[1], KDTree(X).query(new, 4)[1])


def test_copes_with_copies_of_the_same_row():
    X = np.repeat([[0.0, 0.0], [1.0, 1.0]], 50, axis=0)
    distances, rows = KDTree(X, leaf_size=2).query([[0.1, 0.0]], 50)
    np.testing.assert_allclose(distances, 0.1)
    assert sorted(rows[0]) == list(range(50))


def test_few_columns_save_nearly_all_the_work_and_many_save_none():
    rng = np.random.default_rng(0)
    shares = {}
    for columns in (2, 30):
        tree = KDTree(rng.random((4000, columns)))
        tree.query(rng.random((20, columns)), 1)
        shares[columns] = tree.measured_ / (20 * 4000)
    assert shares[2] < 0.02
    assert shares[30] > 0.9


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        KDTree(np.empty((0, 2)))
    with pytest.raises(ValueError):
        KDTree([[1.0], [2.0]], leaf_size=0)
    tree = KDTree([[1.0], [2.0]])
    with pytest.raises(ValueError):
        tree.query([[1.0]], 3)
    with pytest.raises(ValueError):
        tree.query([[1.0]], 0)
    with pytest.raises(ValueError):
        tree.query([[1.0, 2.0]], 1)
