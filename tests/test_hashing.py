import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from mlscratch.hashing import HashedNeighbours


@pytest.fixture(scope="module")
def crowd():
    """3000 rows with 100 columns in 300 groups, and 200 new rows from the same groups."""
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(300, 100))
    X = np.repeat(centres, 10, axis=0) + 0.3 * rng.normal(size=(3000, 100))
    return X, centres[:200] + 0.3 * rng.normal(size=(200, 100))


@pytest.mark.parametrize("degrees", [20, 60, 90])
def test_rows_share_a_drawer_as_often_as_the_angle_says(degrees):
    angle = np.radians(degrees)
    model = HashedNeighbours(n_planes=3, n_tables=20_000).fit([[1.0, 0.0]])
    first, second = model.drawers([[1.0, 0.0], [np.cos(angle), np.sin(angle)]])
    assert np.mean(first == second) == pytest.approx((1 - degrees / 180) ** 3, abs=0.015)


def test_finds_most_neighbours_and_measures_few(crowd):
    X, new = crowd
    model = HashedNeighbours().fit(X)
    cosines, rows = model.query(new, 1)
    distances, right = NearestNeighbors(n_neighbors=1, metric="cosine").fit(X).kneighbors(new)
    found = rows[:, 0] == right[:, 0]
    assert found.mean() > 0.85
    np.testing.assert_allclose(cosines[found], 1 - distances[found], atol=1e-9)
    assert model.measured_ < 0.02 * len(X) * len(new)


def test_more_tables_find_more_and_more_planes_measure_less(crowd):
    X, new = crowd
    right = NearestNeighbors(n_neighbors=1, metric="cosine").fit(X).kneighbors(new, return_distance=False)
    found, measured = {}, {}
    for planes, tables in ((12, 2), (12, 20), (6, 2)):
        model = HashedNeighbours(planes, tables).fit(X)
        found[planes, tables] = np.mean(model.query(new)[1] == right)
        measured[planes, tables] = model.measured_
    assert found[12, 20] > found[12, 2] + 0.2
    assert measured[12, 2] < measured[6, 2] / 3


def test_with_one_plane_and_many_tables_it_is_exact():
    rng = np.random.default_rng(1)
    X, new = rng.normal(size=(100, 5)), rng.normal(size=(20, 5))
    right = NearestNeighbors(n_neighbors=3, metric="cosine").fit(X).kneighbors(new, return_distance=False)
    np.testing.assert_array_equal(HashedNeighbours(1, 60).fit(X).query(new, 3)[1], right)


def test_the_length_of_a_row_does_not_matter():
    X = np.random.default_rng(2).normal(size=(50, 4))
    model = HashedNeighbours(3).fit(X)
    np.testing.assert_array_equal(model.query(X)[1], model.query(100 * X)[1])
    np.testing.assert_array_equal(model.query(X)[1][:, 0], np.arange(50))


def test_empty_drawers_are_filled_up():
    cosines, rows = HashedNeighbours(8, 1).fit([[1.0, 0.0]]).query([[1.0, 0.0], [-1.0, 0.0]], 2)
    np.testing.assert_array_equal(rows, [[0, -1], [-1, -1]])
    assert cosines[0, 0] == pytest.approx(1) and np.isneginf(cosines[1]).all()


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        HashedNeighbours(n_planes=0)
    with pytest.raises(ValueError):
        HashedNeighbours().fit([[0.0, 0.0]])
    model = HashedNeighbours().fit([[1.0, 2.0]])
    with pytest.raises(ValueError):
        model.query([[1.0]])
    with pytest.raises(ValueError):
        model.query([[1.0, 2.0]], k=0)
