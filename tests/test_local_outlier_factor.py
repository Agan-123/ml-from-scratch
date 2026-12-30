import numpy as np
import pytest
from sklearn.neighbors import LocalOutlierFactor as SkLocalOutlierFactor

from mlscratch.local_outlier_factor import LocalOutlierFactor


@pytest.fixture(scope="module")
def tight_and_loose():
    """A tight crowd, a loose crowd, and one point just outside the tight one."""
    rng = np.random.default_rng(0)
    tight, loose = rng.normal(0, 0.1, (100, 2)), rng.normal(10, 2, (100, 2))
    return np.vstack([tight, loose, [[1.0, 1.0]]])


def test_scores_of_the_training_rows_match_sklearn(tight_and_loose):
    theirs = SkLocalOutlierFactor(n_neighbors=15).fit(tight_and_loose)
    ours = LocalOutlierFactor(k=15).fit(tight_and_loose)
    np.testing.assert_allclose(ours.scores_, -theirs.negative_outlier_factor_)


def test_scores_of_new_rows_match_sklearn(tight_and_loose):
    new = np.random.default_rng(1).uniform(-2, 15, (50, 2))
    theirs = SkLocalOutlierFactor(n_neighbors=15, novelty=True).fit(tight_and_loose)
    ours = LocalOutlierFactor(k=15).fit(tight_and_loose)
    np.testing.assert_allclose(ours.score(new), -theirs.score_samples(new))


def test_finds_a_point_that_plain_distance_misses(tight_and_loose):
    X = tight_and_loose
    distance = np.sqrt(((X[:, None] - X) ** 2).sum(axis=2))
    to_tenth = np.sort(distance, axis=1)[:, 10]
    assert np.sum(to_tenth > to_tenth[-1]) > 5  # many loose rows are further from their neighbours
    assert LocalOutlierFactor(k=10).fit(X).scores_.argmax() == len(X) - 1


def test_rows_in_an_even_grid_score_one():
    grid = np.array([[i, j] for i in range(15) for j in range(15)], dtype=float)
    scores = LocalOutlierFactor(k=4).fit(grid).scores_.reshape(15, 15)
    np.testing.assert_allclose(scores[4:-4, 4:-4], 1)


def test_many_copies_of_one_row_are_not_odd():
    scores = LocalOutlierFactor(k=3).fit(np.ones((10, 2))).scores_
    np.testing.assert_allclose(scores, 1)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        LocalOutlierFactor(k=0)
    with pytest.raises(ValueError):
        LocalOutlierFactor(k=5).fit(np.zeros((5, 2)))
