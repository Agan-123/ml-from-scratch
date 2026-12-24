import numpy as np
import pytest
from sklearn.ensemble import IsolationForest as SkIsolationForest

from mlscratch.isolation_forest import IsolationForest, average_path


@pytest.fixture(scope="module")
def crowd_and_odd():
    rng = np.random.default_rng(0)
    crowd = rng.normal(size=(300, 2))
    odd = np.array([[6, 6], [-7, 0], [0, 8], [5, -6]], dtype=float)
    return np.vstack([crowd, odd])


def test_average_path_for_small_groups():
    # 1 row needs no question, 2 rows need one. For 3 rows the first question
    # splits off one row (depth 1) and the other two need one more: (1+2+2)/3.
    np.testing.assert_allclose([average_path(n) for n in (1, 2, 3)], [0, 1, 5 / 3])


def test_odd_points_get_the_highest_scores(crowd_and_odd):
    scores = IsolationForest().fit(crowd_and_odd).score(crowd_and_odd)
    assert set(np.argsort(scores)[-4:]) == {300, 301, 302, 303}
    assert np.all((scores > 0) & (scores < 1))


def test_scores_agree_with_sklearn(crowd_and_odd):
    X = crowd_and_odd
    ours = IsolationForest(n_trees=500).fit(X).score(X)
    theirs = -SkIsolationForest(n_estimators=500, random_state=0).fit(X).score_samples(X)
    np.testing.assert_allclose(ours, theirs, atol=0.03)


def test_share_odd_decides_how_many_training_rows_are_flagged(crowd_and_odd):
    model = IsolationForest(share_odd=4 / 304).fit(crowd_and_odd)
    assert list(np.flatnonzero(model.predict(crowd_and_odd))) == [300, 301, 302, 303]


def test_identical_rows_are_all_equally_normal():
    model = IsolationForest(n_trees=10).fit(np.ones((20, 3)))
    np.testing.assert_allclose(model.score(np.ones((5, 3))), 0.5)
    assert not model.predict(np.ones((5, 3))).any()


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        IsolationForest(share_odd=0)
    with pytest.raises(ValueError):
        IsolationForest().fit([[1.0, 2.0]])
