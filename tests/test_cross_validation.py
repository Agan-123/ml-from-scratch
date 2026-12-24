import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression as SkLinear
from sklearn.linear_model import Ridge as SkRidge
from sklearn.model_selection import GridSearchCV, cross_val_score

from mlscratch.cross_validation import cross_val_scores, grid_search, k_fold
from mlscratch.knn import KNNClassifier
from mlscratch.linear_regression import LinearRegression
from mlscratch.metrics import accuracy, r2_score


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 3, size=(43, 3))
    return X, X @ [2.0, -1.0, 0.5] + rng.normal(size=43)


def test_every_row_is_tested_exactly_once():
    folds = list(k_fold(11, k=3))
    assert sorted(len(test) for _, test in folds) == [3, 4, 4]
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(11))


def test_training_rows_are_all_the_others():
    for train, test in k_fold(11, k=3):
        assert sorted(np.concatenate([train, test])) == list(range(11))


def test_scores_match_sklearn_on_the_same_folds(data):
    ours = cross_val_scores(LinearRegression, *data, r2_score, k=4)
    theirs = cross_val_score(SkLinear(), *data, cv=list(k_fold(43, k=4)), scoring="r2")
    np.testing.assert_allclose(ours, theirs)


def test_scaling_learns_from_the_training_rows_only(data):
    seen = []

    class Spy(LinearRegression):
        def fit(self, X, y):
            seen.append(X)
            return super().fit(X, y)

    cross_val_scores(Spy, *data, r2_score, k=4, scale=True)
    assert len(seen) == 4
    for X_train in seen:  # exact zeros only if no test row was used
        np.testing.assert_allclose(X_train.mean(axis=0), 0, atol=1e-12)


@pytest.mark.parametrize("k", [1, 6])
def test_impossible_number_of_folds_is_refused(k):
    with pytest.raises(ValueError):
        list(k_fold(5, k=k))


def test_grid_search_matches_sklearn_with_the_same_folds():
    X, y = load_diabetes(return_X_y=True)
    grid = {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0], "fit_intercept": [True, False]}
    best, best_score, results = grid_search(SkRidge, grid, X, y, r2_score)
    theirs = GridSearchCV(SkRidge(), grid, cv=list(k_fold(len(X)))).fit(X, y)
    assert best == theirs.best_params_
    assert best_score == pytest.approx(theirs.best_score_)
    assert len(results) == 10
    assert [r[1] for r in results] == sorted((r[1] for r in results), reverse=True)


def test_grid_search_finds_the_right_neighbourhood_size():
    # Labels flip at random 30 % of the time, so no model can beat 70 %.
    # 1 neighbour copies the noise; 15 neighbours, voting, see through it.
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 2))
    y = (X[:, 0] > 0).astype(int) ^ (rng.random(300) < 0.3)
    best, _, results = grid_search(KNNClassifier, {"k": [1, 15]}, X, y, accuracy)
    assert best == {"k": 15}
    assert results[0][1] > 0.65
    assert results[1][1] < 0.65
