import numpy as np
import pytest
from sklearn import metrics as sk

from mlscratch import metrics


def test_regression_scores_match_sklearn():
    rng = np.random.default_rng(0)
    y, guess = rng.normal(size=50), rng.normal(size=50)
    assert metrics.mean_squared_error(y, guess) == pytest.approx(sk.mean_squared_error(y, guess))
    assert metrics.r2_score(y, guess) == pytest.approx(sk.r2_score(y, guess))


def test_classification_scores_match_sklearn():
    rng = np.random.default_rng(1)
    y, guess = rng.integers(0, 3, 80), rng.integers(0, 3, 80)
    assert metrics.accuracy(y, guess) == pytest.approx(sk.accuracy_score(y, guess))
    np.testing.assert_array_equal(metrics.confusion_matrix(y, guess), sk.confusion_matrix(y, guess))
    y, guess = y > 0, guess > 0
    expected = sk.precision_recall_fscore_support(y, guess, average="binary")[:3]
    assert metrics.precision_recall_f1(y, guess) == pytest.approx(expected)


def test_no_alarms_gives_zero_instead_of_crashing():
    assert metrics.precision_recall_f1([1, 1], [0, 0]) == (0.0, 0.0, 0.0)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        metrics.accuracy([1, 2], [1])
    with pytest.raises(ValueError):
        metrics.accuracy([], [])
    with pytest.raises(ValueError):
        metrics.r2_score([3, 3], [1, 2])
