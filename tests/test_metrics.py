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


def test_roc_curve_and_auc_match_sklearn_even_with_ties():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    scores = np.round(rng.random(200) + y * 0.3, 1)  # rounding makes many ties
    fpr, tpr, thresholds = metrics.roc_curve(y, scores)
    expected = sk.roc_curve(y, scores, drop_intermediate=False)
    for ours, theirs in zip((fpr, tpr, thresholds), expected):
        np.testing.assert_allclose(ours, theirs)
    assert metrics.roc_auc(y, scores) == pytest.approx(sk.roc_auc_score(y, scores))


def test_auc_is_the_chance_a_positive_outscores_a_negative():
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1], [30, 20])
    scores = rng.integers(0, 5, 50).astype(float)
    pos, neg = scores[y == 1], scores[y == 0]
    wins = (pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean()
    assert metrics.roc_auc(y, scores) == pytest.approx(wins)


def test_auc_extremes():
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1
    assert metrics.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0
    assert metrics.roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_roc_needs_both_classes():
    with pytest.raises(ValueError):
        metrics.roc_curve([1, 1], [0.2, 0.7])
