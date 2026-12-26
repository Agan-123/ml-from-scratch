import numpy as np
import pytest
from sklearn import metrics as sk
from sklearn.calibration import calibration_curve as sk_calibration_curve
from sklearn.datasets import make_blobs

from mlscratch import metrics
from mlscratch.kmeans import KMeans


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


def test_precision_recall_curve_matches_sklearn_even_with_ties():
    rng = np.random.default_rng(4)
    y = (rng.random(200) < 0.2).astype(int)
    scores = np.round(rng.random(200) + y * 0.3, 1)
    precision, recall, thresholds = metrics.precision_recall_curve(y, scores)
    theirs = sk.precision_recall_curve(y, scores)  # sorted the other way round
    np.testing.assert_allclose(precision, theirs[0][::-1])
    np.testing.assert_allclose(recall, theirs[1][::-1])
    np.testing.assert_allclose(thresholds[1:], theirs[2][::-1])
    assert metrics.average_precision(y, scores) == pytest.approx(sk.average_precision_score(y, scores))


def test_average_precision_by_hand():
    # The two positives are 1st and 3rd in the ranking: precision 1/1 and 2/3.
    assert metrics.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx((1 + 2 / 3) / 2)
    # Equal scores say nothing: precision is the share of positives.
    assert metrics.average_precision([1, 0, 0, 0], [0.5] * 4) == 0.25


def test_average_precision_sees_false_alarms_that_auc_hides():
    # 10 rare cases, all beaten by 20 of the 990 normal rows.
    y = np.repeat([0, 1, 0], [20, 10, 970])
    scores = np.repeat([0.9, 0.8, 0.1], [20, 10, 970])
    assert metrics.roc_auc(y, scores) > 0.97
    assert metrics.average_precision(y, scores) == pytest.approx(10 / 30)


def test_precision_recall_curve_needs_a_positive_row():
    with pytest.raises(ValueError):
        metrics.precision_recall_curve([0, 0], [0.2, 0.7])


def test_calibration_curve_matches_sklearn():
    rng = np.random.default_rng(5)
    proba = np.r_[rng.random(300) ** 2, 0, 0.1, 0.5, 1]  # also exactly on the edges
    y = (rng.random(len(proba)) < proba).astype(int)
    mean_proba, share, counts = metrics.calibration_curve(y, proba)
    expected_share, expected_proba = sk_calibration_curve(y, proba, n_bins=10, strategy="uniform")
    np.testing.assert_allclose(mean_proba, expected_proba)
    np.testing.assert_allclose(share, expected_share)
    assert counts.sum() == len(proba)


def test_calibration_error_by_hand():
    # Four rows at 0.9, three of them positive; one row at 0.2, negative.
    error = metrics.calibration_error([1, 1, 1, 0, 0], [0.9, 0.9, 0.9, 0.9, 0.2])
    assert error == pytest.approx((4 * 0.15 + 1 * 0.2) / 5)
    with pytest.raises(ValueError):
        metrics.calibration_error([0, 1], [0.5, 1.5])


def test_silhouette_matches_sklearn():
    X, _ = make_blobs(150, centers=3, cluster_std=2.0, random_state=0)
    labels = np.random.default_rng(0).integers(4, size=150)  # a poor grouping, on purpose
    labels[:3] = [7, 8, 8]  # and a group of one point
    for groups in (labels, KMeans(k=3).fit(X).labels_):
        np.testing.assert_allclose(metrics.silhouette_samples(X, groups), sk.silhouette_samples(X, groups), atol=1e-9)
        assert metrics.silhouette_score(X, groups) == pytest.approx(sk.silhouette_score(X, groups))


def test_silhouette_is_highest_for_the_true_number_of_groups():
    X, _ = make_blobs(200, centers=4, cluster_std=1.0, random_state=3)
    scores = {k: metrics.silhouette_score(X, KMeans(k=k).fit(X).labels_) for k in range(2, 8)}
    assert max(scores, key=scores.get) == 4


def test_silhouette_signs():
    X = [[0.0], [1.0], [10.0], [11.0]]
    # Point 0: a = 1, b = (10 + 11) / 2 = 10.5, so (10.5 - 1) / 10.5 = 19 / 21.
    # Point 1: a = 1, b = (9 + 10) / 2 = 9.5, so (9.5 - 1) / 9.5 = 17 / 19.
    np.testing.assert_allclose(metrics.silhouette_samples(X, [0, 0, 1, 1]), [19 / 21, 17 / 19, 17 / 19, 19 / 21])
    # A point placed with the far group is closer to the other one: below 0.
    assert metrics.silhouette_samples(X, [0, 1, 1, 1])[1] < 0
    assert metrics.silhouette_samples(X, [0, 1, 1, 1])[0] == 0  # alone in its group


def test_adjusted_rand_index_by_hand():
    # Pairs together: 2 in the first grouping, 3 in the second, 1 in both, 6 in all.
    # Expected by luck 2 * 3 / 6 = 1, so the index is (1 - 1) / (2.5 - 1) = 0.
    assert metrics.adjusted_rand_index([0, 0, 1, 1], [0, 0, 0, 1]) == 0
    # The numbers and names of the groups do not matter.
    assert metrics.adjusted_rand_index([0, 0, 1, 2], ["b", "b", "c", "a"]) == 1
    assert metrics.adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]) < 0


def test_adjusted_rand_index_matches_sklearn():
    rng = np.random.default_rng(0)
    truth = rng.integers(4, size=200)
    for share_changed in (0, 0.2, 0.6, 1):
        labels = np.where(rng.random(200) < share_changed, rng.integers(-1, 6, size=200), truth)
        assert metrics.adjusted_rand_index(truth, labels) == pytest.approx(sk.adjusted_rand_score(truth, labels))
    for same in ([0] * 5, list(range(5)), [3]):  # one group, or every point alone
        assert metrics.adjusted_rand_index(same, same) == 1
    assert metrics.adjusted_rand_index([0] * 5, range(5)) == 0


def test_silhouette_needs_two_groups_and_fewer_than_the_points():
    with pytest.raises(ValueError):
        metrics.silhouette_score([[0.0], [1.0], [2.0]], [0, 0, 0])
    with pytest.raises(ValueError):
        metrics.silhouette_score([[0.0], [1.0], [2.0]], [0, 1, 2])
