"""Numbers that say how good a model's predictions are."""

import numpy as np


def _pair(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shapes differ: {y_true.shape} and {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("no values to score")
    return y_true, y_pred


def mean_squared_error(y_true, y_pred):
    y_true, y_pred = _pair(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def r2_score(y_true, y_pred):
    """1 is perfect; 0 is no better than always guessing the mean."""
    y_true, y_pred = _pair(y_true, y_pred)
    total = np.sum((y_true - y_true.mean()) ** 2)
    if total == 0:
        raise ValueError("R2 is undefined when every true value is the same")
    return float(1 - np.sum((y_true - y_pred) ** 2) / total)


def accuracy(y_true, y_pred):
    y_true, y_pred = _pair(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred):
    """Rows are true classes, columns are predicted ones, in sorted order."""
    y_true, y_pred = _pair(y_true, y_pred)
    classes, codes = np.unique(np.concatenate([y_true, y_pred]), return_inverse=True)
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(matrix, (codes[: len(y_true)], codes[len(y_true) :]), 1)
    return matrix


def precision_recall_f1(y_true, y_pred, positive=1):
    """Precision: how many alarms were right. Recall: how many cases were found."""
    y_true, y_pred = _pair(y_true, y_pred)
    hits = np.sum((y_true == positive) & (y_pred == positive))
    alarms = np.sum(y_pred == positive)
    cases = np.sum(y_true == positive)
    precision = hits / alarms if alarms else 0.0
    recall = hits / cases if cases else 0.0
    f1 = 2 * hits / (alarms + cases) if alarms + cases else 0.0
    return float(precision), float(recall), float(f1)


def roc_curve(y_true, scores, positive=1):
    """How the hit rate and false alarm rate change as the threshold moves.

    A model that gives scores, such as probabilities, needs a threshold to say
    yes or no. Starting with a threshold above every score (no alarms at all)
    and lowering it past one distinct score at a time, each step gives one
    point: the share of false alarms among the negatives (fpr) and the share
    of hits among the positives (tpr). Rows with equal scores pass the
    threshold together.

    Returns fpr, tpr and the threshold for each point.
    """
    y_true, scores = _pair(y_true, scores)
    is_positive = y_true == positive
    if is_positive.all() or not is_positive.any():
        raise ValueError("the ROC curve needs both positive and negative rows")
    order = np.argsort(-scores, kind="stable")
    scores, is_positive = scores[order], is_positive[order]
    # The last row of each group of equal scores.
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    hits = np.cumsum(is_positive)[ends]
    alarms = ends + 1 - hits
    fpr = np.r_[0, alarms / alarms[-1]]
    tpr = np.r_[0, hits / hits[-1]]
    return fpr, tpr, np.r_[np.inf, scores[ends]]


def roc_auc(y_true, scores, positive=1):
    """Area under the ROC curve.

    It is the chance that a random positive row gets a higher score than a
    random negative row, counting ties as half: 1 is perfect, 0.5 is guessing.
    Unlike accuracy, it does not depend on any one threshold.
    """
    fpr, tpr, _ = roc_curve(y_true, scores, positive)
    return float(np.trapezoid(tpr, fpr))


def precision_recall_curve(y_true, scores, positive=1):
    """How precision and recall change as the threshold moves down.

    Like roc_curve, but each point holds precision, the share of alarms that
    were right, in place of the false alarm rate. This matters when positives
    are rare. With 10 cases among 1000 rows, 20 false alarms are only 2 % of
    the normal rows and hardly move the ROC curve. Yet if all 10 cases are
    found as well, two out of every three alarms are wrong, and precision
    shows that at once.

    Returns precision, recall and the threshold for each point. The first
    point has no alarms at all, and its precision is set to 1.
    """
    y_true, scores = _pair(y_true, scores)
    is_positive = y_true == positive
    if not is_positive.any():
        raise ValueError("the precision-recall curve needs at least one positive row")
    order = np.argsort(-scores, kind="stable")
    scores, is_positive = scores[order], is_positive[order]
    # The last row of each group of equal scores.
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    hits = np.cumsum(is_positive)[ends]
    # Once every case is found, a lower threshold only adds false alarms.
    # The points are kept, so that the curve shows them.
    precision = np.r_[1, hits / (ends + 1)]
    recall = np.r_[0, hits / hits[-1]]
    return precision, recall, np.r_[np.inf, scores[ends]]


def average_precision(y_true, scores, positive=1):
    """The precision-recall curve as one number: 1 is perfect.

    It is the mean of the precision at each step, weighted by how much recall
    that step added. A model that guesses gets about the share of positive
    rows, not 0.5 as with AUC, so compare the score with that share.
    """
    precision, recall, _ = precision_recall_curve(y_true, scores, positive)
    return float(np.sum(np.diff(recall) * precision[1:]))


def calibration_curve(y_true, proba, bins=10, positive=1):
    """Are the probabilities honest? Of the rows given 70 %, 70 % should be positive.

    The rows are put into equally wide bins by their probability. For an
    honest model, the mean probability in a bin is close to the share of
    positive rows in it. If the share is nearer to one half than the
    probability, the model is overconfident.

    This is something else than ranking rows well. Halving every probability
    leaves the AUC as it was, but makes the probabilities wrong.

    Returns the mean probability, the share of positive rows and the number
    of rows, for each bin that has any rows.
    """
    y_true, proba = _pair(y_true, proba)
    if proba.min() < 0 or proba.max() > 1:
        raise ValueError("probabilities must be between 0 and 1")
    edges = np.linspace(0, 1, bins + 1)
    which = np.searchsorted(edges[1:-1], proba)
    counts = np.bincount(which, minlength=bins)
    used = counts > 0
    mean_proba = np.bincount(which, weights=proba, minlength=bins)[used] / counts[used]
    share = np.bincount(which, weights=y_true == positive, minlength=bins)[used] / counts[used]
    return mean_proba, share, counts[used]


def calibration_error(y_true, proba, bins=10, positive=1):
    """The mean gap between claimed and real chances, each bin weighted by its rows.

    0 is best. With few rows, even an honest model gets a gap by luck.
    """
    mean_proba, share, counts = calibration_curve(y_true, proba, bins, positive)
    return float(np.average(np.abs(mean_proba - share), weights=counts))


def silhouette_samples(X, labels):
    """How well each point sits in its group, from -1 to 1. No true labels needed.

    For each point:

        a  = mean distance to the other points of its own group
        b  = mean distance to the points of the nearest other group
        silhouette = (b - a) / max(a, b)

    Near 1: the point is much closer to its own group than to any other.
    Near 0: it sits on the border between two groups.
    Below 0: it is closer to another group than to its own, so it is
    probably in the wrong one. A point that is alone in its group gets 0,
    because it has no a.
    """
    X, labels = np.asarray(X, dtype=float), np.asarray(labels)
    if len(X) != len(labels):
        raise ValueError("X and labels must have the same number of rows")
    groups, codes = np.unique(labels, return_inverse=True)
    if not 2 <= len(groups) < len(X):
        raise ValueError("the silhouette needs at least 2 groups, and fewer groups than points")
    # All distances at once: |x - z|^2 = |x|^2 + |z|^2 - 2 x.z
    square = (X**2).sum(axis=1)
    distance = np.sqrt(np.maximum(square[:, None] + square - 2 * X @ X.T, 0))
    np.fill_diagonal(distance, 0)
    onehot = np.eye(len(groups))[codes]
    sizes = onehot.sum(axis=0)
    totals = distance @ onehot  # each point's summed distance to every group
    rows = np.arange(len(X))
    own_size = sizes[codes]
    a = totals[rows, codes] / np.maximum(own_size - 1, 1)  # leave the point itself out
    others = totals / sizes
    others[rows, codes] = np.inf
    b = others.min(axis=1)
    larger = np.maximum(a, b)
    # Points alone in their group, and the rare case a = b = 0, get 0.
    usable = (own_size > 1) & (larger > 0)
    return np.where(usable, (b - a) / np.where(usable, larger, 1), 0.0)


def silhouette_score(X, labels):
    """The mean silhouette of all points: one number for the whole grouping.

    It helps to choose the number of groups. Too few groups force different
    groups together, so a gets large; too many split real groups, so b gets
    small. Both lower the score.
    """
    return float(silhouette_samples(X, labels).mean())


def adjusted_rand_index(labels_true, labels):
    """How well two groupings of the same points agree. 1: they are the same.

    Accuracy does not work for groups, because their numbers mean nothing: 0 0 1
    and 1 1 0 are the same grouping. So look at pairs of points instead, and
    count the pairs that are together in both groupings.

    Even groups made at random put some pairs together. That number, expected
    from the group sizes alone, is subtracted:

        index = (together in both - expected) / (highest possible - expected)

    where "highest possible" is the mean of the numbers of pairs that each
    grouping puts together. Random groups get about 0. Below 0 means that they
    agree less than by luck.
    """
    labels_true, labels = _pair(labels_true, labels)
    true_codes = np.unique(labels_true, return_inverse=True)[1]
    codes = np.unique(labels, return_inverse=True)[1]
    table = np.zeros((true_codes.max() + 1, codes.max() + 1))
    np.add.at(table, (true_codes, codes), 1)

    def pairs(counts):
        return np.sum(counts * (counts - 1) / 2)

    in_true, in_other = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    highest = (in_true + in_other) / 2
    expected = in_true * in_other / max(pairs(np.array([len(labels)])), 1)
    if highest == expected:  # both are one big group, or both leave every point alone
        return 1.0
    return float((pairs(table) - expected) / (highest - expected))
