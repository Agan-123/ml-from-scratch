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
