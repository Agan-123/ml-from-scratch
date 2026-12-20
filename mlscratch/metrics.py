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
