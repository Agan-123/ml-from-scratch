"""K-fold cross-validation: a fairer score than one train/test split.

One split can be lucky or unlucky. K-fold shuffles the rows and cuts them into
k parts, called folds. Each fold takes one turn as the test set while the model
trains on the other k - 1. Every row is tested exactly once, and the k scores
show both the typical score and how much it moves around.
"""

import numpy as np

from mlscratch.preprocessing import StandardScaler


def k_fold(n_rows, k=5, seed=0):
    """Yield (train rows, test rows) index pairs, one for each fold."""
    if not 2 <= k <= n_rows:
        raise ValueError("k must be between 2 and the number of rows")
    order = np.random.default_rng(seed).permutation(n_rows)
    # array_split allows sizes that differ by one, such as 11 rows -> 4, 4, 3.
    folds = np.array_split(order, k)
    for i, test in enumerate(folds):
        train = np.concatenate(folds[:i] + folds[i + 1 :])
        yield train, test


def cross_val_scores(make_model, X, y, score, k=5, scale=False, seed=0):
    """Train a fresh model on each fold and return the k test scores.

    make_model is called with no arguments, so pass a class such as
    LinearRegression or a function such as lambda: Ridge(alpha=10).
    With scale=True the columns are scaled inside each fold, learning the
    scaling from the training rows only. Scaling all rows first would let the
    test rows leak into training and make the scores look too good.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    scores = []
    for train, test in k_fold(len(X), k, seed):
        X_train, X_test = X[train], X[test]
        if scale:
            scaler = StandardScaler().fit(X_train)
            X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
        model = make_model().fit(X_train, y[train])
        scores.append(score(y[test], model.predict(X_test)))
    return np.array(scores)
