"""K-fold cross-validation: a fairer score than one train/test split.

One split can be lucky or unlucky. K-fold shuffles the rows and cuts them into
k parts, called folds. Each fold takes one turn as the test set while the model
trains on the other k - 1. Every row is tested exactly once, and the k scores
show both the typical score and how much it moves around.
"""

from itertools import product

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


def grid_search(make_model, grid, X, y, score, k=5, scale=False, seed=0):
    """Try every combination of settings and keep the one that scores best.

    grid maps each setting to the values to try, such as
    {"alpha": [0.1, 1, 10]}; make_model is called with one combination, such
    as make_model(alpha=1). Each combination is scored with k-fold
    cross-validation on the same folds, so they are compared fairly.

    The best mean score was picked out of many, so it is a little too
    hopeful about new data. For a fair final number, keep a test set aside
    that the search never sees, and score the chosen settings on it once.

    Returns the best settings, their mean score, and a list of
    (settings, mean score, spread) for every combination, best first.
    """
    names = list(grid)
    results = []
    for values in product(*(grid[name] for name in names)):
        settings = dict(zip(names, values))
        scores = cross_val_scores(lambda: make_model(**settings), X, y, score, k, scale, seed)
        results.append((settings, float(scores.mean()), float(scores.std())))
    results.sort(key=lambda r: r[1], reverse=True)
    return results[0][0], results[0][1], results
