"""AdaBoost: many weak rules, each one paying most attention to past mistakes.

The weak rule here is a stump: a decision tree with a single question, such
as "is column 3 above 0.7?". On its own a stump is only a little better than
guessing. AdaBoost (adaptive boosting) combines many of them:

    1. Give every training row the same weight.
    2. Find the stump with the smallest weighted error: the total weight of
       the rows it gets wrong.
    3. Give the stump a say of  alpha = 0.5 * ln((1 - error) / error).
       A stump with error 0.5 is a coin flip and gets 0; better ones get more.
    4. Multiply the weight of every row the stump got wrong by e ** alpha and
       of every row it got right by e ** -alpha, then make the weights add
       up to 1 again. The next stump must now care most about the hard rows.
    5. Repeat. To predict, every stump votes +1 or -1, times its say.

After step 4, the stump just chosen has a weighted error of exactly 0.5, so
the next stump is forced to look for something new.

Gradient boosting (gradient_boosting.py) also adds models one at a time, but
fits each new tree to the errors left so far. AdaBoost instead changes the
weights of the rows. This version handles two classes.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Stump:
    feature: int
    threshold: float
    sign: int  # +1: say +1 above the threshold; -1: say +1 at or below it

    def predict(self, X):
        return np.where(X[:, self.feature] > self.threshold, self.sign, -self.sign)


def best_stump(X, y, weights):
    """The stump with the smallest weighted error, for y of -1 and +1.

    As in decision_tree.py, running totals over the sorted column give the
    error of every threshold in one go. With sign +1, rows at or below the
    threshold are called -1, so the errors are the weight of +1 rows below
    plus the weight of -1 rows above. With sign -1 it is all the other rows.
    """
    best, best_error = None, np.inf
    total = weights.sum()
    for feature in range(X.shape[1]):
        order = X[:, feature].argsort()
        values = X[order, feature]
        w, labels = weights[order], y[order]
        plus_below = np.cumsum(w * (labels == 1))
        minus_above = (w * (labels == -1)).sum() - np.cumsum(w * (labels == -1))
        error = (plus_below + minus_above)[:-1]  # split after each row but the last
        possible = values[1:] > values[:-1]  # can't split between equal values
        for sign, errors in ((1, error), (-1, total - error)):
            errors = np.where(possible, errors, np.inf)
            i = errors.argmin()
            if errors[i] < best_error:
                best_error = errors[i]
                low, high = values[i], values[i + 1]
                middle = low + (high - low) / 2
                # Rounding may push the middle up to the higher value.
                best = Stump(feature, float(middle if middle < high else low), sign)
    return best, float(best_error / total)


class AdaBoostClassifier:
    def __init__(self, rounds=50):
        self.rounds = rounds

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, codes = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("AdaBoostClassifier needs exactly two classes")
        signs = 2 * codes - 1  # the first class is -1, the second +1
        weights = np.full(len(X), 1 / len(X))
        self.stumps_, self.alphas_, self.errors_ = [], [], []
        for _ in range(self.rounds):
            stump, error = best_stump(X, signs, weights)
            if stump is None or error >= 0.5:
                break  # no stump is better than guessing
            self.stumps_.append(stump)
            self.errors_.append(error)
            if error == 0:
                # A perfect stump would get an endless say. Weights never
                # reach 0, so this can only be the first stump, and it can
                # decide alone: any say will do, and there is nothing to fix.
                self.alphas_.append(1.0)
                break
            alpha = 0.5 * np.log((1 - error) / error)
            self.alphas_.append(alpha)
            weights = weights * np.exp(-alpha * signs * stump.predict(X))
            weights /= weights.sum()
        return self

    def decision_function(self, X):
        """The weighted vote: above 0 means the second class."""
        X = np.asarray(X, dtype=float)
        votes = np.zeros(len(X))
        for stump, alpha in zip(self.stumps_, self.alphas_):
            votes += alpha * stump.predict(X)
        return votes

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
