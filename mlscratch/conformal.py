"""Conformal prediction: ranges that hold as often as promised, around any model.

A model gives one number, and you want a range that holds the truth 9 times in 10.
Formulas for that usually assume something, such as errors that follow a bell curve.
When the assumption is wrong, the promise is broken, and nobody tells you.

Split conformal prediction only assumes that new rows come from the same source as
the old ones, in no special order. The idea is simple:

    1. Train the model on one part of the rows.
    2. Let it predict the other part, which it has not seen, and note how wrong
       it is each time: |y - prediction|.
    3. Sort those errors. If 9 in 10 are smaller than some radius, then the error on
       a new row will be smaller than it 9 times in 10 as well. So the range is the
       prediction plus and minus that radius.

Why does this work? The new row is just one more row the model has not seen. Among
n old errors and the new one, the new one is equally likely to take any place in the
order. So it is among the k smallest with a chance of k / (n + 1). To miss at most a
share `miss`, take

    k = (n + 1) * (1 - miss), rounded up

and use the k-th smallest error as the radius. The model may be bad, or even broken.
The promise still holds, but the ranges get wide. The model makes the ranges useful,
and the second part of the rows makes them honest.

The promise is about the mean over all rows, and not about every kind of row. With
one radius for all, easy rows get a range that is too wide, and hard rows one that is
too narrow. ConformalQuantileRange helps with that. It starts from a low and a high
prediction (quantile_regression.py), which can lie further apart for hard rows. The
error is then how far y lies outside the two, or below zero if it is inside:

    max(low - y, y - high)

So its radius widens every range by the same amount, or makes it narrower if the two
models were too careful.
"""

import numpy as np

from mlscratch.preprocessing import train_test_split


def conformal_radius(errors, miss=0.1):
    """The size that a new error stays within, with a chance of at least 1 - miss.

    With too few errors no finite radius can promise that, and it is infinite:
    to miss 1 in 10 you need at least 9 of them.
    """
    if not 0 < miss < 1:
        raise ValueError("miss must be between 0 and 1")
    errors = np.sort(np.asarray(errors, dtype=float))
    # The tiny number is for rounding: 100 * (1 - 0.1) must not become 91.
    k = int(np.ceil((len(errors) + 1) * (1 - miss) - 1e-9))
    return float(errors[k - 1]) if k <= len(errors) else np.inf


class ConformalRange:
    """make_model is called with no arguments, so pass a class or a function.

    aside is the share of the rows that is kept out of training to measure errors.
    """

    def __init__(self, make_model, miss=0.1, aside=0.5, seed=0):
        self.make_model = make_model
        self.miss = miss
        self.aside = aside
        self.seed = seed

    def fit(self, X, y):
        X_train, X_aside, y_train, y_aside = train_test_split(X, y, self.aside, self.seed)
        self._train(X_train, y_train)
        low, high = self._raw_range(X_aside)
        self.radius_ = conformal_radius(np.maximum(low - y_aside, y_aside - high), self.miss)
        return self

    def _train(self, X, y):
        self.model_ = self.make_model().fit(X, y)

    def _raw_range(self, X):
        guess = self.model_.predict(X)  # a range of width zero, so the error is |y - guess|
        return guess, guess

    def predict_range(self, X):
        """The low and the high end for every row."""
        low, high = self._raw_range(X)
        return low - self.radius_, high + self.radius_


class ConformalQuantileRange(ConformalRange):
    """The same promise, with ranges that are wider where the data is more spread out.

    make_model is called with the quantile to predict, so pass QuantileRegression
    or a function such as lambda q: MyModel(quantile=q).
    """

    def _train(self, X, y):
        self.low_ = self.make_model(self.miss / 2).fit(X, y)
        self.high_ = self.make_model(1 - self.miss / 2).fit(X, y)

    def _raw_range(self, X):
        return self.low_.predict(X), self.high_.predict(X)
