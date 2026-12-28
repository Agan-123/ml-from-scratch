"""Shapley values: share out one prediction fairly between the columns.

A model says that this patient will do worse than most. Why? Which measurements pushed
the answer up, and which pulled it down? For a linear model you can read it from the
weights. For a forest or a network you cannot, but you can always ask the model again
with other inputs.

First, what does it mean that a column is unknown? Take its value from other rows, one
row after the other, and take the mean of the predictions. These other rows are the
background. So for any set of known columns there is a value:

    v(known) = mean prediction, with the known columns from this row
               and all the others from the background rows

With no column known, v is the mean prediction for the background. With all columns
known, it is the prediction for this row. The difference between the two is what must
be shared out.

Make the columns known one at a time, and note by how much v moves each time. That is
the share of the column. But the order matters: if two columns say the same thing, the
first one gets all the credit. The fair way is to take the mean over all possible
orders. This idea comes from Lloyd Shapley in 1953, who asked how a team should share a
prize. It is the only way of sharing that keeps these promises:

    - The shares add up to the whole difference.
    - A column that the model never uses gets 0.
    - Two columns that always do the same get the same.
    - The shares for a sum of two models are the sums of the shares.

With d columns there are 2 ** d sets to ask about. That is fine for 10 columns, and
hopeless for 64. So for many columns, pick some orders at random and take the mean over
those. The shares still add up exactly, and they get closer to the fair ones with more
orders.

The shares explain the model, and not the world. A column can matter a lot in real life
and get 0, because the model took the same information from another column. And mixing
values from different rows can make rows that do not exist, such as a tall person with
the weight of a baby. The model is asked about those as well.
"""

from math import factorial

import numpy as np


def _value(predict, row, background, known):
    """The mean prediction when only the known columns are taken from the row."""
    mixed = background.copy()
    mixed[:, known] = row[known]
    return float(np.mean(predict(mixed)))


def shapley_values(predict, row, background, orders=None, seed=0):
    """Return the share of every column, and the mean prediction to start from.

    predict takes a table and returns one number per row, such as model.predict of a
    regression model, or the probability of one class. The start plus all shares is
    predict(row). orders=None looks at every set of columns, which takes 2 ** columns
    questions. Otherwise that many random orders are used.
    """
    row, background = np.asarray(row, dtype=float), np.asarray(background, dtype=float)
    if row.ndim != 1 or background.ndim != 2 or background.shape[1] != len(row):
        raise ValueError("row must be a single row, with the same columns as the background")
    if orders is None:
        if len(row) > 15:
            raise ValueError("too many columns to try every set: say how many random orders to use")
        return _exact(predict, row, background)
    if orders < 1:
        raise ValueError("orders must be at least 1")

    rng = np.random.default_rng(seed)
    shares = np.zeros(len(row))
    start = _value(predict, row, background, [])
    for _ in range(orders):
        order = rng.permutation(len(row))
        before = start
        for i, column in enumerate(order, start=1):
            after = _value(predict, row, background, order[:i])
            shares[column] += (after - before) / orders
            before = after
    return shares, start


def _exact(predict, row, background):
    d = len(row)
    # Set number s holds column j if bit j of s is 1. So 5 = 101 in bits is columns 0 and 2.
    holds = (np.arange(2**d)[:, None] >> np.arange(d)) & 1 == 1
    values = np.array([_value(predict, row, background, known) for known in holds])
    sizes = holds.sum(axis=1)
    # The share of all orders in which exactly these columns come before the next one.
    chance = np.array([factorial(n) * factorial(d - n - 1) / factorial(d) for n in range(d)])
    shares = np.zeros(d)
    for column in range(d):
        without = np.flatnonzero(~holds[:, column])
        shares[column] = chance[sizes[without]] @ (values[without + 2**column] - values[without])
    return shares, float(values[0])
