"""The bootstrap: how much would the answer change with other rows from the same source?

You have 50 rows and work out something: a mean, a median, the slope of a line. With 50
other rows from the same source, the answer would be a bit different. How different? The
best way to know is to collect new rows many times, but you only have these 50.

The trick from Bradley Efron in 1979 is to let the rows stand in for the source. Draw 50
rows from your own 50, and put each one back after drawing it. Some rows come up twice or
more, and about 37 % not at all. Work out the answer again. Repeat this 1000 times. The
answers spread around your answer about as much as your answer spreads around the truth.

There is a formula for the spread of a mean. For a median, or the R2 of a model, there is
no simple one. The bootstrap does not care: it only needs to work the answer out again.

For a range, sort the answers and cut off the same share at both ends. For 95 %, that is
2.5 % at each end.

It has limits:

    - It cannot repair bad data. If the rows are not like the source, no redrawing helps.
    - With few rows the ranges are too narrow, as the rows show too little of the source.
    - It fails for the largest value. No draw can be above the largest row that you have,
      but new rows from the source can.
    - The rows must not depend on each other. Days in a row, for example, do.
"""

import numpy as np


def bootstrap(answer, *tables, times=1000, seed=0):
    """Work out answer(*tables) again for many redrawn versions of the rows.

    Give several tables, such as X and y, if their rows belong together: they are drawn
    together. The result has one entry, or one row, for each time.
    """
    tables = [np.asarray(table) for table in tables]
    if not tables or len(tables[0]) == 0:
        raise ValueError("at least one row is needed")
    n = len(tables[0])
    if any(len(table) != n for table in tables):
        raise ValueError("all tables must have the same number of rows")
    if times < 1:
        raise ValueError("times must be at least 1")
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(times):
        rows = rng.integers(n, size=n)  # with putting back, so a row can come up twice
        results.append(answer(*(table[rows] for table in tables)))
    return np.array(results)


def bootstrap_range(answer, *tables, miss=0.05, times=1000, seed=0):
    """The low and the high end of a range that should hold the truth, except for a share
    `miss` of the cases. If the answer is several numbers, each gets its own range."""
    if not 0 < miss < 1:
        raise ValueError("miss must be between 0 and 1")
    low, high = np.quantile(bootstrap(answer, *tables, times=times, seed=seed), [miss / 2, 1 - miss / 2], axis=0)
    return low, high
