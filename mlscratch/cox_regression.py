"""Cox regression: which columns make things last longer, when some have not ended yet?

survival.py draws a curve for a group. But how long a customer stays may depend on the
price, the age and the city, all at once. You cannot make a group for every mix of these.
And a plain regression on the time does not work, because for customers who are still here
you only know "longer than this".

Think of the risk: how likely is the end right now, for something that lasted until now? The
risk may go up and down with time in any way. Cox (1972) only assumes that each column
multiplies it by the same factor at all times:

    risk at time t = (some curve over time) * exp(x @ w)

Now a trick makes the curve disappear. At some moment, one customer leaves. Ask: of all
those who were still here, why this one? The curve is the same for everybody, so it cancels:

    chance that it was this one = exp(x @ w) / sum of exp(x @ w) over all who were still here

The weights that make these chances as high as possible together are the answer. Those who
have not left are used too: they are in the sum for as long as they were watched. Only the
order of the times matters, not their size. If several end at the same time, each of them
is compared with all who were there just before. This is Breslow's way.

Newton's method finds the weights in a few steps, because the sum of the logarithms has one
single peak. The bend at the peak says how sure they are: that is the spread.

How to read a weight: exp(w) is the factor on the risk for one more unit of the column. 2
means twice the risk at any moment. It does not mean half the time.

The assumption can be wrong. If a discount keeps people for a month and then loses them, one
factor for all times is a mean of two truths, and shows neither.
"""

import numpy as np

from mlscratch.survival import _check


class CoxRegression:
    """l2 pulls the weights towards 0, as in ridge regression. Scale the columns before you
    use it. It is needed if some column tells the whole order of the times, because then the
    best weight would be infinite."""

    def __init__(self, l2=0.0, max_rounds=25):
        if l2 < 0:
            raise ValueError("l2 must not be negative")
        self.l2 = l2
        self.max_rounds = max_rounds

    def fit(self, X, times, ended=None):
        """times says how long each row was watched. ended is 1 if it ended then, and 0 if it
        was still going on. Without ended, everything did."""
        X = np.asarray(X, dtype=float)
        times, ended = _check(times, ended)
        if X.ndim != 2 or len(X) != len(times):
            raise ValueError("X must be a table with one row for every time")
        if not ended.any():
            raise ValueError("nothing has ended, so there is nothing to learn from")
        self.mean_ = X.mean(axis=0)
        # Longest first. Then "all who were still here" is always the first part of the rows.
        order = np.argsort(-times, kind="stable")
        X, times, ended = X[order] - self.mean_, times[order], ended[order]
        last = np.searchsorted(-times, -times[ended], side="right") - 1
        scale = X.std(axis=0)

        def look(weights):
            """The height of the hill at these weights, its slope and its bend."""
            z = X @ weights
            top = z.max()  # taking it off keeps the exponentials from getting too large
            risk = np.exp(z - top)
            total = np.cumsum(risk)[last]
            mean = np.cumsum(risk[:, None] * X, axis=0)[last] / total[:, None]
            squares = np.cumsum(risk[:, None, None] * X[:, :, None] * X[:, None, :], axis=0)[last]
            height = np.sum(z[ended] - top - np.log(total))
            slope = np.sum(X[ended] - mean, axis=0) - self.l2 * weights
            bend = np.sum(squares / total[:, None, None], axis=0) - mean.T @ mean
            return height, slope, bend + self.l2 * np.eye(len(weights))

        def goal(weights, height):
            return height - self.l2 / 2 * weights @ weights

        problem = "no finite best weights: a column may be constant, a copy, or tell the whole order. Try l2=1"
        weights = np.zeros(X.shape[1])
        height, slope, bend = look(weights)
        for _ in range(self.max_rounds):
            try:
                step = np.linalg.solve(bend, slope)
            except np.linalg.LinAlgError:
                raise ValueError(problem) from None
            # A full step can jump over the peak. If so, go only half the way, or a quarter.
            for _ in range(30):
                new = look(weights + step)
                if goal(weights + step, new[0]) >= goal(weights, height) - 1e-9:
                    break
                step = step / 2
            weights = weights + step
            height, slope, bend = new
            if np.max(np.abs(step * scale)) < 1e-8:
                break
        else:
            raise ValueError(problem)
        self.coef_ = weights
        self.spread_ = np.sqrt(np.diag(np.linalg.inv(bend)))
        self.log_likelihood_ = float(height)
        return self

    def predict(self, X):
        """The risk of each row, compared with a row that has the mean of every column."""
        return np.exp((np.asarray(X, dtype=float) - self.mean_) @ self.coef_)


def concordance(risk, times, ended=None):
    """Of two rows, does the one with the higher risk end first? The share of pairs where it does.

    1 is perfect and 0.5 is guessing. Only pairs count for which it is known who was first.
    Equal risks count as half right.
    """
    times, ended = _check(times, ended)
    risk = np.asarray(risk, dtype=float)
    if risk.shape != times.shape:
        raise ValueError("risk must have one number for every time")
    # Row i ended, and row j was seen later than that, or was still going on at that time.
    known = ended[:, None] & ((times[:, None] < times) | ((times[:, None] == times) & ~ended))
    if not known.any():
        raise ValueError("there is no pair for which it is known who was first")
    right = (risk[:, None] > risk) + 0.5 * (risk[:, None] == risk)
    return float(right[known].mean())
