"""Elastic net: the penalties of ridge and lasso in one model.

Lasso (lasso.py) sets useless weights to exactly zero, but it is fickle when
columns look alike. Of two columns that are nearly copies it tends to keep one
and drop the other, and a little noise decides which. Ridge (ridge.py) shares
the weight between them, but never drops anything. Elastic net adds both
penalties, so it drops useless columns and keeps look-alikes together:

    (1 / (2 * rows)) * sum of squared errors
        + alpha * l1_ratio * sum of |weights|
        + alpha * (1 - l1_ratio) / 2 * sum of squared weights

l1_ratio = 1 is lasso, and l1_ratio = 0 has only the ridge penalty.

It is solved like lasso, one weight at a time. Only the best value of a single
weight changes. The |weight| part still moves it towards zero by a fixed
amount, and the squared part makes the number we divide by larger, which
shrinks the weight a little more:

    lasso        soft_threshold(fit, alpha) / size
    elastic net  soft_threshold(fit, alpha * l1_ratio) / (size + alpha * (1 - l1_ratio))
"""

from mlscratch.lasso import Lasso, soft_threshold


class ElasticNet(Lasso):
    """Scale the columns first, so that the penalty treats them all alike."""

    def __init__(self, alpha=1.0, l1_ratio=0.5, max_rounds=10_000, tol=1e-10):
        super().__init__(alpha, max_rounds, tol)
        if not 0 <= l1_ratio <= 1:
            raise ValueError("l1_ratio must be between 0 and 1")
        self.l1_ratio = l1_ratio

    def _best_weight(self, fit_j, size):
        lasso_part = self.alpha * self.l1_ratio
        ridge_part = self.alpha * (1 - self.l1_ratio)
        return soft_threshold(fit_j, lasso_part) / (size + ridge_part)
