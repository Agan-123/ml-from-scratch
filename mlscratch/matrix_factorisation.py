"""Matrix factorisation: fill in a table of ratings that has many gaps.

Rows are people, columns are things they rated, such as films. Most cells are
empty, because nobody has seen everything. The model guesses every cell as

    mean + person's bias + thing's bias + (person's taste) . (thing's traits)

The biases say that some people rate everything high, and that some films are
liked by nearly everyone. Taste and traits are short lists of numbers, one
list per person and one per film. If the first number of a film says how
funny it is, the first number of a person says how much they like that. But
nobody tells the model what the numbers mean. It finds whatever explains the
known ratings best.

It works because the table has a simple pattern. With 3 numbers per person
and per film there is far less to learn than there are cells, so a person's
few ratings are enough to place them near others with the same taste.

Training minimises the squared errors on the known cells, plus
penalty * (sum of all squared biases, tastes and traits). If both lists are
unknown this is hard. But when the traits are held fixed, each person is a
small ridge regression (ridge.py) with an exact answer, and the other way
round. So alternating least squares solves for all people, then for all
things, and so on. The loss can only go down.
"""

import numpy as np


class MatrixFactorisation:
    """fit takes a table with np.nan in the gaps. A larger penalty keeps the
    guesses for people with few ratings closer to the ordinary."""

    def __init__(self, size=3, penalty=1.0, rounds=50, biases=True, seed=0):
        if size < 0 or (size == 0 and not biases):
            raise ValueError("size must be at least 0, and above 0 without biases")
        if penalty <= 0:
            raise ValueError("penalty must be above 0")
        self.size = size
        self.penalty = penalty
        self.rounds = rounds
        self.biases = biases
        self.seed = seed

    def _solve(self, table, known, bias, vectors):
        """The best bias and vector for every row of the table, one row at a time."""
        if self.biases:  # a column of ones: its weight is the bias of the row
            vectors = np.column_stack([np.ones(len(vectors)), vectors])
        answer = np.zeros((len(table), vectors.shape[1]))
        for i in range(len(table)):
            seen = known[i]
            A = vectors[seen]
            left = A.T @ A + self.penalty * np.eye(A.shape[1])
            # A row without any rating gets all zeros: an ordinary guess.
            answer[i] = np.linalg.solve(left, A.T @ (table[i, seen] - self.mean_ - bias[seen]))
        if self.biases:
            return answer[:, 0], answer[:, 1:]
        return np.zeros(len(table)), answer

    def fit(self, table):
        table = np.asarray(table, dtype=float)
        known = ~np.isnan(table)
        if not known.any():
            raise ValueError("the table has no known values")
        self.mean_ = float(table[known].mean()) if self.biases else 0.0
        rng = np.random.default_rng(self.seed)
        # Random traits: if all started at 0, every taste would be solved as 0 too.
        self.traits_ = rng.normal(0, 0.1, (table.shape[1], self.size))
        self.column_bias_ = np.zeros(table.shape[1])
        self.losses_ = []
        for _ in range(self.rounds):
            self.row_bias_, self.tastes_ = self._solve(table, known, self.column_bias_, self.traits_)
            self.column_bias_, self.traits_ = self._solve(table.T, known.T, self.row_bias_, self.tastes_)
            sizes = sum((part**2).sum() for part in (self.row_bias_, self.tastes_, self.column_bias_, self.traits_))
            errors = (table - self.predict())[known]
            self.losses_.append(float((errors**2).sum() + self.penalty * sizes))
        return self

    def predict(self):
        """The whole table, with a guess in every cell."""
        return self.mean_ + self.row_bias_[:, None] + self.column_bias_ + self.tastes_ @ self.traits_.T
