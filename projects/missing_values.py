"""Missing values: how should you fill the gaps, and what do they cost?

Most models cannot work with a table that has gaps. Dropping every row with a gap sounds
clean, but with 30 columns and 10 % gaps only 4.3 % of the rows are whole. So the gaps must
be filled. Here we make the gaps ourselves, so we know the true values, and try three ways:

    mean           the mean of the column
    10 neighbours  the mean of the 10 most similar rows that have the value
    model          predict each column from all the others with ridge regression, and go
                   round 10 times, as the others had gaps as well

Everything is learned from the training rows only. In the end ridge regression predicts the
label, so the final score shows what the gaps cost.

What came out:

- The more the columns have in common, the better they can be filled. On the tumours, with
  10 % gaps, the model is off by 0.35 spreads, and the mean by 1.01. On the diabetes data
  it is 0.70 against 1.03.
- Then gaps cost little. With half of the tumour values gone, the accuracy falls from
  95.6 % to 94.2 % with the model, and to 91.6 % with the mean.
- What nobody else knows is lost. With half of the diabetes values gone, R2 falls from 0.48
  to 0.32, and the three ways differ by less than 0.01.
- It matters why a value is missing. If only values above the median can go missing, every
  way fills in numbers that are too low, since nobody shows it the large ones. With 30 %
  gaps the error of the model grows from 0.48 to 0.69 on the tumours, and from 0.80 to 0.98
  on the diabetes data. No table with gaps can tell you that this is going on.

Run from the main folder: python -m projects.missing_values
"""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes

from mlscratch.metrics import accuracy, r2_score
from mlscratch.preprocessing import StandardScaler, train_test_split
from mlscratch.ridge import Ridge

RUNS = 20


class MeanFill:
    def fit(self, X):
        self.means_ = np.nanmean(X, axis=0)
        return self

    def transform(self, X):
        return np.where(np.isnan(X), self.means_, X)


class NeighbourFill(MeanFill):
    """The mean of the k most similar training rows in which this column is known."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X):
        self.X_ = X
        return super().fit(X)

    def transform(self, X):
        filled = super().transform(X)
        known, there = ~np.isnan(X), ~np.isnan(self.X_)
        a, b = np.where(known, X, 0), np.where(there, self.X_, 0)
        # The squared distances, only over the columns that both rows have.
        both = known.astype(float) @ there.T
        total = a**2 @ there.T + known @ (b**2).T - 2 * a @ b.T
        distance = np.where(both > 0, total / np.maximum(both, 1), np.inf)
        for column in range(X.shape[1]):
            gaps = np.flatnonzero(~known[:, column])
            givers = np.flatnonzero(there[:, column])
            nearest = np.argsort(distance[np.ix_(gaps, givers)], axis=1)[:, : self.k]
            filled[gaps, column] = self.X_[givers[nearest], column].mean(axis=1)
        return filled


class ModelFill(MeanFill):
    """Predict every column from all others. The others have gaps too, so start with the
    means and go round a few times: better fills make better models, and the reverse."""

    def __init__(self, rounds=10, alpha=1.0):
        self.rounds = rounds
        self.alpha = alpha

    def fit(self, X):
        super().fit(X)
        self.models_ = []
        self._go_round(X, train=True)
        return self

    def transform(self, X):
        return self._go_round(X, train=False)

    def _go_round(self, X, train):
        filled, gaps = super().transform(X), np.isnan(X)
        columns = np.arange(X.shape[1])
        for step in range(self.rounds * len(columns)):
            column = step % len(columns)
            others = filled[:, columns != column]
            gap = gaps[:, column]
            if train:
                self.models_.append(Ridge(self.alpha).fit(others[~gap], X[~gap, column]))
            if gap.any():
                filled[gap, column] = self.models_[step].predict(others[gap])
        return filled


FILLS = {"mean": MeanFill, "10 neighbours": NeighbourFill, "model": ModelFill}


def make_gaps(X, share, rng, hide_large=False):
    """Take values away by luck. With hide_large only values above the median of their
    column can go missing, with the same share of gaps in total."""
    chance = np.where(X > np.median(X, axis=0), 2 * share, 0) if hide_large else share
    return np.where(rng.random(X.shape) < chance, np.nan, X)


def one_run(X, y, score, share, hide_large, seed):
    """The error of the filled values and the final score, for every way to fill."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, seed=seed)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    rng = np.random.default_rng(seed)
    gappy_train, gappy_test = (make_gaps(part, share, rng, hide_large) for part in (X_train, X_test))
    holes = np.isnan(gappy_test)
    results = {"no gaps": (0.0, score(y_test, Ridge(1.0).fit(X_train, y_train).predict(X_test)))}
    for name, make_fill in FILLS.items():
        fill = make_fill().fit(gappy_train)
        train, test = fill.transform(gappy_train), fill.transform(gappy_test)
        error = np.sqrt(np.mean((test - X_test)[holes] ** 2))
        results[name] = error, score(y_test, Ridge(1.0).fit(train, y_train).predict(test))
    whole = ~np.isnan(gappy_train).any(axis=1)
    return results, whole.mean()


def show(title, X, y, score, hide_large=False):
    print(f"\n{title}")
    print(f"{'gaps':>5}{'whole rows':>12}  " + "".join(f"{name:>17}" for name in ("no gaps", *FILLS)))
    for share in (0.1, 0.3, 0.5):
        if hide_large and share == 0.5:
            continue  # nothing above the median would be left
        runs = [one_run(X, y, score, share, hide_large, seed) for seed in range(RUNS)]
        cells = []
        for name in ("no gaps", *FILLS):
            error, result = np.mean([results[name] for results, _ in runs], axis=0)
            cells.append(f"{error:8.2f} {result:8.3f}")
        print(f"{share:5.0%}{np.mean([whole for _, whole in runs]):12.1%}  " + "".join(cells), flush=True)


def right_side(y, guess):
    return accuracy(y, np.where(guess > 0.5, 1, 0))


def main():
    print(f"For every way to fill: error of the filled values in spreads, then the final score ({RUNS} runs)")
    tumours, diabetes = load_breast_cancer(), load_diabetes()
    show("Tumours, 30 columns that say much the same; the score is accuracy",
         tumours.data, tumours.target, right_side)
    show("Diabetes, 10 columns that say different things; the score is R2",
         diabetes.data, diabetes.target, r2_score)
    show("Tumours, but only large values go missing", tumours.data, tumours.target, right_side, hide_large=True)
    show("Diabetes, but only large values go missing", diabetes.data, diabetes.target, r2_score, hide_large=True)


if __name__ == "__main__":
    main()
