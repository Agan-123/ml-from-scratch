"""A score too good to be true: how to predict pure noise with high accuracy.

You have 60 patients and 2000 measurements of each, and want to predict who gets ill.
That is a lot of columns for so few rows, so you first pick the 20 columns that differ
most between the ill and the healthy. Then you test a model on these columns with
cross-validation, as you should. The score is great. What went wrong?

Here everything is made up, and the measurements are random numbers. They have nothing
to do with the labels, which are coin flips. So no honest test can give more than 50 %
on average. The same model is tested in three ways:

    picked first    Pick the columns with all 60 rows, then cross-validate.
    picked inside   Pick the columns again in every fold, from the training rows only.
    new patients    Pick and train with all 60 rows, then test on 1000 new ones. This
                    is what really happens when the model is put to use.

The mistake is that the test rows helped to choose the columns. Among 2000 random
columns some always fit the labels by luck, in all 60 rows, and so in the test rows as
well. The model then finds in the test rows just what was used to pick the columns.

What came out:

- With 2000 columns of noise, picking first gives 91.0 %. New patients give 49.9 %, and
  picking inside the folds says so: 49.6 %.
- The more columns there are to pick from, the better the lie: 71.4 % with 100 columns
  and 95.3 % with 10000. With only 20 columns nothing is picked, and the score is honest.
- It is not the fault of one model. A linear discriminant is fooled as well (87.3 %).
- When 5 of the 2000 columns are really useful, the wrong way still promises far too
  much: 94.5 %, where new patients give 68.8 %. Picking inside says 65.1 %. That is a
  little low, because every fold trains on 48 patients instead of 60.

The rule: every step that looks at the labels belongs inside the folds.

Run from the main folder: python -m projects.too_good
"""

import numpy as np

from mlscratch.cross_validation import cross_val_scores, k_fold
from mlscratch.lda import LinearDiscriminantAnalysis
from mlscratch.metrics import accuracy
from mlscratch.naive_bayes import GaussianNB

ROWS, KEEP, RUNS = 60, 20, 100
COLUMNS = (20, 100, 500, 2000, 10000)


def best_columns(X, y, keep=KEEP):
    """The columns whose means differ most between the classes, measured in spreads."""
    a, b = X[y == 0], X[y == 1]
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return np.argsort(-gap / np.sqrt(a.var(axis=0) / len(a) + b.var(axis=0) / len(b)))[:keep]


def picked_inside(make_model, X, y):
    scores = []
    for train, test in k_fold(len(X)):
        columns = best_columns(X[train], y[train])
        model = make_model().fit(X[train][:, columns], y[train])
        scores.append(accuracy(y[test], model.predict(X[test][:, columns])))
    return np.mean(scores)


def one_run(make_model, n_columns, seed, useful=0):
    """The three scores. The first `useful` columns really differ, by one spread."""
    rng = np.random.default_rng(seed)
    y, y_new = rng.integers(2, size=ROWS), rng.integers(2, size=1000)
    X, X_new = rng.normal(size=(ROWS, n_columns)), rng.normal(size=(1000, n_columns))
    X[:, :useful] += y[:, None]
    X_new[:, :useful] += y_new[:, None]
    columns = best_columns(X, y)
    first = np.mean(cross_val_scores(make_model, X[:, columns], y, accuracy))
    model = make_model().fit(X[:, columns], y)
    return first, picked_inside(make_model, X, y), accuracy(y_new, model.predict(X_new[:, columns]))


def main():
    print(f"{ROWS} made-up patients, labels by coin flip, the best {KEEP} columns are kept.")
    print(f"Mean accuracy over {RUNS} runs:\n")
    print(f"{'':36}{'picked first':>14}{'picked inside':>15}{'new patients':>14}")

    def show(title, make_model, n_columns, useful=0):
        scores = np.array([one_run(make_model, n_columns, seed, useful) for seed in range(RUNS)])
        first, inside, new = scores.mean(axis=0)
        print(f"{title:36}{first:14.1%}{inside:15.1%}{new:14.1%}")

    for n in COLUMNS:
        show(f"naive Bayes, {n} columns", GaussianNB, n)
    show("linear discriminant, 2000 columns", LinearDiscriminantAnalysis, 2000)
    print()
    show("naive Bayes, 5 of 2000 are useful", GaussianNB, 2000, useful=5)


if __name__ == "__main__":
    main()
