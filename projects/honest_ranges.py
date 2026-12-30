"""Honest ranges: a promise that holds on average can still fail for some of the patients.

The diabetes data has one number per patient that says how far the disease moved on in a
year. A range around each prediction should hold the true number 9 times in 10. Four ways to
make one:

    bell curve formula       1.645 spreads of the training errors to each side
    one radius for all       conformal prediction around linear regression
    a radius for each third  the same, but patients with a low, middle and high prediction
                             each get the radius that their own group needs
    quantile regression      a low and a high line, corrected by conformal prediction

What came out:

- The formula promises 90 % and gives 87.2 %. A model is always a bit too good on the rows
  it was trained on, so its training errors are too small. Conformal prediction measures the
  errors on other rows, and gives 91.1 %.
- That is a mean over all patients. With one radius, the range holds for 96.1 % of those with
  a low prediction, but for only 87.0 % of those with a high one. Their numbers are more
  spread out, so they need wider ranges.
- A radius for each third repairs this: 89.4 %, 91.7 % and 91.3 %. The low third gets ranges
  that are 143 wide, and the high third 213. The price is that every radius is learned from a
  third of the rows. Quantile regression does the same more smoothly.
- Now sort by the true number instead. Then every method misses more often at the high end,
  where only 80 % to 88 % are held. No method here promises anything about that. When you
  make the range, you know the prediction, but not the truth.

Run from the main folder: python -m projects.honest_ranges
"""

import numpy as np
from sklearn.datasets import load_diabetes

from mlscratch.conformal import conformal_radius
from mlscratch.linear_regression import LinearRegression
from mlscratch.preprocessing import StandardScaler, train_test_split
from mlscratch.quantile_regression import QuantileRegression

RUNS, MISS = 100, 0.1
THIRDS = ("low", "middle", "high")


def one_run(X, y, seed):
    """For every method the low and high ends on the test rows, and the thirds of these rows."""
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, 0.25, seed)
    X_train, X_aside, y_train, y_aside = train_test_split(X_rest, y_rest, 0.5, seed)
    scaler = StandardScaler().fit(X_train)
    X_train, X_aside, X_test = (scaler.transform(part) for part in (X_train, X_aside, X_test))

    model = LinearRegression().fit(X_train, y_train)
    trained, aside, guess = (model.predict(part) for part in (X_train, X_aside, X_test))
    errors = np.abs(y_aside - aside)
    # The edges come from the training rows, so the rows kept aside stay untouched.
    edges = np.quantile(trained, [1 / 3, 2 / 3])
    aside_third, test_third = np.searchsorted(edges, aside), np.searchsorted(edges, guess)

    ranges = {}
    bell = 1.645 * np.std(y_train - trained)
    ranges["bell curve formula"] = guess - bell, guess + bell
    radius = conformal_radius(errors, MISS)
    ranges["one radius for all"] = guess - radius, guess + radius
    radii = np.array([conformal_radius(errors[aside_third == third], MISS) for third in range(3)])
    ranges["a radius for each third"] = guess - radii[test_third], guess + radii[test_third]
    low, high = (QuantileRegression(q).fit(X_train, y_train) for q in (MISS / 2, 1 - MISS / 2))
    radius = conformal_radius(np.maximum(low.predict(X_aside) - y_aside, y_aside - high.predict(X_aside)), MISS)
    ranges["quantile regression"] = low.predict(X_test) - radius, high.predict(X_test) + radius

    true_third = np.searchsorted(np.quantile(y_train, [1 / 3, 2 / 3]), y_test)
    return ranges, y_test, test_third, true_third


def main():
    X, y = load_diabetes(return_X_y=True)
    print(f"{len(X)} patients, ranges that should hold the truth for {1 - MISS:.0%} of them, {RUNS} random splits")
    held, width, by_guess, by_truth = {}, {}, [], []
    for seed in range(RUNS):
        ranges, y_test, guess_third, true_third = one_run(X, y, seed)
        by_guess.append(guess_third)
        by_truth.append(true_third)
        for name, (low, high) in ranges.items():
            held.setdefault(name, []).append((low <= y_test) & (y_test <= high))
            width.setdefault(name, []).append(high - low)
    by_guess, by_truth = np.concatenate(by_guess), np.concatenate(by_truth)

    def table(title, values, groups, form):
        print(f"\n{title}")
        print(f"  {'':26}{'all':>8}" + "".join(f"{third:>8}" for third in THIRDS))
        for name, rows in values.items():
            rows = np.concatenate(rows)
            cells = [rows.mean(), *(rows[groups == third].mean() for third in range(3))]
            print(f"  {name:26}" + "".join(f"{cell:8{form}}" for cell in cells))

    table("How often the range holds the truth, by what the model predicts", held, by_guess, ".1%")
    table("How wide the ranges are, by what the model predicts", width, by_guess, ".0f")
    table("How often the range holds the truth, by the true value", held, by_truth, ".1%")


if __name__ == "__main__":
    main()
