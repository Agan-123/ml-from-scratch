"""Three ways to say which columns matter, on made-up data where the truth is known.

The answer is the sum of four parts that vary equally much, and a bit of noise:

    line      a plain column
    bend      the square of a column: very low and very high values both push it up
    twins     the mean of two columns that are nearly copies of each other
    together  the product of two columns: neither says anything without the other

Two more columns are pure noise. The three ways to ask:

    lasso weight    a linear model that sets useless weights to zero
    shuffled        mix up one column on new rows: how much R2 does the model lose?
    Shapley share   share out each prediction fairly, and take the mean size of the shares

The last two explain any model. Here it is ridge regression on squares and products.

What came out:

- Lasso cannot see the bend or the product. Their weights are close to 0, just like those of
  the noise. An importance is only as good as its model: lasso's R2 is 0.50, not 0.94.
- Shuffling makes each twin look small, with 0.21 and 0.17 where the line has 0.50. If one
  twin is mixed up, the model still has the other. Shuffled as a block they lose 0.52, as
  much as the line. Shapley splits the credit too, but the two shares add up to about the
  share of the line.
- For the product it is the other way around. Shuffling either column destroys all of it, so
  each loses 0.47, and shuffling both loses no more. The losses do not add up to the whole.
  Shapley gives each half of the credit.
- On the diabetes data all three put body mass index, triglycerides and blood pressure on
  the same three places. They disagree about sex: fourth by Shapley, but shuffling it costs
  almost nothing. Shapley says how much the model uses a column, and shuffling says how much
  that helps on new patients. These are different questions.
- "Matters" always means "matters to this model". None of this says what causes what.

Run from the main folder: python -m projects.what_matters
"""

import numpy as np
from sklearn.datasets import load_diabetes

from mlscratch.lasso import Lasso
from mlscratch.metrics import r2_score
from mlscratch.preprocessing import PolynomialFeatures, StandardScaler, train_test_split
from mlscratch.ridge import Ridge
from mlscratch.shapley import shapley_values
from projects.diabetes import NAMES, permutation_importance

COLUMNS = ["line", "bend", "twin 1", "twin 2", "together 1", "together 2", "noise 1", "noise 2"]


class BendingModel:
    """Ridge regression on the columns, their squares and their products."""

    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, y):
        self.make_ = PolynomialFeatures(2).fit(X)
        self.scaler_ = StandardScaler().fit(self.make_.transform(X))
        self.model_ = Ridge(self.alpha).fit(self.scaler_.transform(self.make_.transform(X)), y)
        return self

    def predict(self, X):
        return self.model_.predict(self.scaler_.transform(self.make_.transform(X)))


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(COLUMNS)))
    X[:, 3] = X[:, 2] + 0.1 * rng.normal(size=n)  # twin 2 is nearly a copy of twin 1
    # Each of the four parts has spread 1, so each matters equally much.
    y = X[:, 0] + (X[:, 1] ** 2 - 1) / np.sqrt(2) + (X[:, 2] + X[:, 3]) / 2 + X[:, 4] * X[:, 5]
    return X, y + 0.5 * rng.normal(size=n)


def shapley_importance(model, X, background, rows, orders):
    """The mean size of the shares over some rows."""
    shares = [shapley_values(model.predict, row, background, orders, seed)[0] for seed, row in enumerate(X[:rows])]
    return np.mean(np.abs(shares), axis=0)


def compare(X, y, names, alpha, penalty, rows=100, orders=20):
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    model, lasso = BendingModel(alpha).fit(X_train, y_train), Lasso(penalty).fit(X_train, y_train)
    base, drops = permutation_importance(model, X_test, y_test, np.random.default_rng(0), repeats=20)
    shares = shapley_importance(model, X_test, X_train[:50], rows, orders)
    print(f"  R2 on new rows: bending model {base:.2f}, lasso {r2_score(y_test, lasso.predict(X_test)):.2f}")
    print(f"  {'':22}{'lasso weight':>13}{'shuffled: R2 lost':>19}{'Shapley share':>15}")
    for j in np.argsort(-shares) if len(names) > 8 else range(len(names)):
        print(f"  {names[j]:22}{lasso.coef_[j]:13.2f}{drops[j]:19.3f}{shares[j]:15.2f}")
    return model, X_train, X_test, y_test


def shuffle_together(model, X, y, columns, repeats=20):
    """The R2 lost if these columns are shuffled as one block, so that they stay a pair."""
    rng, scores = np.random.default_rng(0), []
    for _ in range(repeats):
        shuffled = X.copy()
        shuffled[:, columns] = X[rng.permutation(len(X))][:, columns]
        scores.append(r2_score(y, model.predict(shuffled)))
    return r2_score(y, model.predict(X)) - np.mean(scores)


def main():
    print("Made-up data: 2000 rows. The line, the bend, the twins and the pair each matter equally")
    model, _, X_test, y_test = compare(*make_data(2000, seed=0), COLUMNS, alpha=1.0, penalty=0.05)
    print("  Shuffled as a block, R2 lost:")
    for name, columns in {"line": [0], "bend": [1], "both twins": [2, 3], "both together": [4, 5]}.items():
        print(f"    {name:20}{shuffle_together(model, X_test, y_test, columns):8.3f}")

    data = load_diabetes()
    print(f"\nDiabetes: {len(data.data)} patients")
    names = [NAMES[name] for name in data.feature_names]
    model, _, X_test, y_test = compare(data.data, data.target, names, alpha=300.0, penalty=2.0)
    total, ldl = names.index("total cholesterol"), names.index("LDL cholesterol")
    print(f"  Total and LDL cholesterol shuffled as a block: {shuffle_together(model, X_test, y_test, [total, ldl]):.3f}")


if __name__ == "__main__":
    main()
