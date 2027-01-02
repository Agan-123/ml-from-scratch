"""Better together: does stacking beat its best member, or only add work?

Three models that see different things: a straight line, boosted trees, and a ridge
regression on squares and products. You can test them and keep the best one, take the plain
mean of their answers, or let stacking learn how much to trust each. Three data sets:

    diabetes         real patients, few and noisy
    smooth bends     made up by scikit-learn: waves, squares and lines (make_friedman1)
    lines and steps  made up here: some columns push evenly, others make the answer jump

What came out:

- On the smooth bends stacking wins in all 20 splits, with an error of 1.74 where the best
  member has 1.93. Trees and products are each right about different parts.
- On lines and steps the gain is small, 1.18 against 1.20, and it wins in 14 of 20 splits.
  The plain mean loses every time: two of its three members cannot jump, and it listens to
  them as much as to the trees.
- On the diabetes data it is not worth the work: 55.4 against 55.6, better in 12 of 20
  splits, which is close to a coin flip. A plain straight line is as good.
- The trap is real. If the trust is learned from rows that the members have already seen,
  the error on the diabetes data rises to 64.1, worse than any single member. The model that
  learned most by heart looks best there.

So stacking helps when the members are good at different things and there is enough data to
see it. Here it did no harm, if the answers it learned from were honest.

Run from the main folder: python -m projects.better_together
"""

import numpy as np
from sklearn.datasets import load_diabetes, make_friedman1

from mlscratch.gradient_boosting import GradientBoostingRegressor
from mlscratch.linear_regression import LinearRegression
from mlscratch.metrics import mean_squared_error
from mlscratch.preprocessing import StandardScaler, train_test_split
from mlscratch.ridge import Ridge
from mlscratch.stacking import Stacking
from projects.what_matters import BendingModel

RUNS = 20


class Remember:
    """In the place of a final model: keeps the honest answers, to try many final models on them."""

    def fit(self, answers, y):
        self.answers_, self.y_ = answers, y
        return self


MEMBERS = {
    "ridge regression": lambda: Ridge(1.0),
    "boosted trees": lambda: GradientBoostingRegressor(n_trees=60, learning_rate=0.15, max_depth=2),
    "squares and products": lambda: BendingModel(30.0),
}


def lines_and_steps(n, seed):
    """Made-up: one part is a straight line, and one part jumps."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = 2 * X[:, 0] + X[:, 1] - X[:, 2] + 3 * (X[:, 3] > 0) + 3 * (X[:, 4] > 0.5)
    return X, y + rng.normal(size=n)


DATA = {
    "diabetes": lambda: load_diabetes(return_X_y=True),
    "smooth bends": lambda: make_friedman1(400, noise=1.0, random_state=0),
    "lines and steps": lambda: lines_and_steps(400, seed=0),
}


def error(y, guess):
    return np.sqrt(mean_squared_error(y, guess))


def one_run(X, y, seed):
    """The typical error on new rows of each member, and of each way to use all of them."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, seed=seed)
    scaler = StandardScaler().fit(X_train)
    stack = Stacking(list(MEMBERS.values()), Remember, seed=seed).fit(scaler.transform(X_train), y_train)
    honest, test = stack.final_.answers_, stack.columns(scaler.transform(X_test))
    errors = {name: error(y_test, test[:, j]) for j, name in enumerate(MEMBERS)}
    best = np.argmin([error(y_train, column) for column in honest.T])
    errors["pick the best"] = error(y_test, test[:, best])
    errors["plain mean"] = error(y_test, test.mean(axis=1))
    final = LinearRegression().fit(honest, y_train)
    errors["stacking"] = error(y_test, final.predict(test))
    # The trap: learn the trust from rows that the members have already seen.
    seen = LinearRegression().fit(stack.columns(scaler.transform(X_train)), y_train)
    errors["stacking on seen rows"] = error(y_test, seen.predict(test))
    return errors, final.coef_


def main():
    print(f"Typical error on new rows, mean of {RUNS} random splits. Picking and stacking use 5 folds")
    results, trust = {}, {}
    for data, load in DATA.items():
        runs = [one_run(*load(), seed) for seed in range(RUNS)]
        results[data] = {name: np.array([errors[name] for errors, _ in runs]) for name in runs[0][0]}
        trust[data] = np.mean([weights for _, weights in runs], axis=0)

    print(f"\n{'':24}" + "".join(f"{data:>18}" for data in DATA))
    for name in results["diabetes"]:
        print(f"{name:24}" + "".join(f"{results[data][name].mean():18.3f}" for data in DATA))
    print("\nIn how many splits is it better than picking the best member?")
    for name in ("plain mean", "stacking"):
        wins = [np.sum(results[data][name] < results[data]["pick the best"]) for data in DATA]
        print(f"{name:24}" + "".join(f"{win:18}" for win in wins))
    print("\nThe trust that stacking gives, mean weight")
    for j, name in enumerate(MEMBERS):
        print(f"{name:24}" + "".join(f"{trust[data][j]:18.2f}" for data in DATA))


if __name__ == "__main__":
    main()
