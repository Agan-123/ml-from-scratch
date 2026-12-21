"""Diabetes progression: which measurements matter most?

442 patients had 10 measurements taken. A year later, a number told how far
their diabetes had moved on. This project asks two questions in turn:
how well can the measurements predict that number, and which of them carry
the information? Two different methods answer the second question, and it
is worth seeing whether they agree.

Run from the main folder: python -m projects.diabetes
This is a learning exercise, not medical advice.
"""

import numpy as np
from sklearn.datasets import load_diabetes

from mlscratch.cross_validation import cross_val_scores
from mlscratch.gradient_boosting import GradientBoostingRegressor
from mlscratch.lasso import Lasso
from mlscratch.linear_regression import LinearRegression
from mlscratch.metrics import r2_score
from mlscratch.preprocessing import StandardScaler, train_test_split
from mlscratch.regression_tree import DecisionTreeRegressor

# The dataset only calls the blood tests s1 to s6.
NAMES = {
    "age": "age",
    "sex": "sex",
    "bmi": "body mass index",
    "bp": "blood pressure",
    "s1": "total cholesterol",
    "s2": "LDL cholesterol",
    "s3": "HDL cholesterol",
    "s4": "cholesterol / HDL",
    "s5": "triglycerides (log)",
    "s6": "blood sugar",
}


def compare_models(X, y):
    print("How well can the measurements predict progression? (R2 over 5 folds)")
    models = {
        "linear regression": LinearRegression,
        "lasso, alpha 1": lambda: Lasso(1.0),
        "regression tree, depth 3": lambda: DecisionTreeRegressor(max_depth=3, min_samples_leaf=10),
        "gradient boosting": lambda: GradientBoostingRegressor(
            n_trees=150, learning_rate=0.05, max_depth=2, subsample=0.8
        ),
    }
    for name, make_model in models.items():
        scores = cross_val_scores(make_model, X, y, r2_score, scale=True)
        print(f"  {name:26} {scores.mean():5.2f} (folds from {scores.min():.2f} to {scores.max():.2f})")


def lasso_survivors(X, y, names):
    """Raise lasso's penalty step by step and note when each weight hits zero.

    The measurements that keep a weight the longest are the ones lasso finds
    hardest to do without. A big weight under a small penalty does not by
    itself mean a measurement matters: total and LDL cholesterol rise and
    fall together, so their large weights of opposite sign mostly cancel,
    and lasso drops them early.
    """
    X = StandardScaler().fit_transform(X)
    # Above this penalty every weight is zero.
    top = np.abs((X - X.mean(axis=0)).T @ (y - y.mean())).max() / len(y)
    alphas = np.geomspace(top / 1000, top, 60)
    weights = np.array([Lasso(alpha).fit(X, y).coef_ for alpha in alphas])
    survives = [alphas[np.flatnonzero(weights[:, j])].max(initial=0) for j in range(len(names))]

    print("\nLasso: raise the penalty and see which weights last longest")
    print(f"  {'measurement':22} {'weight, small penalty':>22} {'kept up to penalty':>19}")
    for j in np.argsort(survives)[::-1]:
        print(f"  {names[j]:22} {weights[0, j]:22.1f} {survives[j]:19.2f}")
    print("  (columns scaled to spread 1, so a weight is the change for one spread)")
    total, ldl = names.index("total cholesterol"), names.index("LDL cholesterol")
    print(f"  Correlation of total and LDL cholesterol: {np.corrcoef(X[:, total], X[:, ldl])[0, 1]:.2f}")


def permutation_importance(model, X, y, rng, repeats=5):
    """How much the test R2 drops when one column is shuffled.

    Shuffling keeps the column's values but breaks their link to each
    patient. If the model relied on that column, its score falls.
    """
    base = r2_score(y, model.predict(X))
    drops = []
    for j in range(X.shape[1]):
        scores = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            scores.append(r2_score(y, model.predict(shuffled)))
        drops.append(base - np.mean(scores))
    return base, np.array(drops)


def boosting_importance(X, y, names):
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    model = GradientBoostingRegressor(n_trees=150, learning_rate=0.05, max_depth=2, subsample=0.8)
    model.fit(X_train, y_train)
    base, drops = permutation_importance(model, X_test, y_test, np.random.default_rng(0))

    print(f"\nGradient boosting: shuffle one column of the test set (R2 is {base:.2f} unshuffled)")
    print(f"  {'measurement':22} {'R2 lost':>8}")
    for j in np.argsort(drops)[::-1]:
        print(f"  {names[j]:22} {drops[j]:8.3f}")


def main():
    data = load_diabetes()
    X, y = data.data, data.target
    names = [NAMES[name] for name in data.feature_names]
    print(f"{len(X)} patients, {X.shape[1]} measurements each\n")
    compare_models(X, y)
    lasso_survivors(X, y, names)
    boosting_importance(X, y, names)


if __name__ == "__main__":
    main()
