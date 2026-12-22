"""Wine types: put every classifier through the same test.

178 wines from three growers in the same region of Italy were analysed for 13
things, such as alcohol, colour and magnesium. Which grower made each wine?

Every model is scored the same fair way: 5-fold cross-validation, with the
columns scaled inside each fold. The second part shows what happens to the
models that measure distances when the columns are not scaled, and why trees
and naive Bayes do not mind: a tree only asks "is this value below a
threshold?", and naive Bayes measures every column against its own spread.

Run from the main folder: python -m projects.wine
"""

import time

from sklearn.datasets import load_wine

from mlscratch.cross_validation import cross_val_scores
from mlscratch.decision_tree import DecisionTreeClassifier
from mlscratch.knn import KNNClassifier
from mlscratch.metrics import accuracy
from mlscratch.naive_bayes import GaussianNB
from mlscratch.neural_network import MLPClassifier
from mlscratch.random_forest import RandomForestClassifier
from mlscratch.softmax_regression import SoftmaxRegression

MODELS = {
    "softmax regression": SoftmaxRegression,
    "neural network": lambda: MLPClassifier(hidden=(16,), epochs=100, learning_rate=0.05),
    "5 nearest neighbours": lambda: KNNClassifier(k=5),
    "naive Bayes": GaussianNB,
    "random forest": lambda: RandomForestClassifier(n_trees=100),
    "decision tree": DecisionTreeClassifier,
}


def main():
    X, y = load_wine(return_X_y=True)
    print(f"{len(X)} wines, {X.shape[1]} measurements each, 3 growers\n")

    print(f"{'model':22} {'accuracy':>9} {'spread':>7} {'seconds':>8}")
    results = []
    for name, make in MODELS.items():
        start = time.perf_counter()
        scores = cross_val_scores(make, X, y, accuracy, scale=True)
        results.append((scores.mean(), scores.std(), time.perf_counter() - start, name))
    for mean, spread, seconds, name in sorted(results, reverse=True):
        print(f"{name:22} {mean:9.1%} {spread:7.1%} {seconds:8.1f}")

    print("\nWithout scaling, proline (hundreds to over a thousand) drowns out the")
    print("other columns, most of which stay below 10:")
    for name in ("5 nearest neighbours", "naive Bayes", "random forest"):
        raw = cross_val_scores(MODELS[name], X, y, accuracy).mean()
        scaled = cross_val_scores(MODELS[name], X, y, accuracy, scale=True).mean()
        print(f"  {name:22} {raw:6.1%} unscaled, {scaled:6.1%} scaled")


if __name__ == "__main__":
    main()
