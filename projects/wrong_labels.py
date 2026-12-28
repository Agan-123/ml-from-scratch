"""Wrong labels: which models suffer least when some of the training labels are false?

Labels are often made by tired people, so some of them are wrong. Here a share of the
labels of the training digits is replaced by another digit, picked at random. The test
labels stay right, so the score shows what the model really learned.

What came out:

- Models that listen to one row at a time suffer most. With 40 % wrong labels, one
  nearest neighbour falls from 98.5 % to 60.4 %: it repeats every false label it meets.
- Asking more rows helps a lot. 15 neighbours still get 95.6 %, because the false labels
  are spread over nine digits, and the right one remains the most common.
- The same holds for trees. A full tree gives back all of its training labels, also the
  false ones, and falls to 48.3 %. Stopped at depth 6 it gets 73.6 %, and a forest of
  full trees 88.7 %, because the trees do not all make the same mistakes.
- Training longer can hurt. On clean labels the network gains from 100 passes over the
  data instead of 10 (96.9 % against 92.9 %). With 40 % wrong labels it loses (73.6 %
  against 87.4 %): it has begun to learn the mistakes by heart.
- Simple models have little room for mistakes. Softmax regression only falls from 95.4 %
  to 92.5 %, and with 60 % wrong labels it is as good as 15 neighbours (86 %).

So a model that gives back all of its training labels is not a good sign, if some of
those labels may be wrong. And these false labels were kind ones, picked at random. If
most of the ones were labelled as sevens, no amount of voting would help.

Run from the main folder: python -m projects.wrong_labels
"""

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.decision_tree import DecisionTreeClassifier
from mlscratch.knn import KNNClassifier
from mlscratch.metrics import accuracy
from mlscratch.naive_bayes import GaussianNB
from mlscratch.neural_network import MLPClassifier
from mlscratch.preprocessing import train_test_split
from mlscratch.random_forest import RandomForestClassifier
from mlscratch.softmax_regression import SoftmaxRegression

SHARES = (0.0, 0.1, 0.2, 0.4, 0.6)
SEEDS = range(3)

MODELS = {
    "1 nearest neighbour": lambda: KNNClassifier(k=1),
    "15 nearest neighbours": lambda: KNNClassifier(k=15),
    "one full tree": lambda: DecisionTreeClassifier(),
    "one tree, depth 6": lambda: DecisionTreeClassifier(max_depth=6),
    "forest of 30 full trees": lambda: RandomForestClassifier(n_trees=30),
    "naive Bayes": lambda: GaussianNB(smoothing=0.01),
    "softmax regression": lambda: SoftmaxRegression(steps=500),
    "softmax, strong l2": lambda: SoftmaxRegression(steps=500, l2=0.1),
    "network, 10 passes": lambda: MLPClassifier(hidden=(64,), epochs=10),
    "network, 100 passes": lambda: MLPClassifier(hidden=(64,), epochs=100),
}


def spoil(y, share, seed):
    """Replace a share of the labels by a different digit."""
    rng = np.random.default_rng(seed)
    y = y.copy()
    rows = rng.permutation(len(y))[: round(share * len(y))]
    y[rows] = (y[rows] + rng.integers(1, 10, len(rows))) % 10
    return y


def main():
    X, y = load_digits(return_X_y=True)
    X = X / 16
    print(f"Accuracy on test digits with right labels, mean of {len(SEEDS)} splits")
    print("In brackets: the share of its own training labels the model gives back\n")
    print(f"{'wrong labels:':25}" + "".join(f"{share:>13.0%}" for share in SHARES))
    for name, make_model in MODELS.items():
        cells = []
        for share in SHARES:
            test_scores, own_scores = [], []
            for seed in SEEDS:
                X_train, X_test, y_train, y_test = train_test_split(X, y, seed=seed)
                spoiled = spoil(y_train, share, seed)
                model = make_model().fit(X_train, spoiled)
                test_scores.append(accuracy(y_test, model.predict(X_test)))
                own_scores.append(accuracy(spoiled, model.predict(X_train)))
            cells.append(f"{100 * np.mean(test_scores):7.1f} ({100 * np.mean(own_scores):3.0f})")
        print(f"{name:25}" + "".join(cells))


if __name__ == "__main__":
    main()
