"""When a disease is rare, accuracy and AUC can look good while most alarms are wrong.

In the breast cancer data 37 % of the tumours are malignant. In a screening
of healthy people it would be far fewer. Here we train a model once, and then
test it on groups where malignant tumours are more and more rare, by leaving
most of them out of the test. The model and its scores stay exactly the same.
Only the mix of patients changes.

Leaving tumours out is a matter of luck, so every number is the mean over 300
random choices. There are two models: one uses all 30 measurements, and a
weaker one only two, the texture and the smoothness.

Run from the main folder: python -m projects.rare_tumours
This is a learning exercise, not medical software.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer

from mlscratch.logistic_regression import LogisticRegression
from mlscratch.metrics import accuracy, average_precision, precision_recall_curve, roc_auc
from mlscratch.preprocessing import StandardScaler, train_test_split

# One malignant tumour among this many. At 1 in 30 only 6 are left among the
# 180 benign ones; any rarer, and there would be too few to measure anything.
ONE_IN = (3, 10, 30)
DRAWS = 300


def alarms_right(y, scores, find=0.8):
    """Precision at the highest threshold that finds at least this share of the cases."""
    precision, recall, _ = precision_recall_curve(y, scores)
    return precision[np.argmax(recall >= find)]


def test_group(y, one_in, rng):
    """All benign rows, and just enough random malignant ones."""
    benign, malignant = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    keep = max(1, round(len(benign) / (one_in - 1)))
    return np.concatenate([benign, rng.choice(malignant, keep, replace=False)])


def main():
    data = load_breast_cancer()
    y = (data.target == 0).astype(int)  # the dataset uses 0 for malignant
    X_train, X_test, y_train, y_test = train_test_split(data.data, y, test_size=0.5)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    print(f"{len(y_train)} tumours to learn from; in the test {np.sum(y_test == 0)} benign ones "
          f"and up to {y_test.sum()} malignant ones")

    names = list(data.feature_names)
    weak = [names.index("mean texture"), names.index("mean smoothness")]
    for title, columns in (("All 30 measurements", range(30)), ("Only texture and smoothness", weak)):
        columns = list(columns)
        model = LogisticRegression(l2=0.01).fit(X_train[:, columns], y_train)
        scores = model.predict_proba(X_test[:, columns])
        print(f"\n{title}")
        print(f"  {'malignant':12}{'always benign':>14}{'accuracy':>10}{'AUC':>8}{'avg precision':>15}"
              f"{'alarms right when 80 % are found':>35}")
        for one_in in ONE_IN:
            rng = np.random.default_rng(0)
            results = []
            for _ in range(DRAWS):
                rows = test_group(y_test, one_in, rng)
                truth, s = y_test[rows], scores[rows]
                results.append([1 - truth.mean(), accuracy(truth, (s >= 0.5).astype(int)), roc_auc(truth, s),
                                average_precision(truth, s), alarms_right(truth, s)])
            plain, right, auc, ap, precision = np.mean(results, axis=0)
            print(f"  {f'1 in {one_in}':12}{plain:14.1%}{right:10.1%}{auc:8.3f}{ap:15.3f}{precision:35.1%}")


if __name__ == "__main__":
    main()
