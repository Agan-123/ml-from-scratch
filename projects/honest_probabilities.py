"""How honest are naive Bayes's probabilities, and can isotonic regression repair them?

Naive Bayes assumes the 30 tumour measurements are independent. They are not:
the radius, perimeter and area of a tumour say nearly the same thing three
times. Each copy is counted as new evidence, so the model grows far too sure
of itself. It still sorts tumours well, but when it says 99.9 % it is not
right 999 times out of 1000.

To repair that, the tumours are split three ways:
  - half to train naive Bayes,
  - a quarter to learn what its probabilities are really worth, by fitting
    isotonic regression from its probability to the true answer,
  - a quarter to test both, which neither step has seen.

A quarter of 569 tumours is only 142, so every number is the mean over 50
random splits. Logistic regression, which does not assume independence, is
shown for comparison.

What it shows:
  - Naive Bayes sorts tumours well (AUC 0.986), but claims 99 % or more for
    96 % of them, and 4.4 % of those sure answers are wrong.
  - Isotonic regression brings the claims much closer to the truth. Its
    steps add ties, so the AUC drops a little, to 0.974.
  - It cannot fully repair it. Learned from only 71 tumours, its lowest and
    highest steps are often exactly 0 % and 100 %, so it is still sometimes
    wrong when it is sure. The log loss shows this: one wrong answer at
    100 % costs as much as thousands of right ones.
  - Logistic regression was honest to begin with: 0.3 % of its sure answers
    are wrong, and its log loss is 6 to 7 times lower.

Run from the main folder: python -m projects.honest_probabilities
This is a learning exercise, not medical software.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer

from mlscratch.isotonic import IsotonicRegression
from mlscratch.logistic_regression import LogisticRegression
from mlscratch.metrics import accuracy, calibration_curve, calibration_error, roc_auc
from mlscratch.naive_bayes import GaussianNB
from mlscratch.preprocessing import StandardScaler, train_test_split

SPLITS = 50
SURE = 0.99  # a probability this far from one half counts as "sure"


def log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sure_and_wrong(y, p):
    """Of the answers given with at least 99 % certainty: how many, and the share that is wrong."""
    sure = (p >= SURE) | (p <= 1 - SURE)
    wrong = (p >= 0.5).astype(int) != y
    return sure.mean(), (wrong & sure).sum() / max(sure.sum(), 1)


def score(y, p):
    share_sure, wrong_when_sure = sure_and_wrong(y, p)
    return [accuracy(y, (p >= 0.5).astype(int)), roc_auc(y, p), log_loss(y, p),
            calibration_error(y, p, bins=5), share_sure, wrong_when_sure]


def one_split(X, y, seed):
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.5, seed=seed)
    X_tune, X_test, y_tune, y_test = train_test_split(X_rest, y_rest, test_size=0.5, seed=seed)

    bayes = GaussianNB().fit(X_train, y_train)
    raw_tune, raw_test = bayes.predict_proba(X_tune)[:, 1], bayes.predict_proba(X_test)[:, 1]
    repaired = IsotonicRegression().fit(raw_tune, y_tune).predict(raw_test)

    scaler = StandardScaler().fit(X_train)
    logistic = LogisticRegression(l2=0.01).fit(scaler.transform(X_train), y_train)
    logistic_test = logistic.predict_proba(scaler.transform(X_test))
    return y_test, {"naive Bayes": raw_test, "naive Bayes + isotonic": repaired,
                    "logistic regression": logistic_test}


def main():
    data = load_breast_cancer()
    X, y = data.data, (data.target == 0).astype(int)  # 1 = malignant

    results = {}
    for seed in range(SPLITS):
        y_test, probabilities = one_split(X, y, seed)
        for name, p in probabilities.items():
            results.setdefault(name, []).append(score(y_test, p))

    print(f"Mean over {SPLITS} random splits, each tested on {len(y_test)} unseen tumours\n")
    print(f"{'':24}{'accuracy':>9}{'AUC':>7}{'log loss':>10}{'calibration':>13}"
          f"{'sure':>7}{'wrong when sure':>17}")
    for name, rows in results.items():
        a, auc, loss, gap, sure, wrong = np.mean(rows, axis=0)
        print(f"{name:24}{a:9.1%}{auc:7.3f}{loss:10.3f}{gap:13.3f}{sure:7.0%}{wrong:17.1%}")
    print("\ncalibration: the mean gap between the claimed chance and the real share,")
    print(f"in 5 bins (0 is best). sure: answers given with at least {SURE:.0%} certainty.")
    print("The log loss counts a wrong answer given at 100 % as about 35, so a few of")
    print("them decide it.")

    # One split in detail: what the probabilities claim, and what is true.
    y_test, probabilities = one_split(X, y, seed=0)
    print("\nOne split in detail: in each band of claimed chance, the share really malignant")
    for name in ("naive Bayes", "naive Bayes + isotonic"):
        claimed, real, counts = calibration_curve(y_test, probabilities[name], bins=5)
        print(f"  {name}")
        for c, r, n in zip(claimed, real, counts):
            print(f"    claimed {c:6.1%}   really {r:6.1%}   ({n} tumours)")


if __name__ == "__main__":
    main()
