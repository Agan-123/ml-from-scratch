"""Many rows: a kernel SVM against random Fourier features, in accuracy and in time.

A kernel SVM compares every training row with every other one. Twice as many rows make
four times as many pairs, and it also needs more steps. Random Fourier features
(random_features.py) replace the kernel by a few hundred random waves. After that, any
linear model will do, and its work grows only in step with the rows. Here that model is
ridge regression on the labels -1 and +1, which is solved in one go.

The data is made up: a 4 x 4 chessboard in two columns, where 5 % of the labels are
turned around. No straight line helps here, and no model can get more than about 95 %
right. The settings for both models are chosen first, on other data from the same board.

What came out:

- With the same rows the kernel SVM is a little better: 91.6 % after 4000 rows,
  against 90.3 % for 300 waves and 90.7 % for 1000 waves.
- But its time explodes. From 2000 to 4000 rows, training took 4 times as long
  (0.4 and 1.6 seconds). The 300 waves needed 0.05 seconds for the 4000 rows.
- Time saved can be spent on more rows. With 32000 rows, 1000 waves got 92.2 % in 1.5
  seconds: better than the SVM on 4000 rows, and no slower. For the SVM, the table of
  pairs alone would take 8 gigabytes.
- The number of waves sets a limit. With 30 waves, 8 times as many rows bring 0.4
  points, because a mix of so few waves cannot draw a chessboard well.
- Predicting gets slower for the SVM with every training row, as there are more support
  vectors to compare with. For the waves it always takes the same time.

Run from the main folder: python -m projects.many_rows
"""

from time import perf_counter

import numpy as np

from mlscratch.kernel_svm import KernelSVM
from mlscratch.metrics import accuracy
from mlscratch.random_features import RandomFourierFeatures
from mlscratch.ridge import Ridge

GAMMAS = (0.5, 1, 2, 4, 8)
SVM_COSTS = (0.1, 1, 10, 100)
RIDGE_ALPHAS = (0.01, 0.1, 1, 10)
SIZES = (250, 500, 1000, 2000, 4000)
WAVES = (30, 100, 300, 1000)
MANY = 32000


def chessboard(rows, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 4, (rows, 2))
    y = np.floor(X).sum(axis=1).astype(int) % 2
    return X, np.where(rng.random(rows) < 0.05, 1 - y, y)


class WavesAndRidge:
    def __init__(self, waves, gamma, alpha, seed=0):
        self.waves = RandomFourierFeatures(waves, gamma, seed)
        self.ridge = Ridge(alpha=alpha)

    def fit(self, X, y):
        self.ridge.fit(self.waves.fit_transform(X), 2 * y - 1)
        return self

    def predict(self, X):
        return (self.ridge.predict(self.waves.transform(X)) > 0).astype(int)


def best_settings(make_model, strengths):
    """The gamma and the strength that do best on 1000 rows that are not used again."""
    X, y = chessboard(1000, seed=1000)
    X_test, y_test = chessboard(4000, seed=1001)
    return max(((gamma, strength) for gamma in GAMMAS for strength in strengths),
               key=lambda s: accuracy(y_test, make_model(*s).fit(X, y).predict(X_test)))


def measure(make_model, rows, runs=3):
    """The mean accuracy, and the shortest times: anything longer is other work on the computer."""
    scores, train_times, ask_times = [], [], []
    for seed in range(runs):
        X, y = chessboard(rows, seed)
        X_test, y_test = chessboard(4000, seed + 100)
        start = perf_counter()
        model = make_model().fit(X, y)
        trained = perf_counter()
        guess = model.predict(X_test)
        train_times.append(trained - start)
        ask_times.append(perf_counter() - trained)
        scores.append(accuracy(y_test, guess))
    return np.mean(scores), min(train_times), min(ask_times)


def main():
    print("4 x 4 chessboard with 5 % wrong labels, tested on 4000 new points, mean of 3 runs")
    print("(times are the shortest of the runs, and depend on the computer)")
    gamma, C = best_settings(lambda gamma, C: KernelSVM(C=C, gamma=gamma), SVM_COSTS)
    print(f"Chosen for the kernel SVM: gamma {gamma} and C {C}")
    wave_gamma, alpha = best_settings(lambda gamma, alpha: WavesAndRidge(300, gamma, alpha), RIDGE_ALPHAS)
    print(f"Chosen for the waves: gamma {wave_gamma} and alpha {alpha}\n")
    print(f"{'model':18}{'rows':>8}{'accuracy':>10}{'training':>12}{'predicting':>12}")

    def show(name, make_model, rows):
        score, train, ask = measure(make_model, rows)
        print(f"{name:18}{rows:8}{score:10.1%}{1000 * train:9.0f} ms{1000 * ask:9.0f} ms")

    for rows in SIZES:
        show("kernel SVM", lambda: KernelSVM(C=C, gamma=gamma), rows)
    for waves in WAVES:
        print()
        for rows in (*SIZES, MANY):
            show(f"{waves} waves", lambda: WavesAndRidge(waves, wave_gamma, alpha), rows)


if __name__ == "__main__":
    main()
