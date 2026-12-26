"""Batch normalisation, dropout and early stopping: which one helps, and when?

All three are said to "make networks better", but they solve different
problems (see neural_network.py):

    dropout              too few examples: the network learns them by heart
    early stopping       the same, by stopping before that happens
    batch normalisation  slow or stuck training, mostly in deep networks

The first test gives a network with two hidden layers 100, 300 or 1348 digits
to learn from. The score is not only the accuracy but also the log loss on new
digits, which punishes a network that is sure and wrong. The second test gives
networks with 3 and 10 hidden layers only a few passes, at several learning rates.

What came out:

- In the first test no helper changes much. The network copes well without any.
  Batch normalisation gains a little, but only with all the digits.
- Early stopping is worse at every size. It has to set aside a fifth of the
  digits to know when to stop, and here those are worth more as examples.
- In the second test batch normalisation makes the difference between learning
  and not learning, once the network is deep or the learning rate is high.

Each number is the mean over several seeds, which change the starting weights
and which digits are used for training. The test digits stay the same.

Run from the main folder: python -m projects.network_helpers
"""

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.metrics import accuracy
from mlscratch.neural_network import MLPClassifier
from mlscratch.preprocessing import StandardScaler, train_test_split

SEEDS = range(5)
SIZES = (100, 300, 1348)
HELPERS = {
    "nothing": {},
    "batch norm": {"batch_norm": True},
    "dropout": {"dropout": 0.4},
    "early stopping": {"validation_fraction": 0.2, "patience": 5},
    "norm + dropout": {"batch_norm": True, "dropout": 0.4},
}


def run(X_train, y_train, X_test, y_test, size, seed, **settings):
    """Train on `size` random digits. Returns accuracy, log loss and passes used."""
    rows = np.random.default_rng(seed).permutation(len(X_train))[:size]
    scaler = StandardScaler().fit(X_train[rows])
    model = MLPClassifier(seed=seed, **settings).fit(scaler.transform(X_train[rows]), y_train[rows])
    proba = model.predict_proba(scaler.transform(X_test))
    guess = model.classes_[proba.argmax(axis=1)]
    of_truth = proba[np.arange(len(y_test)), np.searchsorted(model.classes_, y_test)]
    return accuracy(y_test, guess), -np.mean(np.log(of_truth + 1e-300)), len(model.losses_)


def main():
    X, y = load_digits(return_X_y=True)
    data = train_test_split(X, y)
    X_train, X_test, y_train, y_test = data
    data = X_train, y_train, X_test, y_test

    print(f"Two hidden layers of 64, up to 60 passes, tested on {len(y_test)} new digits")
    print(f"{'':16}" + "".join(f"{f'{n} digits':>22}" for n in SIZES))
    print(f"{'':16}" + f"{'accuracy':>13}{'log loss':>9}" * len(SIZES))
    errors = []
    for name, settings in HELPERS.items():
        line, passes = "", []
        for size in SIZES:
            results = [run(*data, size, seed, hidden=(64, 64), epochs=60, learning_rate=0.05, **settings)
                       for seed in SEEDS]
            right, loss, used = np.mean(results, axis=0)
            passes.append(used)
            errors.append(np.std(results, axis=0, ddof=1)[:2] / np.sqrt(len(SEEDS)))
            line += f"{right:13.1%}{loss:9.3f}"
        print(f"{name:16}{line}")
        if name == "early stopping":
            stopped = ", ".join(f"{p:.0f}" for p in passes)

    print(f"Early stopping ended after {stopped} passes on average.")
    by_size = np.reshape(errors, (len(HELPERS), len(SIZES), 2)).mean(axis=0)
    print("Typical error of these means, from the luck of the seeds: "
          + ", ".join(f"{right:.1%} and {loss:.3f}" for right, loss in by_size))

    rates = (0.01, 0.05, 0.2, 0.5, 1.0)
    print("\nAccuracy after only 5 passes over all 1348 digits, for each learning rate:")
    print(f"{'':28}" + "".join(f"{rate:>9}" for rate in rates))
    for depth in (3, 10):
        for name in ("nothing", "batch norm"):
            with np.errstate(all="ignore"):  # some of these blow up, which is the point
                means = [np.mean([run(*data, 1348, seed, hidden=(32,) * depth, epochs=5, learning_rate=rate,
                                      **HELPERS[name])[0] for seed in SEEDS]) for rate in rates]
            print(f"{f'{depth} layers, {name}':28}" + "".join(f"{m:9.1%}" for m in means))


if __name__ == "__main__":
    main()
