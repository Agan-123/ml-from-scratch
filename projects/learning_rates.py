"""Learning rates: does a schedule help, and when?

Networks learn to read digits in 10 passes, with a constant learning rate or one that goes
down along a cosine (schedules.py), and with or without warming up in the first tenth of
the training. Every combination is tried with four learning rates and six splits.

What came out:

- Going down helps most when the rate is large. With two hidden layers and plain gradient
  descent, the best constant rate gives 91.1 %, and the best cosine 96.1 %.
- It also removes bad luck. With a constant rate of 0.1 the worst of the six runs ended at
  68.8 %, because the last steps were still large jumps. With the cosine it got 93.1 %.
- If the rate is too small already, making it smaller hurts: at 0.03 the cosine falls from
  89.4 % to 82.0 %. The training is over before the network has got there.
- Warming up is no cure for everything. For plain gradient descent it changes little at
  good rates, and at rates that are too large it helps in some cases and harms in others.
- It does help Adam in a deep network at a high rate: with six hidden layers and a rate of
  0.03, from 84.1 % to 91.1 % without the cosine, and from 92.7 % to 95.5 % with it.
- With both, Adam gets at least 95.2 % for any rate from 0.003 to 0.03. So the main gain is
  that you do not have to hit the right rate so exactly.

The best rates here were picked by looking at the test rows, which flatters every plan a
little. Compare the plans with each other, and do not take the numbers as a promise.

Run from the main folder: python -m projects.learning_rates
"""

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.metrics import accuracy
from mlscratch.neural_network import MLPClassifier
from mlscratch.preprocessing import train_test_split

PLANS = {
    "constant": {},
    "cosine": dict(schedule="cosine"),
    "warm up, constant": dict(warm_up=0.1),
    "warm up, cosine": dict(schedule="cosine", warm_up=0.1),
}
SEEDS = range(6)


def table(X, y, title, rates, **options):
    """Mean accuracy on test rows, with the worst run in brackets."""
    print(f"\n{title}")
    print(f"{'learning rate':20}" + "".join(f"{rate:>18}" for rate in rates))
    for name, plan in PLANS.items():
        cells = []
        for rate in rates:
            scores = []
            for seed in SEEDS:
                X_train, X_test, y_train, y_test = train_test_split(X, y, seed=seed)
                model = MLPClassifier(learning_rate=rate, seed=seed, **options, **plan)
                with np.errstate(all="ignore"):  # a network that blows up is a result, too
                    scores.append(accuracy(y_test, model.fit(X_train, y_train).predict(X_test)))
            cells.append(f"{np.mean(scores):9.1%} ({min(scores):6.1%})")
        print(f"{name:20}" + "".join(f"{cell:>18}" for cell in cells), flush=True)


def main():
    digits = load_digits()
    X, y = digits.data / 16, digits.target
    print(f"Accuracy on digits after 10 passes: mean of {len(SEEDS)} runs (worst run)")
    table(X, y, "Two hidden layers, plain gradient descent", (0.03, 0.1, 0.3, 1.0), hidden=(32, 32), epochs=10)
    table(X, y, "Six hidden layers, plain gradient descent", (0.03, 0.1, 0.2, 0.3), hidden=(32,) * 6, epochs=10)
    table(X, y, "Six hidden layers, Adam", (0.001, 0.003, 0.01, 0.03), hidden=(32,) * 6, epochs=10,
          optimiser="adam")


if __name__ == "__main__":
    main()
