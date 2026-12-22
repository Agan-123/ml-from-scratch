"""Read handwritten digits with our own neural network, and race the optimisers.

The digits project reached 98.7 % with nearest neighbours. Here a network
with one hidden layer of 64 units learns the same digits. The same network is
trained four times, once with each optimiser, to see how fast each one brings
the loss down. Last, the network shows which digits it was least sure about.

Run from the main folder: python -m projects.digit_network
"""

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.metrics import accuracy
from mlscratch.neural_network import MLPClassifier
from mlscratch.preprocessing import StandardScaler, train_test_split

# Each optimiser with a learning rate that suits it.
RACE = {"sgd": 0.05, "momentum": 0.005, "rmsprop": 0.001, "adam": 0.001}
CHECKPOINTS = (1, 5, 10, 20, 40)


def main():
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    print(f"{len(X_train)} digits to learn from, {len(X_test)} to test on\n")

    print("Training loss after each number of passes through the data:")
    print(f"{'optimiser':10}" + "".join(f"{n:>8}" for n in CHECKPOINTS) + f"{'test':>9}")
    models = {}
    for name, rate in RACE.items():
        model = MLPClassifier(hidden=(64,), epochs=max(CHECKPOINTS), optimiser=name,
                              learning_rate=rate).fit(X_train, y_train)
        models[name] = model
        losses = "".join(f"{model.losses_[n - 1]:8.3f}" for n in CHECKPOINTS)
        print(f"{name:10}{losses}{accuracy(y_test, model.predict(X_test)):9.1%}")
    print("Momentum at 0.005 moves just like plain descent at 0.05: with beta 0.9,")
    print("its remembered steps add up to 1 / (1 - 0.9) = 10 times the learning rate.")

    proba = models["adam"].predict_proba(X_test)
    sure = proba.max(axis=1)
    guess = models["adam"].classes_[proba.argmax(axis=1)]
    right = guess == y_test
    print(f"\nAdam's network, on the {len(y_test)} test digits:")
    print(f"  {right.sum()} right, with a median confidence of {np.median(sure[right]):.1%}")
    if (~right).any():
        print(f"  {(~right).sum()} wrong, with a median confidence of {np.median(sure[~right]):.1%}")
    print("  the five digits it was least sure about:")
    for i in np.argsort(sure)[:5]:
        second = proba[i].argsort()[-2]
        print(f"    a {y_test[i]}: it said {guess[i]} ({sure[i]:.0%}), "
              f"or else {second} ({proba[i, second]:.0%})")


if __name__ == "__main__":
    main()
