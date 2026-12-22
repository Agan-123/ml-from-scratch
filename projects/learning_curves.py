"""Learning curves: does more training data help each model?

Each model learns the handwritten digits from a growing number of training
examples, and is scored on the same test digits every time. Two numbers per
size tell different stories:

    train  accuracy on the digits it learned from
    test   accuracy on digits it never saw

A big gap between them means the model is still learning the training set by
heart, so more data should help. When test accuracy has caught up with train
accuracy, more of the same data will not help much: the model itself is the
limit.

Naive Bayes even gets a little worse after 400 digits, on the training digits
as well as the test ones. scikit-learn's GaussianNB gives exactly the same
numbers, so this is the method, not a bug. It gives every pixel of every digit
its own bell curve, and many pixels are almost always 0 for a digit, so their
curves are extremely narrow. The likely reason is that more data brings more
digits where one such pixel is a little off, and that one pixel can then
outvote all the others.

Run from the main folder: python -m projects.learning_curves
"""

import time

from sklearn.datasets import load_digits

from mlscratch.knn import KNNClassifier
from mlscratch.metrics import accuracy
from mlscratch.naive_bayes import GaussianNB
from mlscratch.neural_network import MLPClassifier
from mlscratch.preprocessing import StandardScaler, train_test_split
from mlscratch.softmax_regression import SoftmaxRegression

SIZES = (25, 50, 100, 200, 400, 800, 1348)
MODELS = {
    "naive Bayes": GaussianNB,
    "softmax regression": lambda: SoftmaxRegression(steps=500),
    "3 nearest neighbours": lambda: KNNClassifier(k=3),
    "neural network": lambda: MLPClassifier(hidden=(64,), epochs=50),
}


def main():
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    # Scaling is learned from all the training rows; each smaller set is a
    # part of them, so the test digits still stay unseen.
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    print(f"Tested on the same {len(X_test)} digits each time; train / test accuracy\n")

    print(f"{'training digits':22}" + "".join(f"{n:>12}" for n in SIZES))
    for name, make in MODELS.items():
        start = time.perf_counter()
        cells = []
        for n in SIZES:
            model = make().fit(X_train[:n], y_train[:n])
            train = accuracy(y_train[:n], model.predict(X_train[:n]))
            test = accuracy(y_test, model.predict(X_test))
            cells.append(f"{train:5.0%} /{test:4.0%}")
        print(f"{name:22}" + "".join(f"{c:>12}" for c in cells)
              + f"   ({time.perf_counter() - start:.1f} s)")


if __name__ == "__main__":
    main()
