"""A small convolutional network reads digits, and digits that have moved.

The plain neural network sees a digit as 64 separate numbers. It has no idea
that pixel 10 is next to pixel 11, so if a digit is drawn one pixel further
to the right, every one of its inputs changes. The convolutional network slides
the same 3 x 3 filters over every position, so one might expect it to mind
much less.

Both networks first learn from the training digits as drawn, and are tested
on the test digits as drawn and moved by one or two pixels. Then both learn
again, this time also from copies of the training digits moved by up to one
pixel in every direction. Making extra training data like this is called data
augmentation. Pixels are divided by 16, so that they run from 0 to 1.

What we saw. Trained on the digits as drawn, both networks fall from about
97 % to about 52 % when the digits move one pixel to the right. The
convolutional network is hardly better, because its last layer is an
ordinary dense layer: it still ties each pattern to one of 16 places. Sliding
filters do not make a network ignore position by themselves.

With the moved copies, both networks handle moves of one pixel. Now the
convolutional network shows its strength: it reads the digits as drawn best,
98.9 %, with 1370 weights instead of 4810, and on digits moved 2 pixels,
which neither network ever saw, it keeps 63.0 % against 42.8 %. What its
filters learned about a stroke in one place, they use in every place.

Run from the main folder: python -m projects.digit_convnet
"""

import itertools
import time

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.convolution import ConvNetClassifier
from mlscratch.metrics import accuracy
from mlscratch.neural_network import MLPClassifier
from mlscratch.preprocessing import train_test_split

TESTS = {"as drawn": (0, 0), "1 right": (0, 1), "1 down": (1, 0), "1 down, 1 right": (1, 1), "2 right": (0, 2)}


def shift(images, down, right):
    """Move every image down and right (negative numbers: up and left).

    np.roll moves the pixels that fall off one edge back in at the other, so
    those rows and columns are blanked (set to 0) afterwards.
    """
    moved = np.roll(images, (down, right), axis=(1, 2))
    # Moving down by 1 wraps the bottom row to the top; moving up by 1, the
    # top row to the bottom. slice(0, 0) is empty, so no move blanks nothing.
    moved[:, slice(0, down) if down >= 0 else slice(down, None)] = 0
    moved[:, :, slice(0, right) if right >= 0 else slice(right, None)] = 0
    return moved


def make_models():
    return {
        "plain network": (MLPClassifier(hidden=(64,), epochs=20, optimiser="adam", learning_rate=0.01),
                          lambda images: images.reshape(len(images), -1)),
        "convolutional": (ConvNetClassifier(filters=8, epochs=20), lambda images: images),
    }


def train_and_test(X_train, y_train, X_test, y_test):
    print(f"{'':15}{'weights':>8}{'time':>7}" + "".join(f"{name:>17}" for name in TESTS))
    models = make_models()
    for name, (model, prepare) in models.items():
        start = time.perf_counter()
        model.fit(prepare(X_train), y_train)
        seconds = time.perf_counter() - start
        weights = sum(p.size for p in model.params_)
        scores = [accuracy(y_test, model.predict(prepare(shift(X_test, *move)))) for move in TESTS.values()]
        print(f"{name:15}{weights:8}{seconds:6.1f}s" + "".join(f"{s:17.1%}" for s in scores))
    return models


def main():
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(digits.images / 16, digits.target)
    print(f"{len(X_train)} digits to learn from, {len(X_test)} to test on. Test accuracy:\n")

    print("Trained on the digits as drawn")
    train_and_test(X_train, y_train, X_test, y_test)

    moves = list(itertools.product((-1, 0, 1), repeat=2))
    X_more = np.concatenate([shift(X_train, *move) for move in moves])
    y_more = np.tile(y_train, len(moves))
    print(f"\nTrained on the digits moved by up to 1 pixel in every direction ({len(X_more)} images)")
    models = train_and_test(X_more, y_more, X_test, y_test)

    weights = models["convolutional"][0].conv_.weights[:, 0]
    print("\nThe 8 filters the second convolutional network learned (+ positive, - negative, . near 0):")
    marks = np.where(weights > 0.25, "+", np.where(weights < -0.25, "-", "."))
    for row in range(3):
        print("  " + "    ".join(" ".join(marks[f, row]) for f in range(len(weights))))


if __name__ == "__main__":
    main()
