"""Digits with noise: an autoencoder that learns to clean them, against PCA.

Every pixel, from 0 to 1, gets a random error with a spread of 0.4. That is a
lot: the digits are hard to see. Can it be taken away again? Not by looking at
one pixel, but a digit is more than its pixels. Strokes are smooth, corners are
empty, and there are only ten shapes. Whoever knows that can clean.

    PCA                 keeps the 8 directions in which clean digits differ most,
                        and drops the rest, with most of the noise. (8 was best
                        on the training rows.)
    copying autoencoder learned to give back clean digits
    cleaner             the same network, but it saw noisy digits in training and
                        had to give back the clean ones

Two questions: how close do the pixels get to the clean image, and can a
program (k nearest neighbours) still read the digits?

What came out:

- The cleaner wins on pixels. The typical error falls from 0.40 to 0.17, where
  PCA gets 0.21. Even without hidden layers it beats PCA, with 0.18.
- The task matters more than the network. The network that learned to copy has
  never seen noise, and leaves an error of 0.31.
- But cleaning does not help with reading! The reader gets 92.4 % of the noisy
  digits right, and at most 87.8 % of the cleaned ones. It compares all 64
  pixels, and there the noise largely averages out. A cleaner has to decide what
  the digit was, and when it is wrong it draws a neat, wrong digit. What it threw
  away cannot be found again. Letting the reader learn from digits cleaned in
  the same way does not make up for it.
- A cleaner always cleans. With little noise, 0.1, its output is further from
  the truth (0.13) than the noisy image was (0.10).

So clean images for people to look at, but do not expect a model to read better
because of it.

Run from the main folder: python -m projects.clean_digits
"""

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.autoencoder import Autoencoder
from mlscratch.knn import KNNClassifier
from mlscratch.pca import PCA
from mlscratch.preprocessing import train_test_split

NOISE = 0.4  # the pixels go from 0 to 1
SIZES = (2, 5, 8, 11, 15, 20, 30, 45)


def add_noise(X, seed, spread=NOISE):
    return X + np.random.default_rng(seed).normal(0, spread, X.shape)


def error(cleaned, X):
    """The typical error of a pixel."""
    return np.sqrt(np.mean((cleaned - X) ** 2))


def pca_cleaner(X):
    """PCA with the number of columns that cleans noisy training rows best."""
    noisy = add_noise(X, seed=1)
    models = [PCA(k).fit(X) for k in SIZES]
    best = min(models, key=lambda m: error(m.inverse_transform(m.transform(noisy)), X))
    return best.n_components, lambda rows: best.inverse_transform(best.transform(rows))


def draw(rows):
    """Images side by side, darker letters for higher values."""
    shades = " .:-=+*#%@"
    for line in range(8):
        print("    " + "    ".join("".join(shades[int(np.clip(v, 0, 1) * 9.99)] * 2 for v in row[8 * line : 8 * line + 8])
                                   for row in rows))


def main():
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X / 16, y)
    noisy = add_noise(X_test, seed=2)

    k, by_pca = pca_cleaner(X_train)
    options = dict(code=32, hidden=(128,), epochs=60)
    cleaners = [("clean digits", lambda _: X_test), ("noisy digits", lambda rows: rows), (f"PCA, {k} columns", by_pca),
                ("autoencoder that copies", Autoencoder(**options).fit(X_train).reconstruct),
                ("cleaner without hidden layers",
                 Autoencoder(code=32, hidden=(), epochs=60, noise=NOISE).fit(X_train).reconstruct),
                ("cleaner", Autoencoder(noise=NOISE, **options).fit(X_train).reconstruct)]

    reader = KNNClassifier(k=5).fit(X_train, y_train)
    noisy_train = add_noise(X_train, seed=4)
    print(f"{'':32}{'error':>9}   digits read right, by a reader that learned from")
    print(f"{'':32}{'per pixel':>9}{'clean digits':>16}{'digits like these':>20}")
    for name, clean in cleaners:
        rows = clean(noisy)
        used_to_it = KNNClassifier(k=5).fit(X_train if name == "clean digits" else clean(noisy_train), y_train)
        print(f"  {name:30}{error(rows, X_test):9.3f}{np.mean(reader.predict(rows) == y_test):16.1%}"
              f"{np.mean(used_to_it.predict(rows) == y_test):20.1%}")

    print(f"\nA {y_test[0]}: clean, with noise, cleaned by PCA, and by the cleaner")
    draw([X_test[0], noisy[0], by_pca(noisy)[0], cleaners[-1][1](noisy)[0]])

    print(f"\nError per pixel for other amounts of noise (the cleaner was trained on {NOISE})")
    shown = [cleaners[1], cleaners[2], cleaners[-1]]
    print("  noise" + "".join(f"{name:>17}" for name, _ in shown))
    for spread in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8):
        rows = add_noise(X_test, 3, spread)
        print(f"  {spread:5}" + "".join(f"{error(clean(rows), X_test):17.3f}" for _, clean in shown))


if __name__ == "__main__":
    main()
