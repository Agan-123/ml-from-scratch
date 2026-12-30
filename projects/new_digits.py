"""New digits: can a network read digits that another network made up?

A variational autoencoder learns from 1348 real digits, and then draws as many new ones from
random codes. Are they any good? A second network, the reader, was trained on the same real
digits, and says which digit it sees and how sure it is. For comparison there are digits from
a plain autoencoder, with random codes that have the same mean and spread as its real codes,
from mixing two real digits, and from drawing every pixel by itself, which gives only noise.

Four questions about every source:

    Is the reader sure? The share it reads with a certainty above 90 %.
    Are all ten digits there? The shares of the rarest and the most common one.
    Do they look like real ones? The distance to the nearest training digit.
    Can they teach? The reader names them, and a new network, the pupil, learns from them
    and nothing else. Then it has to read real digits.

What came out:

- Making up digits is harder than it looks. The reader is sure of 89.0 % of the real digits
  that it has not seen, and of less than half from any made-up source. Nothing tells a random
  code that it must be one digit or another, so it can also land between two.
- The spread of the variational autoencoder is a trade. With 0.1 it cares little about where
  the codes lie: 27.6 % of its digits are read as the same one, and they lie further from real
  digits than the noise does (2.60 against 2.16). With 0.4 the ten digits come up more evenly
  and lie close to real ones (1.29), but the reader is sure of only 34.9 %.
- It does not beat the plain autoencoder on every question. With 8 numbers per code, a bell
  curve around the codes of the plain one is already a fair guess.
- A good pupil proves nothing about the drawings. The pupil that learned from noise reads
  95.5 % of the real digits, more than any pupil of the autoencoders. What it learns from is
  not the pictures but the reader's answers, and those can be useful for strange pictures
  too. So a good score can measure something else than you think.

Run from the main folder: python -m projects.new_digits
"""

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.autoencoder import Autoencoder
from mlscratch.metrics import accuracy
from mlscratch.neural_network import MLPClassifier
from mlscratch.preprocessing import train_test_split
from mlscratch.variational_autoencoder import VariationalAutoencoder

SEEDS = range(3)
SPREADS = (0.1, 0.2, 0.4)
INK = " .:-=+*#%@"


def make_sources(X_train, X_test, seed):
    """Real digits, and several ways to make some up."""
    n = len(X_train)
    rng = np.random.default_rng(seed)
    variational = {}
    for spread in SPREADS:
        model = VariationalAutoencoder(code=8, hidden=(64,), epochs=100, spread=spread, seed=seed).fit(X_train)
        variational[f"variational, spread {spread}"] = np.clip(model.sample(n, seed), 0, 1)
    plain = Autoencoder(code=8, hidden=(64,), epochs=100, seed=seed).fit(X_train)
    codes = plain.transform(X_train)
    wide = rng.normal(size=(n, 8)) * codes.std(axis=0) + codes.mean(axis=0)
    return {
        "real, not seen before": X_test,
        **variational,
        "plain autoencoder": np.clip(plain.inverse_transform(wide), 0, 1),
        "mean of two real digits": (X_train[rng.permutation(n)] + X_train[rng.permutation(n)]) / 2,
        "every pixel by itself": np.column_stack([rng.choice(column, n) for column in X_train.T]),
    }


def to_nearest(X, others):
    squares = np.sum(X**2, axis=1)[:, None] + np.sum(others**2, axis=1) - 2 * X @ others.T
    return np.sqrt(np.maximum(squares, 0).min(axis=1))


def draw(rows):
    """Print a few digits next to each other."""
    for line in range(8):
        print("  " + "   ".join("".join(INK[int(v * 9.99)] * 2 for v in row[8 * line : 8 * line + 8]) for row in rows))


def main():
    X, y = load_digits(return_X_y=True)
    X = X / 16
    results = {}
    for seed in SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(X, y, seed=seed)
        reader = MLPClassifier(hidden=(64,), epochs=60, seed=seed).fit(X_train, y_train)
        for name, digits in make_sources(X_train, X_test, seed).items():
            if seed == 0 and name in (f"variational, spread {SPREADS[-1]}", "plain autoencoder"):
                print(f"The first 6 digits from: {name}")
                draw(digits[:6])
            chances = reader.predict_proba(digits)
            read = reader.classes_[chances.argmax(axis=1)]
            counts = np.bincount(read, minlength=10) / len(read)
            if name.startswith("real"):
                taught = accuracy(y_test, reader.predict(X_test))  # by the real training digits
            else:
                # Let the reader name the digits, and teach a new network with nothing else.
                pupil = MLPClassifier(hidden=(64,), epochs=60, seed=seed + 100).fit(digits, read)
                taught = accuracy(y_test, pupil.predict(X_test))
            results.setdefault(name, []).append(
                [np.mean(chances.max(axis=1) > 0.9), counts.min(), counts.max(),
                 np.mean(to_nearest(digits, X_train)), taught])
    print(f"\n{'source of the digits':26}{'read with 90 %':>15}{'rarest':>8}{'most common':>13}"
          f"{'to the nearest':>16}{'a pupil reads':>15}")
    print(f"{'':26}{'certainty':>15}{'digit':>8}{'digit':>13}{'training digit':>16}{'real digits':>15}")
    for name, rows in results.items():
        sure, least, most, distance, taught = np.mean(rows, axis=0)
        print(f"{name:26}{sure:15.1%}{least:8.1%}{most:13.1%}{distance:16.2f}{taught:15.1%}")


if __name__ == "__main__":
    main()
