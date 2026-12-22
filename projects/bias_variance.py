"""Bias and variance: why a more flexible model is not always better.

The true curve is a sine wave. Every training set has the same 30 evenly
spaced x values, with fresh random noise added to the curve. (With random x
values, a set with a gap near an edge makes the wildest curves swing by
millions there, which hides everything else.) Polynomials of growing degree
are fitted with plain linear regression on polynomial columns.

A model's test error has three parts:

    bias ** 2  how far its average guess, over many training sets, is from
               the truth: too simple a model misses the shape every time
    variance   how much its guess changes from one training set to the next:
               too flexible a model chases the noise of each set
    noise      the randomness in the data itself, which no model can predict

Run from the main folder: python -m projects.bias_variance
"""

import numpy as np

from mlscratch.linear_regression import LinearRegression
from mlscratch.metrics import mean_squared_error
from mlscratch.preprocessing import PolynomialFeatures
from mlscratch.ridge import Ridge

NOISE = 0.3  # spread of the noise, so the noise part of the error is 0.09
DEGREES = (1, 3, 5, 9, 12, 15)
TRAINING_SETS = 200


def truth(x):
    return np.sin(np.pi * x)


def training_set(rng, n=30):
    x = np.linspace(-1, 1, n)
    return x, truth(x) + rng.normal(0, NOISE, n)


def fit(degree, x, y, alpha=None):
    poly = PolynomialFeatures(degree).fit(x[:, None])
    model = LinearRegression() if alpha is None else Ridge(alpha)
    model.fit(poly.transform(x[:, None]), y)
    return lambda new_x: model.predict(poly.transform(new_x[:, None]))


def main():
    rng = np.random.default_rng(0)
    x, y = training_set(rng)
    x_test = rng.uniform(-1, 1, 5000)
    y_test = truth(x_test) + rng.normal(0, NOISE, 5000)

    print("One training set of 30 points; mean squared error:")
    print(f"{'degree':>6} {'train':>8} {'test':>8}")
    for degree in DEGREES:
        predict = fit(degree, x, y)
        train = mean_squared_error(y, predict(x))
        test = mean_squared_error(y_test, predict(x_test))
        print(f"{degree:6} {train:8.3f} {test:8.3f}")

    # Fit every degree on many fresh training sets and compare the guesses
    # at the same points.
    grid = np.linspace(-0.95, 0.95, 200)
    sets = [training_set(rng) for _ in range(TRAINING_SETS)]
    print(f"\nThe same, over {TRAINING_SETS} training sets, split into its parts:")
    print(f"{'degree':>6} {'bias^2':>8} {'variance':>9} {'+ noise':>8}")
    for degree in DEGREES:
        guesses = np.array([fit(degree, sx, sy)(grid) for sx, sy in sets])
        bias2 = np.mean((guesses.mean(axis=0) - truth(grid)) ** 2)
        variance = np.mean(guesses.var(axis=0))
        print(f"{degree:6} {bias2:8.3f} {variance:9.3f} {bias2 + variance + NOISE**2:8.3f}")

    print("\nDegree 15 with a ridge penalty, which keeps the weights small:")
    print(f"{'alpha':>6} {'bias^2':>8} {'variance':>9} {'+ noise':>8}")
    for alpha in (1e-6, 1e-3, 1e-1):
        guesses = np.array([fit(15, sx, sy, alpha)(grid) for sx, sy in sets])
        bias2 = np.mean((guesses.mean(axis=0) - truth(grid)) ** 2)
        variance = np.mean(guesses.var(axis=0))
        print(f"{alpha:6g} {bias2:8.3f} {variance:9.3f} {bias2 + variance + NOISE**2:8.3f}")


if __name__ == "__main__":
    main()
