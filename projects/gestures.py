"""Gestures: does it help to let time stretch?

Made-up gestures, as one curve each, for example from a sensor in a watch. Four kinds: a wave,
one bump, two bumps, and a step up. Everybody makes them a bit faster in one part and slower in
another, and the sensor is noisy. A new gesture gets the name of the most similar known one.
Similar can mean point by point, or with dynamic time warping, which lets points wait for their
partners. The window says how far apart in time partners may be.

What came out:

- If everybody moves evenly, point by point is perfect, and stretching time only adds a few
  mistakes: with any window 97.8 % are right.
- If people are uneven, stretching helps: 73.9 % become 85.0 % with a window of 8 points, and
  63.9 % become 75.3 % if they are very uneven. It does not repair everything, because there
  are only 5 known gestures of each kind, and a lot of noise.
- If time is the message, stretching destroys it. A short and a long press have the same shape,
  and point by point names 93.9 % of them right. With any window it is only 81.7 %.

So ask first if slow and fast mean the same thing. If they do, stretch time. If not, don't, or
keep the window small.

Run from the main folder: python -m projects.gestures
"""

import numpy as np

from mlscratch.time_warping import time_warping

POINTS = 30
KINDS = {
    "one wave": lambda t: np.sin(2 * np.pi * t),
    "one bump": lambda t: 2 * np.exp(-((t - 0.5) / 0.12) ** 2) - 0.5,
    "two bumps": lambda t: 2 * np.exp(-((t - 0.3) / 0.1) ** 2) + 2 * np.exp(-((t - 0.7) / 0.1) ** 2) - 0.8,
    "step up": lambda t: np.tanh((t - 0.5) * 12),
}


def uneven_time(uneven, rng):
    """Time from 0 to 1 that runs faster in some parts and slower in others."""
    speed = np.exp(uneven * np.repeat(rng.normal(size=5), POINTS // 5))
    time = np.cumsum(speed)
    return (time - time[0]) / (time[-1] - time[0])


def make_gestures(n_each, uneven, noise, rng):
    X, y = [], []
    for label, shape in enumerate(KINDS.values()):
        for _ in range(n_each):
            X.append(shape(uneven_time(uneven, rng)) + noise * rng.normal(size=POINTS))
            y.append(label)
    return np.array(X), np.array(y)


def name_right(X_train, y_train, X_test, y_test, window):
    """Give every new gesture the name of the most similar known one. How many are right?"""
    guesses = [y_train[np.argmin([time_warping(new, known, window)[0] for known in X_train])] for new in X_test]
    return np.mean(np.array(guesses) == y_test)


def compare(make, windows, runs):
    scores = []
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        train, test = make(5, rng), make(15, rng)
        scores.append([name_right(*train, *test, window) for window in windows])
    return np.mean(scores, axis=0)


def hold(n_each, rng):
    """Two gestures of the same shape: a short press, and a long one."""
    X, y = [], []
    for label, width in enumerate((6, 15)):
        for _ in range(n_each):
            start = rng.integers(3, POINTS - width - 3)
            curve = np.zeros(POINTS)
            curve[start : start + width + rng.integers(-2, 3)] = 1
            X.append(curve + 0.1 * rng.normal(size=POINTS))
            y.append(label)
    return np.array(X), np.array(y)


def main():
    windows = (0, 3, 8, POINTS)
    print(f"{len(KINDS)} kinds of made-up gestures, 5 known ones of each kind, mean of 6 runs")
    print("How many new ones get the right name, by how far partners may be apart in time\n")
    print(f"{'':28}" + "".join(f"{w:>8}" for w in windows[:-1]) + f"{'any':>8}")
    for uneven in (0.0, 0.7, 1.4):
        scores = compare(lambda n, rng: make_gestures(n, uneven, 0.5, rng), windows, 6)
        print(f"{f'unevenness {uneven}':28}" + "".join(f"{s:8.1%}" for s in scores))
    scores = compare(hold, windows, 6)
    print(f"{'short or long press':28}" + "".join(f"{s:8.1%}" for s in scores))


if __name__ == "__main__":
    main()
