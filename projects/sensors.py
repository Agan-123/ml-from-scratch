"""Finding odd readings among made-up sensor data, without labels.

A made-up machine has three sensors: temperature, vibration and current. It is
either idle or running, and each mode has its own normal values. Among 2000
normal readings hide 20 odd ones of two kinds:

    spike   one sensor shows a value far outside anything normal
    clash   every value is normal for one of the modes, but they do not belong
            together, such as a hot machine that does not vibrate

Three ways to give each reading a score for how odd it is:

    furthest from the mean  the largest distance from a column's mean, in
                            standard deviations. Looks at one column at a time.
    isolation forest        how few random cuts it takes to isolate the reading
    nearest neighbours      the distance to the 10th nearest other reading

The labels are used only at the end, to check the scores. Only 1 % of the
readings are odd, so average precision says more here than AUC: the forest's
AUC looks almost perfect, although it misses about a quarter of the odd ones.

Looking at one column at a time can never find a clash, because each of its
values is normal. The forest finds most of them, because a few cuts on
different columns box them in. Distances use all the columns at once and find
everything here, but they compare every pair of readings, which gets slow for
large data, while the forest needs only small samples.

Run from the main folder: python -m projects.sensors
"""

import numpy as np

from mlscratch.isolation_forest import IsolationForest
from mlscratch.metrics import average_precision, roc_auc
from mlscratch.preprocessing import StandardScaler

IDLE = np.array([30.0, 1.0, 2.0])  # temperature, vibration, current
RUNNING = np.array([70.0, 5.0, 10.0])
SPREAD = np.array([3.0, 0.3, 0.6])
N_NORMAL, N_EACH_KIND = 2000, 10


def make_readings(seed):
    """Returns the readings and the kind of each one."""
    rng = np.random.default_rng(seed)
    total = N_NORMAL + 2 * N_EACH_KIND
    kinds = np.repeat(["normal", "spike", "clash"], [N_NORMAL, N_EACH_KIND, N_EACH_KIND])
    running = np.repeat(rng.random(total)[:, None] < 0.5, 3, axis=1)
    rows = np.arange(total)
    sensor = rng.integers(3, size=total)
    clash = kinds == "clash"
    running[rows[clash], sensor[clash]] ^= True  # one sensor reports the other mode
    X = np.where(running, RUNNING, IDLE) + rng.normal(size=(total, 3)) * SPREAD
    spike = kinds == "spike"
    # The two modes are about 13 spreads apart, so a spike goes 15 to 25 beyond.
    X[rows[spike], sensor[spike]] += (rng.uniform(15, 25, total) * SPREAD[sensor])[spike]
    return X, kinds


def furthest_from_mean(X):
    return np.abs(X).max(axis=1)


def forest(X):
    return IsolationForest(n_trees=200).fit(X).score(X)


def neighbour_distance(X, k=10):
    distance = np.sqrt(((X[:, None, :] - X) ** 2).sum(axis=2))
    return np.partition(distance, k, axis=1)[:, k]  # number 0 is the reading itself


METHODS = {
    "furthest from the mean": furthest_from_mean,
    "isolation forest": forest,
    "nearest neighbours": neighbour_distance,
}


def main():
    n_odd, seeds = 2 * N_EACH_KIND, range(5)
    print(f"{N_NORMAL} normal and {n_odd} odd made-up readings, mean of {len(seeds)} data sets")
    print(f"Found: how many of each kind are among the {n_odd} highest scores\n")
    results = {name: [] for name in METHODS}
    for seed in seeds:
        X, kinds = make_readings(seed)
        X = StandardScaler().fit_transform(X)
        odd = kinds != "normal"
        for name, method in METHODS.items():
            scores = method(X)
            top = kinds[np.argsort(-scores)[:n_odd]]
            results[name].append([average_precision(odd, scores), roc_auc(odd, scores),
                                  np.sum(top == "spike"), np.sum(top == "clash")])
    print(f"{'':24}{'avg precision':>14}{'AUC':>8}{'spikes found':>14}{'clashes found':>15}")
    for name, rows in results.items():
        precision, auc, spikes, clashes = np.mean(rows, axis=0)
        print(f"{name:24}{precision:14.3f}{auc:8.3f}{spikes:8.1f} / {N_EACH_KIND}{clashes:10.1f} / {N_EACH_KIND}")


if __name__ == "__main__":
    main()
