"""City and village: finding odd points when some areas are crowded and others are empty.

On a made-up map, 500 places stand close together in a city, and 500 stand far apart in a
village. 20 odd ones hide among them. 10 are far out in the country. The other 10 are just
outside the city. Their neighbours are about as far away as neighbours in the village, but
for a place next to a city that is strange. Four ways to score how odd each place is:

    distance to neighbours  how far is the 20th nearest place?
    isolation forest        how few random cuts leave the place alone?
    local outlier factor    how much lonelier is it than its own neighbours?
    two bell curves         how many spreads away from the closer of two fitted curves?

What came out:

- The distance finds the far ones, and none of those near the city. In their place it
  accuses 10 honest villagers per map. One limit cannot suit both areas.
- The isolation forest has a milder form of the same problem: it finds 2.8 of the 10 near
  the city, and accuses 7.4 villagers.
- The local outlier factor finds nearly all of both kinds, because it asks what is normal
  around here. So do the two bell curves, but they were told that there are two groups, and
  that these are shaped like bells. On a real map nobody tells you that.
- The k of the local outlier factor is not hard to choose here: anything from 10 to 200 is
  fine. With k = 3 the score is mostly luck, and average precision falls to 0.70.

In projects/sensors.py the plain distance found everything, because there both groups are
equally crowded. Which way is best depends on what your data looks like.

Run from the main folder: python -m projects.city_village
"""

import numpy as np

from mlscratch.gaussian_mixture import GaussianMixture
from mlscratch.isolation_forest import IsolationForest
from mlscratch.local_outlier_factor import LocalOutlierFactor
from mlscratch.metrics import average_precision

CITY, VILLAGE = np.array([0.0, 0.0]), np.array([20.0, 0.0])
CITY_SPREAD, VILLAGE_SPREAD = 0.3, 3.0
N_EACH, N_ODD = 500, 10
K = 20


def around(centre, distance, rng):
    """Points at given distances from a centre, each in a random direction."""
    angle = rng.uniform(0, 2 * np.pi, len(distance))
    return centre + distance[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])


def make_map(seed):
    """Returns the places and the kind of each one."""
    rng = np.random.default_rng(seed)
    X = np.vstack([
        CITY + rng.normal(size=(N_EACH, 2)) * CITY_SPREAD,
        VILLAGE + rng.normal(size=(N_EACH, 2)) * VILLAGE_SPREAD,
        # 6 to 10 spreads away from the city is only 1.8 to 3 units: nothing in the village.
        around(CITY, rng.uniform(6, 10, N_ODD) * CITY_SPREAD, rng),
        around(VILLAGE, rng.uniform(6, 10, N_ODD) * VILLAGE_SPREAD, rng),
    ])
    return X, np.repeat(["city", "village", "near the city", "far out"], [N_EACH, N_EACH, N_ODD, N_ODD])


def neighbour_distance(X):
    distance = np.sqrt(((X[:, None] - X) ** 2).sum(axis=2))
    return np.partition(distance, K, axis=1)[:, K]  # number 0 is the point itself


def spreads_away(X):
    """Fit two bell curves. How many spreads is each point away from the closer one?"""
    model = GaussianMixture(2).fit(X)
    away = [np.sum((X - mean) @ np.linalg.inv(cov) * (X - mean), axis=1)
            for mean, cov in zip(model.means_, model.covariances_)]
    return np.sqrt(np.min(away, axis=0))


METHODS = {
    "distance to neighbours": neighbour_distance,
    "isolation forest": lambda X: IsolationForest(n_trees=200).fit(X).score(X),
    "local outlier factor": lambda X: LocalOutlierFactor(K).fit(X).scores_,
    "two bell curves": spreads_away,
}


def main():
    seeds = range(10)
    print(f"{N_EACH} places in a city, {N_EACH} in a village, {N_ODD} odd ones near the city and {N_ODD} far out")
    print(f"Made-up maps, mean of {len(seeds)}. Of the {2 * N_ODD} highest scores, how many are of each kind?\n")
    results = {name: [] for name in METHODS}
    for seed in seeds:
        X, kinds = make_map(seed)
        odd = np.isin(kinds, ["near the city", "far out"])
        for name, method in METHODS.items():
            scores = method(X)
            top = kinds[np.argsort(-scores)[: 2 * N_ODD]]
            results[name].append([average_precision(odd, scores),
                                  *(np.sum(top == kind) for kind in ("near the city", "far out", "city", "village"))])
    print(f"{'':24}{'avg precision':>14}{'near the city':>15}{'far out':>9}{'false: city':>13}{'false: village':>16}")
    for name, rows in results.items():
        precision, near, far, city, village = np.mean(rows, axis=0)
        print(f"{name:24}{precision:14.2f}{near:15.1f}{far:9.1f}{city:13.1f}{village:16.1f}")

    print("\nThe local outlier factor needs a k. Average precision:")
    for k in (3, 5, 10, 20, 50, 200):
        scores = []
        for seed in seeds:
            X, kinds = make_map(seed)
            scores.append(average_precision(np.isin(kinds, ["near the city", "far out"]),
                                            LocalOutlierFactor(k).fit(X).scores_))
        print(f"  k = {k:<4}{np.mean(scores):6.2f}")


if __name__ == "__main__":
    main()
