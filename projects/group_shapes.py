"""Seven ways to find groups, on shapes that suit some of them and break others.

Every method has its own idea of what a group is:

    k-means        the points nearest to one centre
    mixture        a bell curve, which may be stretched and tilted
    joining        points that keep getting joined to the closest group. "Ward"
                   keeps groups compact, "single" follows chains of near points
    spectral       points with many lines between them, in a graph that joins every
                   point to its nearest neighbours
    mean shift     the points that climb to the same crowded peak
    DBSCAN         a crowded area with emptier space around it

None of these is right or wrong. A method works when its idea fits the data.
So here all of them get five kinds of made-up data, where the true groups are
known. The score is the adjusted Rand index: 1 for the true groups, and about
0 for groups made at random.

The first five rows of the table are told the true number of groups. Mean
shift and DBSCAN are not, but they need a distance instead. They get the same
one for every kind of data. On real data nobody could tell you the best one,
so a second table shows what other distances would have given. A third table
does the same for the number of neighbours of spectral clustering.

What came out:

- k-means, the mixture and both ways of joining fail completely on at least one
  shape, although they are told the number of groups.
- The mixture is the best choice as long as the groups are bell curves, however
  stretched or uneven.
- For curved groups, follow chains or neighbours. Single linkage gets moons and
  rings fully right, but one thin bridge of points is enough to join two groups,
  so it is poor at everything else.
- Spectral clustering is the all-rounder: 0.84 or more on four of the five shapes.
  Only the stretched groups beat it (0.33). They lie side by side, so many
  neighbours of a point belong to the next group.
- It needs a sensible number of neighbours. With 3 the graph falls into pieces,
  and with 40 the lines jump from one ring to the other: 1.00 becomes 0.00.
- DBSCAN is never the best on bell curves, but the only one that is never lost,
  if its distance is about right.

Run from the main folder: python -m projects.group_shapes
"""

import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons

from mlscratch.agglomerative import AgglomerativeClustering
from mlscratch.dbscan import DBSCAN
from mlscratch.gaussian_mixture import GaussianMixture
from mlscratch.kmeans import KMeans
from mlscratch.mean_shift import MeanShift
from mlscratch.metrics import adjusted_rand_index
from mlscratch.preprocessing import StandardScaler
from mlscratch.spectral import SpectralClustering

POINTS = 300
SEEDS = range(5)


def make_data(kind, seed):
    if kind == "round":
        return make_blobs(POINTS, centers=[[0, 0], [6, 0], [3, 5]], cluster_std=0.9, random_state=seed)
    if kind == "stretched":
        X, y = make_blobs(POINTS, centers=[[0, 0], [0, 4], [0, 8]], cluster_std=0.7, random_state=seed)
        return X * [6, 1] @ np.array([[0.9, 0.3], [-0.3, 0.9]]), y
    if kind == "uneven":  # one large thin cloud between two small dense ones
        return make_blobs([200, 50, 50], centers=[[0, 0], [6, 0], [-6, 0]],
                          cluster_std=[1.7, 0.3, 0.3], random_state=seed)
    if kind == "moons":
        return make_moons(POINTS, noise=0.06, random_state=seed)
    return make_circles(POINTS, noise=0.05, factor=0.4, random_state=seed)


KINDS = ("round", "stretched", "uneven", "moons", "rings")

METHODS = {
    "k-means": lambda X, k: KMeans(k=k).fit(X).labels_,
    "mixture": lambda X, k: GaussianMixture(k=k).fit(X).predict(X),
    "joining, ward": lambda X, k: AgglomerativeClustering(k=k, linkage="ward").fit(X).labels_,
    "joining, single": lambda X, k: AgglomerativeClustering(k=k, linkage="single").fit(X).labels_,
    "spectral": lambda X, k: SpectralClustering(k=k, neighbours=10).fit(X).labels_,
    "mean shift": lambda X, k: MeanShift(bandwidth=0.5).fit(X).labels_,
    "DBSCAN": lambda X, k: DBSCAN(eps=0.25, min_samples=5).fit(X).labels_,
}


def main():
    print(f"Adjusted Rand index, mean of {len(SEEDS)} made-up data sets of {POINTS} points:")
    print_scores(METHODS)
    print("\nThe same, for other distances:")
    print_scores({
        f"{name} {size}": lambda X, k, make=make, size=size: make(size).fit(X).labels_
        for name, make, sizes in [("mean shift", lambda size: MeanShift(bandwidth=size), (0.3, 0.5, 0.8, 1.1)),
                                  ("DBSCAN", lambda size: DBSCAN(eps=size, min_samples=5), (0.15, 0.25, 0.35, 0.5))]
        for size in sizes
    })
    print("\nThe same, for other numbers of neighbours:")
    print_scores({
        f"spectral {n}": lambda X, k, n=n: SpectralClustering(k=k, neighbours=n).fit(X).labels_
        for n in (3, 5, 10, 20, 40)
    })


def print_scores(methods):
    print(f"{'':17}" + "".join(f"{kind:>11}" for kind in KINDS) + f"{'worst':>9}")
    for name, find in methods.items():
        means = []
        for kind in KINDS:
            scores = []
            for seed in SEEDS:
                X, y = make_data(kind, seed)
                labels = find(StandardScaler().fit_transform(X), len(np.unique(y)))
                scores.append(adjusted_rand_index(y, labels))
            means.append(round(np.mean(scores), 2) + 0.0)  # + 0.0 turns -0.0 into 0.0
        print(f"{name:17}" + "".join(f"{m:11.2f}" for m in means) + f"{min(means):9.2f}")


if __name__ == "__main__":
    main()
