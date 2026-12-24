"""Choosing the number of groups: the elbow and the silhouette score.

K-means needs to be told k, the number of groups. With no labels, two common
ways to choose it are:

    elbow       inertia, the sum of squared distances to the nearest centre,
                always falls as k grows: more centres are always closer. But
                it falls steeply while k splits real groups apart, and slowly
                once it only cuts real groups into pieces. The k where the
                fall flattens, the elbow, is the guess. Here the elbow is the
                k where the fall slows down the most.
    silhouette  how much closer points are to their own group than to the
                nearest other group (see metrics.silhouette_score). It is
                highest when the groups are both tight and well apart.

Both are tried on made-up data where the true answer is known: once with
groups that are clearly apart, and once with two pairs of groups that overlap.
On the second, neither finds the true number; both see fewer groups than
there are, because groups that overlap this much look like one. Neither
method replaces looking at the data and knowing what a group should mean.

Run from the main folder: python -m projects.number_of_groups
"""

import numpy as np
from sklearn.datasets import make_blobs

from mlscratch.kmeans import KMeans
from mlscratch.metrics import silhouette_score

KS = range(2, 10)


def elbow(inertias):
    """The k where the fall in inertia slows down the most."""
    falls = -np.diff(inertias)  # falls[i]: from KS[i] to KS[i + 1]
    slowdown = falls[:-1] - falls[1:]
    return KS[int(np.argmax(slowdown)) + 1]


def same_groups(a, b):
    """The share of point pairs that both groupings put together or apart."""
    return np.mean((a[:, None] == a) == (b[:, None] == b))


def compare(title, X, true_k):
    print(f"{title} ({len(X)} made-up points, really {true_k} groups)")
    inertias, silhouettes = [], []
    for k in KS:
        model = KMeans(k=k).fit(X)
        inertias.append(model.inertia_)
        silhouettes.append(silhouette_score(X, model.labels_))
    print(f"  {'k':>3} {'inertia':>9} {'silhouette':>11}")
    for k, inertia, sil in zip(KS, inertias, silhouettes):
        print(f"  {k:3} {inertia:9.0f} {sil:11.3f}")
    print(f"  elbow picks {elbow(inertias)}, silhouette picks {KS[int(np.argmax(silhouettes))]}\n")


def main():
    centres = [[0, 0], [8, 0], [0, 8], [8, 8], [16, 4]]
    X, _ = make_blobs(500, centers=centres, cluster_std=1.0, random_state=0)
    compare("Groups clearly apart", X, len(centres))

    # Two pairs of centres only 2.5 apart: each pair looks almost like one group.
    centres = [[0, 0], [2.5, 0], [10, 0], [12.5, 0], [6, 9], [6, 16]]
    X, true = make_blobs(600, centers=centres, cluster_std=1.0, random_state=0)
    compare("Two pairs of groups overlap", X, len(centres))
    pairs_merged = np.array([0, 0, 1, 1, 2, 3])[true]
    four = KMeans(k=4).fit(X).labels_
    six = KMeans(k=6).fit(X).labels_
    print("With 4 groups, k-means puts each overlapping pair together: "
          f"{same_groups(four, pairs_merged):.1%} of point pairs agree.")
    print(f"Told 6, it does find the true groups: {same_groups(six, true):.1%} agree.")


if __name__ == "__main__":
    main()
