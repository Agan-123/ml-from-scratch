"""Draw handwritten digits on a flat map in three ways: PCA, LDA and t-SNE.

Every digit is 64 pixels, so it is a point in 64 dimensions. Each method
squeezes 600 of them into 2, with a different aim:

    PCA    keep the directions with the most spread
    LDA    keep the directions that separate the labels best
    t-SNE  keep neighbours close, and let go of all other distances

LDA is the only one that sees labels. To be fair, it learns from the other
digits of the dataset, not from the 600 on the map.

The score of a map is how often the 5 nearest points on it name the right
digit. It is a score for these maps only: t-SNE has no formula for new
digits, so it cannot be used as a classifier in this way.

Run from the main folder: python -m projects.digit_map
"""

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.lda import LinearDiscriminantAnalysis
from mlscratch.pca import PCA
from mlscratch.tsne import TSNE

ROWS = 600


def neighbour_score(Z, y, k=5):
    """How often the k nearest other points agree on the right label, and the share per digit."""
    D = ((Z[:, None] - Z) ** 2).sum(axis=2)
    np.fill_diagonal(D, np.inf)  # a point may not vote for itself
    votes = np.eye(10)[y[D.argsort(axis=1)[:, :k]]].sum(axis=1)
    right = votes.argmax(axis=1) == y
    return right.mean(), np.array([right[y == digit].mean() for digit in range(10)])


def draw(Z, y, width=72, height=24):
    """The map in letters: each cell shows the digit that is most common there."""
    place = (Z - Z.min(axis=0)) / (Z.max(axis=0) - Z.min(axis=0))
    columns = np.minimum((place[:, 0] * width).astype(int), width - 1)
    rows = np.minimum((place[:, 1] * height).astype(int), height - 1)
    counts = np.zeros((height, width, 10), dtype=int)
    np.add.at(counts, (rows, columns, y), 1)
    for line in counts:
        print("  " + "".join(str(cell.argmax()) if cell.any() else " " for cell in line).rstrip())


def main():
    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(X))
    shown, others = order[:ROWS], order[ROWS:]
    # Pixels that are always empty say nothing, and LDA cannot handle them.
    used = X[others].std(axis=0) > 0
    lda = LinearDiscriminantAnalysis().fit(X[others][:, used], y[others])
    maps = {
        "PCA": PCA(2).fit(X[shown]).transform(X[shown]),
        "LDA": lda.transform(X[shown][:, used], 2),
        "t-SNE": TSNE(perplexity=30).fit_transform(X[shown]),
    }
    y = y[shown]

    for name, Z in maps.items():
        print(f"{name}:")
        draw(Z, y)
        print()

    print(f"How often the 5 nearest of {ROWS} digits name the right one:")
    print(f"  {'':12}{'all':>6}  " + "".join(f"{digit:>6}" for digit in range(10)))
    for name, Z in [*maps.items(), ("64 pixels", X[shown])]:
        score, per_digit = neighbour_score(Z, y)
        print(f"  {name:12}{score:6.1%}  " + "".join(f"{share:6.0%}" for share in per_digit))


if __name__ == "__main__":
    main()
