"""Read handwritten digits (8x8 pixels), and see how few numbers are enough.

Run from the main folder: python -m projects.digits
"""

import numpy as np
from sklearn.datasets import load_digits

from mlscratch.knn import KNNClassifier
from mlscratch.metrics import accuracy, confusion_matrix
from mlscratch.pca import PCA
from mlscratch.preprocessing import train_test_split


def main():
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    print(f"{len(X_train)} digits to learn from, {len(X_test)} to test on\n")

    print("numbers per digit   detail kept   accuracy")
    for n in (2, 5, 10, 20, 40):
        pca = PCA(n).fit(X_train)
        model = KNNClassifier(k=3).fit(pca.transform(X_train), y_train)
        score = accuracy(y_test, model.predict(pca.transform(X_test)))
        print(f"{n:17}   {pca.explained_ratio_.sum():11.1%}   {score:8.1%}")

    guess = KNNClassifier(k=3).fit(X_train, y_train).predict(X_test)
    print(f"{'64 (all pixels)':>17}   {1:11.1%}   {accuracy(y_test, guess):8.1%}")

    mistakes = confusion_matrix(y_test, guess)
    np.fill_diagonal(mistakes, 0)
    print("\nMistakes with all pixels:")
    for true, seen in np.argwhere(mistakes):
        print(f"  {true} read as {seen}: {mistakes[true, seen]} time(s)")


if __name__ == "__main__":
    main()
