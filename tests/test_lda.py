import numpy as np
import pytest
from sklearn.datasets import load_iris, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SkLDA

from mlscratch.knn import KNNClassifier
from mlscratch.lda import LinearDiscriminantAnalysis
from mlscratch.metrics import accuracy
from mlscratch.pca import PCA
from mlscratch.preprocessing import StandardScaler, train_test_split


@pytest.mark.parametrize("load", [load_iris, load_wine])
def test_probabilities_match_sklearn(load):
    X, y = load(return_X_y=True)
    ours = LinearDiscriminantAnalysis().fit(X, y)
    theirs = SkLDA(solver="lsqr").fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X), atol=1e-8)
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))


def test_projection_matches_sklearn_up_to_sign():
    X, y = load_wine(return_X_y=True)
    ours = LinearDiscriminantAnalysis().fit(X, y)
    theirs = SkLDA(solver="eigen").fit(X, y)
    a = ours.transform(X)
    b = theirs.transform(X)[:, :2]
    assert a.shape == (178, 2)  # 3 classes give 2 directions
    # sklearn does not subtract the mean first, and a direction may point the other way.
    np.testing.assert_allclose(np.abs(a - a.mean(axis=0)), np.abs(b - b.mean(axis=0)), atol=1e-8)
    np.testing.assert_allclose(ours.explained_ratio_, theirs.explained_variance_ratio_[:2])


def test_spread_inside_the_classes_is_one_along_each_direction():
    X, y = load_iris(return_X_y=True)
    model = LinearDiscriminantAnalysis().fit(X, y)
    projected = model.transform(X)
    centred = projected - np.array([projected[y == c].mean(axis=0) for c in range(3)])[y]
    np.testing.assert_allclose(centred.T @ centred / len(X), np.eye(2), atol=1e-10)


def test_two_lda_directions_keep_the_classes_apart_better_than_two_pca_directions():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    scores = {}
    for name, model in [("lda", LinearDiscriminantAnalysis().fit(X_train, y_train)), ("pca", PCA(2).fit(X_train))]:
        knn = KNNClassifier(k=5).fit(model.transform(X_train), y_train)
        scores[name] = accuracy(y_test, knn.predict(model.transform(X_test)))
    assert scores["lda"] == 1
    assert scores["lda"] > scores["pca"]
