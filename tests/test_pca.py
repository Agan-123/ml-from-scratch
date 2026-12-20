import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA as SkPCA

from mlscratch.pca import PCA


def test_matches_sklearn_apart_from_the_sign():
    X = load_iris().data
    ours, theirs = PCA(2).fit(X), SkPCA(2).fit(X)
    np.testing.assert_allclose(ours.explained_ratio_, theirs.explained_variance_ratio_)
    np.testing.assert_allclose(np.abs(ours.transform(X)), np.abs(theirs.transform(X)), atol=1e-8)


def test_keeping_every_component_loses_nothing():
    X = load_iris().data
    pca = PCA(4).fit(X)
    np.testing.assert_allclose(pca.inverse_transform(pca.transform(X)), X)


def test_too_many_components_are_refused():
    with pytest.raises(ValueError):
        PCA(3).fit([[1, 2], [3, 4], [5, 6]])
