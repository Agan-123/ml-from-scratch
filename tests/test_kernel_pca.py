import numpy as np
import pytest
from sklearn.datasets import load_wine, make_circles, make_moons
from sklearn.decomposition import KernelPCA as SkKernelPCA

from mlscratch.kernel_pca import KernelPCA
from mlscratch.pca import PCA
from mlscratch.preprocessing import StandardScaler


def same_up_to_sign(ours, theirs, atol=1e-8):
    signs = np.sign((ours * theirs).sum(axis=0))
    np.testing.assert_allclose(ours * signs, theirs, atol=atol)


@pytest.fixture(scope="module")
def wine():
    X = StandardScaler().fit_transform(load_wine().data)
    return X[::2], X[1::2]


def test_matches_sklearn_on_old_and_new_rows(wine):
    train, new = wine
    ours = KernelPCA(4, gamma=0.05).fit(train)
    theirs = SkKernelPCA(4, kernel="rbf", gamma=0.05, eigen_solver="dense").fit(train)
    same_up_to_sign(ours.transform(train), theirs.transform(train))
    same_up_to_sign(ours.transform(new), theirs.transform(new))


def test_linear_kernel_is_plain_pca(wine):
    train, new = wine
    ours, plain = KernelPCA(3, kernel="linear").fit(train), PCA(3).fit(train)
    same_up_to_sign(ours.transform(new), plain.transform(new))
    np.testing.assert_allclose(ours.explained_ratio_, plain.explained_ratio_)


def best_cut(column, y):
    """The accuracy of the best single yes/no question about one column."""
    y = y[column.argsort()]
    ones_left = np.concatenate([[0], y.cumsum()])
    zeros_left = np.arange(len(y) + 1) - ones_left
    right = zeros_left + y.sum() - ones_left
    return max(right.max(), len(y) - right.min()) / len(y)


@pytest.mark.parametrize("make, gamma", [(lambda: make_circles(200, factor=0.3, noise=0.05, random_state=0), 2),
                                         (lambda: make_moons(200, noise=0.05, random_state=0), 15)])
def test_one_column_tells_bent_shapes_apart(make, gamma):
    X, y = make()
    assert best_cut(KernelPCA(1, gamma=gamma).fit_transform(X)[:, 0], y) > 0.98
    assert best_cut(PCA(1).fit(X).transform(X)[:, 0], y) < 0.9


def test_new_columns_have_mean_0_and_do_not_overlap(wine):
    Z = KernelPCA(5).fit_transform(wine[0])
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-10)
    # The squared lengths are the eigenvalues, and all products between columns are 0.
    model = KernelPCA(5).fit(wine[0])
    np.testing.assert_allclose(Z.T @ Z, np.diag(model.values_), atol=1e-8)


def test_a_direction_without_spread_gives_zeros():
    X = np.outer(np.arange(6.0), [1, 2])  # all rows on one line
    Z = KernelPCA(3, kernel="linear").fit_transform(X)
    assert np.ptp(Z[:, 0]) > 1
    np.testing.assert_array_equal(Z[:, 1:], 0)


@pytest.mark.parametrize("options", [{"kernel": "cubic"}, {"gamma": 0}])
def test_bad_options_are_refused(options):
    with pytest.raises(ValueError):
        KernelPCA(**options)


def test_too_many_components_are_refused():
    with pytest.raises(ValueError):
        KernelPCA(3).fit([[1], [2], [3]])
