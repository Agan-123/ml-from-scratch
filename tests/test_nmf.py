import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.decomposition import NMF as SklearnNMF

from mlscratch.nmf import NMF
from mlscratch.pca import PCA


@pytest.fixture(scope="module")
def digits():
    return load_digits().data[:500]


@pytest.fixture(scope="module")
def fitted(digits):
    model = NMF(parts=16)
    return model, model.fit_transform(digits)


def test_same_steps_as_sklearn(digits):
    ours = NMF(parts=5, steps=20)
    W0, H0 = ours._start(digits, 500), ours._start(digits, 64).T
    theirs = SklearnNMF(5, solver="mu", init="custom", max_iter=20, tol=0)
    W = theirs.fit_transform(digits, W=W0.copy(), H=H0.copy())
    np.testing.assert_allclose(ours.fit_transform(digits), W, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(ours.parts_, theirs.components_, rtol=1e-3, atol=1e-6)


def test_the_error_never_rises_and_nothing_is_negative(fitted):
    model, W = fitted
    assert (np.diff(model.losses_) <= 1e-6 * model.losses_[0]).all()
    assert W.min() >= 0 and model.parts_.min() >= 0


def test_finds_the_parts_that_made_the_data():
    # Three parts without overlap. Every row leaves out about half of them. If all rows
    # used all parts, a part could hold a bit of another one, and nothing would show it.
    rng = np.random.default_rng(0)
    parts = np.zeros((3, 9))
    parts[0, :3], parts[1, 3:6], parts[2, 6:] = 1, 2, 3
    X = rng.exponential(size=(100, 3)) * (rng.random((100, 3)) < 0.5) @ parts
    found = NMF(parts=3).fit(X).parts_
    found = found / found.max(axis=1, keepdims=True)
    order = found.argmax(axis=1).argsort()
    np.testing.assert_allclose(found[order], parts > 0, atol=0.02)


def test_parts_of_digits_are_small_pieces_but_less_exact_than_pca(digits, fitted):
    model, W = fitted
    pca = PCA(16).fit(digits)
    nearly_zero = lambda table: np.mean(np.abs(table) < 0.05 * np.abs(table).max(axis=1, keepdims=True))
    assert nearly_zero(model.parts_) > 0.5 > 0.35 > nearly_zero(pca.components_)
    ours = np.mean((model.inverse_transform(W) - digits) ** 2)
    best = np.mean((pca.inverse_transform(pca.transform(digits)) - digits) ** 2)
    assert best < ours
    # Much of that gap is the price of having no minus signs: sklearn's other solver pays it too.
    theirs = SklearnNMF(16, max_iter=1000, random_state=0).fit(digits).reconstruction_err_ ** 2 / digits.size
    assert best * 1.3 < theirs and ours < 1.1 * theirs


def test_new_rows_are_built_from_the_same_parts(fitted):
    model, _ = fitted
    amounts = np.random.default_rng(0).exponential(size=(5, 16))
    new = model.inverse_transform(amounts)
    before = model.parts_.copy()
    copy = model.inverse_transform(model.transform(new))
    assert np.mean((copy - new) ** 2) < 0.01 * new.var()
    np.testing.assert_array_equal(model.parts_, before)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        NMF(parts=0)
    with pytest.raises(ValueError):
        NMF(parts=1).fit([[1.0, -1.0]])
