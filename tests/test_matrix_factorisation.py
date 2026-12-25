import numpy as np
import pytest

from mlscratch.matrix_factorisation import MatrixFactorisation


@pytest.fixture
def made_up():
    """A table with 2 hidden numbers per row and column, and 60 % of it missing."""
    rng = np.random.default_rng(0)
    truth = (3 + rng.normal(0, 0.5, (60, 1)) + rng.normal(0, 0.5, 40)
             + rng.normal(size=(60, 2)) @ rng.normal(size=(2, 40)))
    gaps = rng.random(truth.shape) < 0.6
    return truth, np.where(gaps, np.nan, truth + rng.normal(0, 0.1, truth.shape)), gaps


def error(guess, truth, cells):
    return np.sqrt(np.mean((guess - truth)[cells] ** 2))


def test_fills_the_gaps_much_better_than_biases_alone(made_up):
    truth, table, gaps = made_up
    full = MatrixFactorisation(size=2, penalty=0.1).fit(table).predict()
    biases_only = MatrixFactorisation(size=0, penalty=0.1).fit(table).predict()
    assert error(full, truth, gaps) < 0.2
    assert error(biases_only, truth, gaps) > 0.9


def test_loss_never_goes_up(made_up):
    losses = MatrixFactorisation(size=3, penalty=2.0).fit(made_up[1]).losses_
    assert np.all(np.diff(losses) <= 1e-9)


def test_without_gaps_it_finds_the_best_low_rank_table():
    # The singular value decomposition gives the best table of rank 2 directly.
    table = np.random.default_rng(1).normal(size=(12, 8))
    u, s, vt = np.linalg.svd(table, full_matrices=False)
    model = MatrixFactorisation(size=2, penalty=1e-8, rounds=2000, biases=False).fit(table)
    np.testing.assert_allclose(model.predict(), (u[:, :2] * s[:2]) @ vt[:2], atol=1e-4)


def test_a_person_without_ratings_gets_what_most_people_think(made_up):
    table = np.vstack([made_up[1], np.full(40, np.nan)])
    model = MatrixFactorisation(size=2).fit(table)
    np.testing.assert_allclose(model.predict()[-1], model.mean_ + model.column_bias_)


def test_bad_input_is_refused():
    for settings in ({"penalty": 0}, {"size": -1}, {"size": 0, "biases": False}):
        with pytest.raises(ValueError):
            MatrixFactorisation(**settings)
    with pytest.raises(ValueError):
        MatrixFactorisation().fit([[np.nan, np.nan]])
