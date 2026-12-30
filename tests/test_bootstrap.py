from itertools import product

import numpy as np
import pytest

from mlscratch.bootstrap import bootstrap, bootstrap_range


def test_matches_every_possible_draw_of_a_tiny_sample():
    values = np.array([1.0, 2.0, 6.0])
    # All 27 ways to draw 3 values with putting back, and the median of each.
    medians = [np.median(draw) for draw in product(values, repeat=3)]
    ours = bootstrap(np.median, values, times=20000)
    for value in values:
        assert np.mean(ours == value) == pytest.approx(np.mean(np.equal(medians, value)), abs=0.015)


def test_spread_of_a_mean_matches_the_formula():
    values = np.random.default_rng(0).exponential(size=200)
    ours = bootstrap(np.mean, values, times=5000)
    assert ours.std() == pytest.approx(values.std() / np.sqrt(200), rel=0.05)


def test_rows_of_two_tables_stay_together():
    x = np.arange(50.0)
    slopes = bootstrap(lambda x, y: np.polyfit(x, y, 1), x, 3 * x + 1, times=50)
    assert slopes.shape == (50, 2)  # an answer may be several numbers
    np.testing.assert_allclose(slopes, np.tile([3, 1], (50, 1)), atol=1e-8)


def test_range_holds_the_true_mean_about_as_often_as_promised():
    rng = np.random.default_rng(0)
    hits = 0
    for seed in range(400):
        low, high = bootstrap_range(np.mean, rng.normal(5, 2, 50), miss=0.1, times=300, seed=seed)
        hits += low < 5 < high
    assert hits / 400 == pytest.approx(0.9, abs=0.045)


def test_range_cuts_off_the_same_share_on_both_sides():
    values = np.random.default_rng(1).normal(size=40)
    draws = bootstrap(np.mean, values, times=1000, seed=3)
    low, high = bootstrap_range(np.mean, values, miss=0.2, times=1000, seed=3)
    assert np.mean(draws < low) == pytest.approx(0.1, abs=0.002)
    assert np.mean(draws > high) == pytest.approx(0.1, abs=0.002)


def test_never_finds_anything_above_the_largest_value():
    # The known weak spot: the true maximum is 1, and no draw can ever get there.
    values = np.random.default_rng(0).random(100)
    _, high = bootstrap_range(np.max, values)
    assert high == values.max() < 1


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        bootstrap(np.mean, [])
    with pytest.raises(ValueError):
        bootstrap(np.mean, [1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        bootstrap(np.mean, [1, 2], times=0)
    with pytest.raises(ValueError):
        bootstrap_range(np.mean, [1, 2], miss=1)
