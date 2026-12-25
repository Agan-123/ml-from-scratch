import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression as SkIsotonic

from mlscratch.isotonic import IsotonicRegression
from mlscratch.metrics import calibration_error


def test_pools_neighbours_that_break_the_rule():
    model = IsotonicRegression().fit([1, 2, 3, 4], [1, 3, 2, 4])
    np.testing.assert_allclose(model.y_, [1, 2.5, 2.5, 4])
    # Pooling 3 and 0 gives 1.5, which is below the 2 before them: all three are pooled.
    np.testing.assert_allclose(IsotonicRegression().fit([1, 2, 3], [2, 3, 0]).y_, 5 / 3)


def test_matches_sklearn_also_with_repeated_x_and_outside_the_range():
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(0, 10, 200), 1)  # rounding makes many ties
    y = np.sqrt(x) + rng.normal(0, 0.5, 200)
    new = np.linspace(-1, 11, 300)
    theirs = SkIsotonic(out_of_bounds="clip").fit(x, y)
    np.testing.assert_allclose(IsotonicRegression().fit(x, y).predict(new), theirs.predict(new))


def test_data_that_rises_already_is_kept_and_falling_data_becomes_flat():
    np.testing.assert_allclose(IsotonicRegression().fit([3, 1, 2], [9, 1, 4]).predict([1, 2, 3]), [1, 4, 9])
    np.testing.assert_allclose(IsotonicRegression().fit([1, 2, 3], [6, 4, 2]).predict([0, 2, 5]), 4)


def test_makes_overconfident_probabilities_honest():
    rng = np.random.default_rng(1)
    truth = rng.uniform(0, 1, 6000)
    y = (rng.random(6000) < truth).astype(int)
    claimed = truth**3 / (truth**3 + (1 - truth) ** 3)  # pushed towards 0 and 1
    model = IsotonicRegression().fit(claimed[:3000], y[:3000])
    before = calibration_error(y[3000:], claimed[3000:])
    after = calibration_error(y[3000:], model.predict(claimed[3000:]))
    assert before > 0.1
    assert after < 0.04


def test_bad_input_is_refused():
    for x, y in (([1, 2], [1]), ([], [])):
        with pytest.raises(ValueError):
            IsotonicRegression().fit(x, y)
