import numpy as np
import pytest
from scipy.optimize import minimize

from mlscratch.nelder_mead import nelder_mead


def banana(x):
    """Rosenbrock's valley: long, narrow and bent. The bottom is at (1, 1)."""
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


@pytest.mark.parametrize("start", [[-1.2, 1.0], [0.0, 3.0], [2.0, -1.0, 0.5]])
@pytest.mark.parametrize("steps", [1, 5, 20, 60])
def test_takes_the_same_steps_as_scipy(start, steps):
    start = np.array(start)
    place, cost, asked = nelder_mead(banana, start, max_steps=steps)
    triangle = np.vstack([start, start + np.eye(len(start))])
    right = minimize(banana, start, method="Nelder-Mead",
                     options={"initial_simplex": triangle, "maxiter": steps + 1, "xatol": 0, "fatol": 0})  # it counts the start too
    np.testing.assert_allclose(place, right.x, rtol=1e-9, atol=1e-12)
    assert cost == pytest.approx(right.fun)


def test_finds_the_end_of_a_bent_valley():
    place, cost, asked = nelder_mead(banana, [-1.2, 1.0])
    np.testing.assert_allclose(place, [1, 1], atol=1e-6)
    assert cost < 1e-12
    assert asked < 400


def test_counts_every_question():
    places = []
    _, _, asked = nelder_mead(lambda x: places.append(1) or banana(x), [-1.2, 1.0])
    assert asked == len(places)


def test_works_where_there_are_no_slopes():
    # The median of some numbers has the smallest sum of distances. That cost has corners.
    numbers = np.array([1.0, 2.0, 4.0, 9.0, 30.0])
    place, _, _ = nelder_mead(lambda x: np.sum(np.abs(numbers - x[0])), [20.0])
    assert place[0] == pytest.approx(4, abs=1e-6)


def test_finds_only_the_valley_where_it_starts():
    two_valleys = lambda x: (x[0] ** 2 - 1) ** 2 + 0.3 * x[0]  # the deeper one is at about -1
    assert nelder_mead(two_valleys, [1.0], step=0.1)[0][0] > 0.9
    assert nelder_mead(two_valleys, [-0.5], step=0.1)[0][0] < -1


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        nelder_mead(banana, [])
    with pytest.raises(ValueError):
        nelder_mead(banana, [1.0, 2.0], step=0)
