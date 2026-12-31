import numpy as np
import pytest

from mlscratch.time_warping import time_warping


def cheapest_by_trying_all(a, b, i=0, j=0):
    """Walk every possible path. Only for very short curves."""
    here = abs(a[i] - b[j])
    if i == len(a) - 1 and j == len(b) - 1:
        return here
    steps = [(i + 1, j), (i, j + 1), (i + 1, j + 1)]
    return here + min(cheapest_by_trying_all(a, b, *step) for step in steps if step[0] < len(a) and step[1] < len(b))


def test_matches_trying_every_path():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(size=rng.integers(1, 7)), rng.normal(size=rng.integers(1, 7))
        assert time_warping(a, b)[0] == pytest.approx(cheapest_by_trying_all(a, b))


def test_a_slower_copy_is_no_distance_away():
    curve = np.array([0.0, 1, 3, 2, 0])
    assert time_warping(curve, np.repeat(curve, 3))[0] == 0


def test_a_late_bump_costs_much_point_by_point_and_little_when_warped():
    t = np.linspace(0, 1, 60)
    early, late = np.exp(-((t - 0.4) ** 2) / 0.005), np.exp(-((t - 0.6) ** 2) / 0.005)
    assert time_warping(early, late)[0] < 0.1 * np.abs(early - late).sum()


def test_the_path_goes_from_start_to_end_and_costs_what_it_says():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(12, 2)), rng.normal(size=(9, 2))
    cost, path = time_warping(a, b)
    assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (11, 8)
    assert {tuple(step) for step in np.diff(path, axis=0)} <= {(0, 1), (1, 0), (1, 1)}
    assert np.linalg.norm(a[path[:, 0]] - b[path[:, 1]], axis=1).sum() == pytest.approx(cost)


def test_both_directions_cost_the_same():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=10), rng.normal(size=14)
    assert time_warping(a, b)[0] == pytest.approx(time_warping(b, a)[0])


def test_window_zero_compares_point_by_point():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=20), rng.normal(size=20)
    assert time_warping(a, b, window=0)[0] == pytest.approx(np.abs(a - b).sum())


def test_a_window_limits_how_far_apart_the_partners_are():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=30), rng.normal(size=28)
    costs = []
    for window in (2, 5, 30):
        cost, path = time_warping(a, b, window)
        assert np.abs(path[:, 0] - path[:, 1]).max() <= window
        costs.append(cost)
    assert costs[0] >= costs[1] >= costs[2] == pytest.approx(time_warping(a, b)[0])


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        time_warping([], [1.0])
    with pytest.raises(ValueError):
        time_warping([1.0, 2.0, 3.0], [1.0], window=1)  # the ends can never meet
    with pytest.raises(ValueError):
        time_warping(np.ones((3, 2)), np.ones((3, 1)))
