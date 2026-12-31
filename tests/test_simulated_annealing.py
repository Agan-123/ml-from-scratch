import numpy as np
import pytest

from mlscratch.simulated_annealing import anneal, reverse_a_part


def two_valleys(x):
    """A shallow valley near x = 2, and a deeper one near x = -2, with a hill between."""
    return (x**2 - 4) ** 2 / 4 + x


def small_step(x, rng):
    return x + rng.normal() * 0.3


def test_gets_out_of_the_small_valley_where_plain_downhill_stays():
    warm = [anneal(two_valleys, 2.0, small_step, 3000, hot=5, cold=0.01, seed=seed)[0] for seed in range(10)]
    cold = [anneal(two_valleys, 2.0, small_step, 3000, hot=0.01, cold=0.01, seed=seed)[0] for seed in range(10)]
    assert np.sum(np.array(warm) < 0) >= 9
    assert np.all(np.array(cold) > 0)


def test_finds_the_shortest_round_trip():
    # Places on a circle: the best trip goes around it, so its length is known.
    n = 15
    angles = np.random.default_rng(0).permutation(n) * 2 * np.pi / n
    places = np.column_stack([np.cos(angles), np.sin(angles)])

    def length(tour):
        return np.linalg.norm(places[tour] - places[np.roll(tour, 1)], axis=1).sum()

    tour, cost = anneal(length, np.arange(n), reverse_a_part, 8000, hot=1.0, cold=0.01)
    assert sorted(tour) == list(range(n))
    assert cost == pytest.approx(2 * n * np.sin(np.pi / n))


def test_returns_the_best_place_and_not_the_last():
    seen = []

    def cost(x):
        seen.append(x**2)
        return x**2

    # Always hot, so nearly every step is taken and the end is anywhere.
    best, best_cost = anneal(cost, 0.5, small_step, 500, hot=1000, cold=1000)
    assert best_cost == best**2
    assert best_cost < np.quantile(seen, 0.05)


def test_takes_a_step_up_as_often_as_the_formula_says():
    # From 0 the only step costs 1 more, and at heat 2 it is taken with chance exp(-1 / 2).
    taken = []

    def step(x, rng):
        taken.append(x)
        return 1 - x

    anneal(float, 0, step, 20_000, hot=2, cold=2)
    up = [after == 1 for before, after in zip(taken, taken[1:]) if before == 0]
    assert np.mean(up) == pytest.approx(np.exp(-0.5), abs=0.02)


def test_reversing_a_part_keeps_every_place_and_the_old_tour():
    rng, tour = np.random.default_rng(0), np.arange(8)
    for _ in range(50):
        new = reverse_a_part(tour, rng)
        assert sorted(new) == list(range(8))
        assert not np.array_equal(new, tour)
    np.testing.assert_array_equal(tour, np.arange(8))


@pytest.mark.parametrize("settings", [{"steps": 0}, {"cold": 0}, {"hot": 0.1, "cold": 1}])
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        anneal(two_valleys, 0.0, small_step, **{"steps": 10, "hot": 1, "cold": 0.1, **settings})
