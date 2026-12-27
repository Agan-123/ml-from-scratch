import numpy as np
import pytest

from mlscratch.q_learning import ACTIONS, GridWorld, QLearner, value_iteration

CLIFF = ["......",
         "......",
         "STTTTG"]


def walk(world, Q):
    """Follow the best actions from the start, in a world without slipping."""
    state, path = world.start, ""
    while not world.is_end(state) and len(path) < 50:
        action = int(Q[state].argmax())
        path += ACTIONS[action]
        state, _ = world.step(state, action, np.random.default_rng(0))
    return path


def test_value_iteration_by_hand():
    # Two steps to the goal: the last is worth 1 - 0.1, the first -0.1 + 0.5 * 0.9.
    Q = value_iteration(GridWorld(["S.G"], step_cost=0.1), discount=0.5)
    right = ACTIONS.index(">")
    assert Q[1, right] == pytest.approx(0.9)
    assert Q[0, right] == pytest.approx(0.35)
    # Walking into the edge of the map costs a step and leads nowhere.
    assert Q[0, ACTIONS.index("^")] == pytest.approx(-0.1 + 0.5 * 0.35)


def test_learns_the_shortest_way_and_its_value():
    world = GridWorld(["S.#G",
                       ".T#.",
                       "...."])
    learner = QLearner(walks=1000).fit(world)
    assert walk(world, learner.Q_) == "vv>>>^^"
    exact = value_iteration(world)
    assert learner.Q_[world.start].max() == pytest.approx(exact[world.start].max(), abs=0.01)


def test_slippery_floor_makes_it_stay_away_from_the_cliff():
    above_start = 6  # the first cell of the middle row, next to the traps
    for slip, best in [(0.0, ">"), (0.2, "^")]:
        world = GridWorld(CLIFF, slip=slip)
        exact, learner = value_iteration(world), QLearner(walks=4000).fit(world)
        for Q in (exact, learner.Q_):
            assert ACTIONS[Q[above_start].argmax()] == best
        assert learner.Q_[world.start].max() == pytest.approx(exact[world.start].max(), abs=0.1)


def test_walks_get_better_with_practice():
    totals = QLearner(walks=1000).fit(GridWorld(CLIFF, slip=0.1)).totals_
    assert np.mean(totals[-200:]) > np.mean(totals[:200]) + 0.1


def test_noisy_rewards_make_one_table_too_hopeful_but_not_two():
    world = GridWorld(["S..",
                       "...",
                       "..G"], noise=1.0)
    exact = value_iteration(world)
    floor = [state for state, letter in enumerate(world.cells) if letter != "G"]
    too_high = {}
    for double in (False, True):
        off = [(QLearner(walks=300, explore=1.0, double=double, seed=seed).fit(world).Q_ - exact)[floor].mean()
               for seed in range(8)]
        too_high[double] = np.mean(off)
    assert too_high[False] > 0.2
    assert abs(too_high[True]) < too_high[False] / 2


def test_two_tables_also_learn_the_shortest_way():
    world = GridWorld(["S.#G",
                       ".T#.",
                       "...."])
    learner = QLearner(walks=2000, double=True).fit(world)
    assert walk(world, learner.Q_) == "vv>>>^^"
    assert learner.Q_[world.start].max() == pytest.approx(value_iteration(world)[world.start].max(), abs=0.02)


def test_noise_changes_single_rewards_but_not_their_mean():
    rng = np.random.default_rng(0)
    world = GridWorld(["S.G"], noise=0.5)
    rewards = [world.step(0, ACTIONS.index(">"), rng)[1] for _ in range(4000)]
    assert np.mean(rewards) == pytest.approx(-0.04, abs=0.03)
    assert np.std(rewards) == pytest.approx(0.5, abs=0.03)


def test_luck_follows_the_chances_and_walls_stop_you():
    world = GridWorld(["#.#", "GS.", "###"], slip=0.4)
    rng = np.random.default_rng(0)
    up = ACTIONS.index("^")
    after = np.array([world.step(world.start, up, rng)[0] for _ in range(5000)])
    for cell, share in [(1, 0.6), (3, 0.2), (5, 0.2)]:
        assert np.mean(after == cell) == pytest.approx(share, abs=0.03)
    solid = GridWorld(["#.#", "GS.", "###"])
    assert solid.outcomes(solid.start, ACTIONS.index("v")) == [(1.0, solid.start, -0.04)]


def test_draw_shows_arrows_and_keeps_the_map():
    world = GridWorld(["S.G", ".#T"])
    assert world.draw(value_iteration(world)) == [">>G", "^#T"]


def test_bad_maps_are_refused():
    for rows in (["S.", "G"], ["..G"], ["S.."], ["SxG"]):
        with pytest.raises(ValueError):
            GridWorld(rows)
