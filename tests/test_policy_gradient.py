import numpy as np
import pytest

from mlscratch.policy_gradient import PolicyGradient, policy_value
from mlscratch.q_learning import ACTIONS, GridWorld, value_iteration

# The two cells next to the middle of the top row look the same (a wall above
# and a wall below), but the goal is to the right of one and to the left of the other.
TWINS = GridWorld(["..S..",
                   "T#G#T"])
LEFT_TWIN, RIGHT_TWIN = 1, 3


def test_policy_value_by_hand():
    world = GridWorld(["S.G"], step_cost=0.1)
    right = np.tile(np.eye(4)[ACTIONS.index(">")], (3, 1))
    np.testing.assert_allclose(policy_value(world, right, discount=0.5), [0.35, 0.9, 0])
    # Always walking into the edge: 0.1 lost per step, for ever.
    up = np.tile(np.eye(4)[ACTIONS.index("^")], (3, 1))
    np.testing.assert_allclose(policy_value(world, up, discount=0.5), [-0.2, -0.2, 0])


def test_the_best_policy_has_the_values_of_value_iteration():
    world = GridWorld(["....", ".TT.", "S..G"], slip=0.2)
    Q = value_iteration(world)
    np.testing.assert_allclose(policy_value(world, np.eye(4)[Q.argmax(axis=1)]), Q.max(axis=1), atol=1e-8)


def test_the_average_slope_is_the_real_one():
    """Nudge every weight and see how the exact value of the start changes."""
    world = GridWorld(["S.", "TG"], slip=0.1)
    model = PolicyGradient(discount=0.9, max_steps=60)
    model._start(world)
    model.weights_ += np.random.default_rng(1).normal(0, 0.5, model.weights_.shape)

    def value():
        return policy_value(world, model.chances(), discount=0.9)[world.start]

    real = np.zeros_like(model.weights_)
    for i in np.ndindex(real.shape):
        old = model.weights_[i]
        model.weights_[i] = old + 1e-5
        up = value()
        model.weights_[i] = old - 1e-5
        real[i] = (up - value()) / 2e-5
        model.weights_[i] = old
    rng, chances = np.random.default_rng(0), model.chances()
    walks = [model._walk(world, world.start, chances, rng) for _ in range(10_000)]
    np.testing.assert_allclose(model._slope(walks, chances), real, atol=0.02)
    assert np.abs(real).max() > 0.1  # so that 0.02 is a small error


def test_finds_a_way_nearly_as_good_as_the_best():
    world = GridWorld(["S.#G",
                       ".T#.",
                       "...."], slip=0.1)
    model = PolicyGradient().fit(world)
    best = value_iteration(world)[world.start].max()
    assert policy_value(world, model.chances())[world.start] > best - 0.05
    assert np.mean(model.totals_[-50:]) > np.mean(model.totals_[:50]) + 0.5


def test_learns_to_flip_a_coin_when_two_places_look_the_same():
    features = np.eye(10)
    features[RIGHT_TWIN] = features[LEFT_TWIN]
    starts = [0, LEFT_TWIN, RIGHT_TWIN, 4]
    model = PolicyGradient(features=features).fit(TWINS, starts)
    left, right = ACTIONS.index("<"), ACTIONS.index(">")
    chances = model.chances()
    np.testing.assert_array_equal(chances[LEFT_TWIN], chances[RIGHT_TWIN])
    assert 0.3 < chances[LEFT_TWIN, left] < 0.7 and 0.3 < chances[LEFT_TWIN, right] < 0.7

    # Every fixed choice for the twins does worse, even with all else perfect.
    learned = policy_value(TWINS, chances)[starts].mean()
    perfect = np.eye(4)[value_iteration(TWINS).argmax(axis=1)]
    for action in range(4):
        fixed = perfect.copy()
        fixed[[LEFT_TWIN, RIGHT_TWIN]] = np.eye(4)[action]
        assert policy_value(TWINS, fixed)[starts].mean() < learned - 0.1


def test_same_seed_gives_the_same_policy():
    world = GridWorld(["S.G"])
    a, b = (PolicyGradient(updates=5).fit(world).weights_ for _ in range(2))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("cell", [1, 3])
def test_told_apart_the_twins_get_their_own_action(cell):
    model = PolicyGradient().fit(TWINS, starts=[0, 1, 3, 4])
    assert ACTIONS[model.chances()[cell].argmax()] == {1: ">", 3: "<"}[cell]
