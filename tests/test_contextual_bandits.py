import numpy as np
import pytest
from sklearn.linear_model import Ridge

from mlscratch.contextual_bandits import (ExploreSometimes, LinearBeliefs, ThompsonSampling, UpperConfidenceBound,
                                          play_with_hints)

# Each machine is best for about a third of the hints.
WEIGHTS = [[1.0, 0.0], [-0.5, 0.9], [-0.5, -0.9]]


def test_beliefs_are_ridge_regressions_on_the_rounds_of_each_machine():
    rng = np.random.default_rng(0)
    beliefs = LinearBeliefs(runs=2, machines=3, size=4)
    hints, rewards = rng.normal(size=(40, 2, 4)), rng.normal(size=(40, 2))
    machine = rng.integers(3, size=(40, 2))
    for r in range(40):
        beliefs.learn(machine[r], hints[r], rewards[r])
    new = rng.normal(size=(2, 4))
    guess, doubt = beliefs.guess(new)
    for run in range(2):
        for m in range(3):
            mine = machine[:, run] == m
            X = hints[mine, run]
            ridge = Ridge(alpha=1, fit_intercept=False).fit(X, rewards[mine, run])
            assert guess[run, m] == pytest.approx(new[run] @ ridge.coef_)
            A = np.eye(4) + X.T @ X
            assert doubt[run, m] == pytest.approx(np.sqrt(new[run] @ np.linalg.inv(A) @ new[run]))


def test_strategies_choose_as_described():
    guess, doubt = np.array([[1.0, 0.8, 0.0]]), np.array([[0.1, 0.5, 0.6]])
    rng = np.random.default_rng(0)
    assert ExploreSometimes(0).choose(guess, doubt, rng) == [0]
    assert UpperConfidenceBound(1).choose(guess, doubt, rng) == [1]  # 1.1, 1.3 and 0.6
    assert UpperConfidenceBound(9).choose(guess, doubt, rng) == [2]  # 1.9, 5.3 and 5.4
    assert ThompsonSampling(0).choose(guess, doubt, rng) == [0]
    many = ThompsonSampling(1).choose(np.tile(guess, (20000, 1)), np.tile(doubt, (20000, 1)), rng)
    draws = np.random.default_rng(1).normal(guess, doubt, (20000, 3)).argmax(axis=1)
    np.testing.assert_allclose(np.bincount(many) / 20000, np.bincount(draws) / 20000, atol=0.015)


@pytest.mark.parametrize("strategy", [UpperConfidenceBound(), ThompsonSampling(0.5)])
def test_with_the_hint_the_regret_flattens_and_without_it_never_does(strategy):
    looking = play_with_hints(WEIGHTS, strategy, rounds=2000).mean(axis=0)
    blind = play_with_hints(WEIGHTS, strategy, rounds=2000, look=False).mean(axis=0)
    assert looking[-1] - looking[999] < 0.35 * looking[999]
    assert blind[-1] - blind[999] == pytest.approx(blind[999], rel=0.05)
    assert looking[-1] < blind[-1] / 20


def test_exploring_at_a_fixed_rate_keeps_paying():
    regret = play_with_hints(WEIGHTS, ExploreSometimes(0.1), rounds=2000).mean(axis=0)
    assert regret[-1] - regret[999] > 0.8 * regret[999]
    assert regret[-1] > 2 * play_with_hints(WEIGHTS, ThompsonSampling(0.5), rounds=2000)[:, -1].mean()


def test_always_exploring_costs_the_mean_gap():
    regret = play_with_hints(WEIGHTS, ExploreSometimes(1.0), rounds=1000)[:, -1].mean()
    means = np.random.default_rng(5).normal(size=(200_000, 2)) @ np.transpose(WEIGHTS)
    gap = np.mean(means.max(axis=1) - means.mean(axis=1))
    assert regret == pytest.approx(1000 * gap, rel=0.02)


def test_bad_options_are_refused():
    for make in (lambda: ExploreSometimes(2), lambda: UpperConfidenceBound(-1), lambda: ThompsonSampling(-1),
                 lambda: play_with_hints([1, 2], ThompsonSampling())):
        with pytest.raises(ValueError):
            make()
