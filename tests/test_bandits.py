import numpy as np
import pytest

from mlscratch.bandits import ExploreSometimes, ThompsonSampling, UpperConfidenceBound, play

CHANCES = [0.2, 0.5, 0.7]
STRATEGIES = [ExploreSometimes(0.1), UpperConfidenceBound(), ThompsonSampling()]


def growth(strategy, rounds=4000):
    """The regret added in the second half of the rounds, divided by that of the first half."""
    regret = play(CHANCES, strategy, rounds, runs=200)[0].mean(axis=0)
    return (regret[-1] - regret[rounds // 2 - 1]) / regret[rounds // 2 - 1]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_best_machine_is_played_most(strategy):
    regret, plays = play(CHANCES, strategy, rounds=2000, runs=50)
    assert (plays.sum(axis=1) == 2000).all()
    assert plays.mean(axis=0).argmax() == 2
    # The regret is the sum of the plays on each machine times what each costs.
    np.testing.assert_allclose(regret[:, -1], plays @ [0.5, 0.2, 0])


def test_always_exploring_costs_the_mean_gap_every_round():
    regret, _ = play(CHANCES, ExploreSometimes(1.0), rounds=1000, runs=200)
    assert regret[:, -1].mean() == pytest.approx(1000 * (0.5 + 0.2 + 0) / 3, rel=0.02)


def test_only_exploring_sometimes_keeps_paying_at_the_same_rate():
    # The later half costs about as much as the first one, which also had to learn.
    assert growth(ExploreSometimes(0.1)) > 0.7
    assert growth(UpperConfidenceBound()) < 0.35
    assert growth(ThompsonSampling()) < 0.35


def test_never_exploring_can_get_stuck_on_a_bad_machine():
    _, plays = play(CHANCES, ExploreSometimes(0.0), rounds=1000, runs=200)
    stuck = np.mean(plays[:, 2] < 100)
    assert 0.1 < stuck < 0.6
    _, plays = play(CHANCES, ThompsonSampling(), rounds=1000, runs=200)
    assert np.mean(plays[:, 2] < 100) == 0


def test_upper_bounds_match_the_formula():
    wins, plays = np.array([[6.0, 1.0]]), np.array([[10.0, 4.0]])
    # 0.6 + sqrt(2 ln 14 / 10) = 1.327 and 0.25 + sqrt(2 ln 14 / 4) = 1.399
    rng = np.random.default_rng(0)
    assert UpperConfidenceBound().choose(wins, plays, rng) == [1]
    assert UpperConfidenceBound(width=0.5).choose(wins, plays, rng) == [0]


@pytest.mark.parametrize("strategy", [ExploreSometimes(0), UpperConfidenceBound()])
def test_every_machine_gets_a_first_turn(strategy):
    _, plays = play([0.9, 0.1, 0.1, 0.1], strategy, rounds=4, runs=30)
    assert (plays == 1).all()


def test_thompson_plays_a_machine_as_often_as_it_is_believed_best():
    # Beliefs Beta(4, 2) and Beta(2, 3). Work out the chance that the first is higher on a fine grid.
    p = (np.arange(20000) + 0.5) / 20000
    first, second = p**3 * (1 - p), p * (1 - p) ** 2
    exact = np.sum(first * second.cumsum()) / (first.sum() * second.sum())
    many = 40000
    chosen = ThompsonSampling().choose(np.tile([3.0, 1.0], (many, 1)), np.tile([4.0, 3.0], (many, 1)),
                                       np.random.default_rng(0))
    assert np.mean(chosen == 0) == pytest.approx(exact, abs=0.01)


def test_bad_options_are_refused():
    with pytest.raises(ValueError):
        ExploreSometimes(1.5)
    with pytest.raises(ValueError):
        UpperConfidenceBound(-1)
    with pytest.raises(ValueError):
        play([0.5, 1.2], ThompsonSampling())
