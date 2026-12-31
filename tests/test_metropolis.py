import numpy as np
import pytest

from mlscratch.metropolis import effective_size, metropolis


def bell(x):
    """A bell curve around 3 with spread 2, without the factor that makes it add up to 1."""
    return -0.5 * np.sum(((x - 3) / 2) ** 2)


def test_draws_from_a_bell_curve():
    chain, _ = metropolis(bell, [3.0], steps=40_000, step_size=5.0)
    assert chain.shape == (40_000, 1)
    assert chain.mean() == pytest.approx(3, abs=0.1)
    assert chain.std() == pytest.approx(2, abs=0.1)


def test_finds_the_known_belief_about_a_coin():
    # 7 heads and 3 tails: the exact belief is Beta(8, 4), with mean 8 / 12.
    def coin(p):
        return 7 * np.log(p[0]) + 3 * np.log(1 - p[0]) if 0 < p[0] < 1 else -np.inf

    chain, _ = metropolis(coin, [0.5], steps=40_000, step_size=0.3)
    assert chain.min() > 0 and chain.max() < 1
    assert chain.mean() == pytest.approx(8 / 12, abs=0.01)
    assert chain.var() == pytest.approx(8 * 4 / (12**2 * 13), rel=0.1)


def test_finds_how_two_numbers_move_together():
    cov = np.array([[1.0, 0.8], [0.8, 2.0]])
    inverse = np.linalg.inv(cov)
    chain, _ = metropolis(lambda x: -0.5 * x @ inverse @ x, [0.0, 0.0], steps=60_000, step_size=1.5)
    np.testing.assert_allclose(np.cov(chain.T), cov, atol=0.15)


def test_a_constant_factor_changes_nothing():
    plain, _ = metropolis(bell, [0.0], steps=500)
    shifted, _ = metropolis(lambda x: bell(x) + 64, [0.0], steps=500)
    np.testing.assert_allclose(plain, shifted)


def test_staying_counts_as_a_row_and_the_share_is_reported():
    chain, moved = metropolis(bell, [3.0], steps=2000, step_size=20.0)
    assert np.mean(np.diff(chain[:, 0]) != 0) == pytest.approx(moved, abs=0.001)
    assert 0 < moved < 0.3


def test_tiny_and_huge_steps_both_waste_time():
    sizes = {step: effective_size(metropolis(bell, [3.0], 10_000, step)[0][:, 0]) for step in (0.1, 5.0, 200.0)}
    assert sizes[5.0] > 5 * sizes[0.1]
    assert sizes[5.0] > 5 * sizes[200.0]


def test_effective_size_of_independent_numbers_is_their_count():
    assert effective_size(np.random.default_rng(0).normal(size=5000)) == pytest.approx(5000, rel=0.15)


def test_effective_size_matches_the_formula_for_a_chain_with_known_memory():
    rng, memory = np.random.default_rng(0), 0.8
    x = np.zeros(50_000)
    for t in range(1, len(x)):
        x[t] = memory * x[t - 1] + rng.normal()
    assert effective_size(x) == pytest.approx(len(x) * (1 - memory) / (1 + memory), rel=0.15)


def test_a_chain_that_never_moved_says_next_to_nothing():
    assert effective_size(np.full(100, 2.0)) == 1


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        metropolis(lambda x: -np.inf, [0.0], steps=10)  # an impossible place to start
    with pytest.raises(ValueError):
        metropolis(bell, [0.0], steps=0)
    with pytest.raises(ValueError):
        metropolis(bell, [0.0], steps=10, step_size=0)
