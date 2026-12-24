from itertools import product

import numpy as np
import pytest

from mlscratch.hidden_markov import HiddenMarkovModel

START = [0.6, 0.4]
TRANSITION = [[0.7, 0.3], [0.2, 0.8]]
EMISSION = [[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]]
SEEN = [0, 1, 2, 2, 0, 1]


@pytest.fixture
def model():
    return HiddenMarkovModel(START, TRANSITION, EMISSION)


@pytest.fixture(scope="module")
def every_path():
    """The probability of SEEN together with each possible path, the slow way."""
    chances = {}
    for path in product(range(2), repeat=len(SEEN)):
        p = START[path[0]] * EMISSION[path[0]][SEEN[0]]
        for t in range(1, len(SEEN)):
            p *= TRANSITION[path[t - 1]][path[t]] * EMISSION[path[t]][SEEN[t]]
        chances[path] = p
    return chances


def test_likelihood_adds_up_every_path(model, every_path):
    assert model.log_likelihood(SEEN) == pytest.approx(np.log(sum(every_path.values())))


def test_viterbi_finds_the_single_best_path(model, every_path):
    path, log_chance = model.viterbi(SEEN)
    best = max(every_path, key=every_path.get)
    assert tuple(path) == best
    assert log_chance == pytest.approx(np.log(every_path[best]))


def test_state_chances_match_adding_up_paths(model, every_path):
    expected = np.zeros((len(SEEN), 2))
    for path, p in every_path.items():
        expected[np.arange(len(SEEN)), path] += p
    expected /= sum(every_path.values())
    np.testing.assert_allclose(model.state_chances(SEEN), expected)


def test_long_sequences_do_not_underflow(model):
    _, seen = model.sample(5000)
    assert np.isfinite(model.log_likelihood(seen))
    assert np.isfinite(model.viterbi(seen)[1])
    np.testing.assert_allclose(model.state_chances(seen).sum(axis=1), 1)


def test_viterbi_never_takes_an_impossible_step():
    # State 1 can never go back to state 0, though symbol 0 at the end hints at it.
    model = HiddenMarkovModel([1, 0], [[0.5, 0.5], [0, 1]], [[0.9, 0.1], [0.1, 0.9]])
    path, _ = model.viterbi([0, 1, 1, 1, 0])
    assert list(path) == [0, 1, 1, 1, 1]


def test_samples_follow_the_probabilities(model):
    states, seen = model.sample(20000)
    stay = np.mean(states[1:][states[:-1] == 0] == 0)
    assert stay == pytest.approx(0.7, abs=0.02)
    shares = np.bincount(seen[states == 1], minlength=3) / np.sum(states == 1)
    np.testing.assert_allclose(shares, EMISSION[1], atol=0.02)


def test_one_learning_step_matches_counting_over_every_path(every_path):
    """The new tables are expected counts, so weigh the counts of each path."""
    total = sum(every_path.values())
    steps, shown = np.zeros((2, 2)), np.zeros((2, 3))
    for path, p in every_path.items():
        for a, b in zip(path[:-1], path[1:]):
            steps[a, b] += p / total
        for state, symbol in zip(path, SEEN):
            shown[state, symbol] += p / total
    model = HiddenMarkovModel(START, TRANSITION, EMISSION).fit([SEEN], max_steps=1)
    np.testing.assert_allclose(model.transition, steps / steps.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(model.emission, shown / shown.sum(axis=1, keepdims=True))
    first = [sum(p for path, p in every_path.items() if path[0] == s) / total for s in (0, 1)]
    np.testing.assert_allclose(model.start, first)


def test_learning_finds_the_tables_that_made_the_data():
    true = HiddenMarkovModel([0.5, 0.5], [[0.95, 0.05], [0.1, 0.9]], [[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]])
    sequences = [true.sample(400, seed=seed)[1] for seed in range(8)]
    model = HiddenMarkovModel([0.5, 0.5], [[0.6, 0.4], [0.4, 0.6]], [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    model.fit(sequences)
    assert np.all(np.diff(model.log_likelihoods_) > -1e-9)  # every step helps
    np.testing.assert_allclose(model.transition, true.transition, atol=0.04)
    np.testing.assert_allclose(model.emission, true.emission, atol=0.04)
    # On its own training data the learned model does at least as well as the true one.
    assert model.log_likelihoods_[-1] >= sum(true.log_likelihood(s) for s in sequences)


def test_learning_needs_a_sequence(model):
    with pytest.raises(ValueError):
        model.fit([])


def test_a_state_that_is_never_used_keeps_its_chances():
    model = HiddenMarkovModel([1, 0], [[1, 0], [0.5, 0.5]], [[0.5, 0.5], [0.2, 0.8]])
    model.fit([[0, 1, 1]])
    np.testing.assert_allclose(model.transition[1], [0.5, 0.5])
    np.testing.assert_allclose(model.emission, [[1 / 3, 2 / 3], [0.2, 0.8]])


def test_bad_input_is_refused(model):
    with pytest.raises(ValueError):
        HiddenMarkovModel([0.5, 0.6], TRANSITION, EMISSION)
    with pytest.raises(ValueError):
        HiddenMarkovModel(START, TRANSITION, [[1.0]])
    with pytest.raises(ValueError):
        model.viterbi([0, 3])
    with pytest.raises(ValueError):
        model.log_likelihood([])
    impossible = HiddenMarkovModel([1, 0], [[1, 0], [0, 1]], [[1, 0], [0, 1]])
    with pytest.raises(ValueError):
        impossible.log_likelihood([0, 1])
    with pytest.raises(ValueError):
        impossible.viterbi([0, 1])
