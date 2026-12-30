from itertools import product

import numpy as np
import pytest

from mlscratch.beam_search import beam_search


def random_model(n_symbols, seed):
    """The next symbol depends on the last two, through a random table."""
    table = np.random.default_rng(seed).dirichlet(np.ones(n_symbols) / 2, (n_symbols + 1, n_symbols + 1))

    def log_chances(sequence):
        last = (-1, -1, *sequence)[-2:]
        return np.log(table[last])

    return log_chances


def every_sequence(model, n_symbols, steps, end=None):
    """Try all of them: the honest answer that beam search is compared with."""
    found = {}
    for sequence in product(range(n_symbols), repeat=steps):
        if end in sequence:
            sequence = sequence[: sequence.index(end) + 1]
        found[sequence] = sum(model(sequence[:i])[symbol] for i, symbol in enumerate(sequence))
    return sorted(found.items(), key=lambda item: -item[1])


def trap(sequence):
    """Symbol 0 looks better at first, but nothing good comes after it."""
    if not sequence:
        return np.log([0.6, 0.4])
    return np.log([0.5, 0.5] if sequence[0] == 0 else [0.1, 0.9])


@pytest.mark.parametrize("end", [None, 2])
def test_a_wide_beam_finds_the_true_order(end):
    model = random_model(3, seed=0)
    truth = every_sequence(model, 3, 5, end)
    ours = beam_search(model, steps=5, width=3**5, end=end)
    assert [sequence for sequence, _ in ours[:20]] == [sequence for sequence, _ in truth[:20]]
    np.testing.assert_allclose([score for _, score in ours[:20]], [score for _, score in truth[:20]])


def test_width_one_falls_into_the_trap_and_width_two_does_not():
    assert beam_search(trap, steps=2, width=1)[0][0][0] == 0
    sequence, score = beam_search(trap, steps=2, width=2)[0]
    assert sequence == (1, 1)
    assert score == pytest.approx(np.log(0.36))


def test_a_narrow_beam_is_usually_close_to_the_best():
    lost = {width: 0.0 for width in (1, 3, 10)}
    for seed in range(20):
        model = random_model(4, seed)
        best = every_sequence(model, 4, 6)[0][1]
        for width in lost:
            score = beam_search(model, 6, width)[0][1]
            assert score <= best + 1e-9
            lost[width] += best - score
    assert lost[1] > 2 * lost[3] > 2 * lost[10]


def test_goes_on_from_a_given_start():
    assert beam_search(trap, steps=1, width=2, start=(1,))[0][0] == (1, 1)


def test_length_power_lets_longer_sequences_win():
    # Stop (0) at once with 0.5, or go on with 0.5 and then stop with 0.8.
    def model(sequence):
        return np.log([0.5, 0.5] if not sequence else [0.8, 0.2])

    assert beam_search(model, 4, 4, end=0)[0][0] == (0,)
    sequence, score = beam_search(model, 4, 4, end=0, length_power=1)[0]
    assert sequence == (1, 0)
    assert score == pytest.approx(np.log(0.4))  # the score is always the plain log chance


def test_impossible_sequences_are_left_out():
    def model(sequence):
        return np.array([0.0, -np.inf])

    assert beam_search(model, 3, 5) == [((0, 0, 0), 0.0)]


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        beam_search(trap, steps=0, width=1)
    with pytest.raises(ValueError):
        beam_search(trap, steps=1, width=0)
