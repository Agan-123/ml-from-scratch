from functools import lru_cache

import numpy as np
import pytest

from mlscratch.tree_search import TicTacToe, tree_search


@lru_cache(maxsize=None)
def true_value(board, player):
    """How the game ends if nobody makes a mistake, by trying everything."""
    game = TicTacToe(board, player)
    result = game.result()
    if result is not None:
        return result
    values = [true_value(after.board, after.player) for after in map(game.play, game.moves())]
    return max(values) if player == 1 else min(values)


def random_position(rng):
    """A game that is still going on, after 1 to 6 random moves."""
    while True:
        game = TicTacToe()
        for _ in range(rng.integers(1, 7)):
            if game.result() is None:
                game = game.play(rng.choice(game.moves()))
        if game.result() is None:
            return game


def test_never_gives_anything_away_with_enough_rounds():
    rng = np.random.default_rng(0)
    for seed in range(30):
        game = random_position(rng)
        after = game.play(tree_search(game, 2000, seed=seed)[0])
        assert true_value(after.board, after.player) == true_value(game.board, game.player)


@pytest.mark.parametrize("drawing, move", [
    ("XX. OO. ...", 2),  # X wins at once
    ("XX. O.. ...", 2),  # O must block
    ("XX. OO. X..", 5),  # O wins, which is better than blocking
])
def test_sees_what_is_urgent(drawing, move):
    assert tree_search(TicTacToe.read(drawing), 500)[0] == move


def test_good_play_from_both_sides_is_a_draw():
    game, turn = TicTacToe(), 0
    while game.result() is None:
        game = game.play(tree_search(game, 2000, seed=turn)[0])
        turn += 1
    assert game.result() == 0


def test_hardly_ever_loses_against_luck():
    rng = np.random.default_rng(1)
    results = []
    for number in range(20):
        game, me = TicTacToe(), 1 if number % 2 else -1
        while game.result() is None:
            move = tree_search(game, 200, seed=number)[0] if game.player == me else rng.choice(game.moves())
            game = game.play(move)
        results.append(game.result() * me)
    assert results.count(-1) == 0
    assert results.count(1) >= 15


def test_every_round_visits_one_first_move():
    _, visits = tree_search(TicTacToe(), 300)
    assert sum(visits.values()) == 300
    assert list(visits) == list(range(9))


def test_the_rules():
    assert TicTacToe.read("XXX OO. ...").result() == 1
    assert TicTacToe.read("XOX XOO OXX").result() == 0
    assert TicTacToe.read("X.. ... ...").player == -1
    with pytest.raises(ValueError):
        TicTacToe.read("X.. ... ...").play(0)
    with pytest.raises(ValueError):
        tree_search(TicTacToe.read("XXX OO. ..."))
    with pytest.raises(ValueError):
        tree_search(TicTacToe(), 0)
