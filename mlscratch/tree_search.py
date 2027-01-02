"""Monte Carlo tree search: find a good move by playing many random games to the end.

To choose a move, you would like to know how the game ends if you make it. In a small game you
can try everything. In a large one you cannot, and it is hard to say who is ahead in the middle
of a game. But it is easy to say who won at the end. So play to the end, with random moves,
many times, and see which first move wins most often.

Purely random games are a poor guide, because the opponent is not that stupid. So remember what
happened in a tree, and use it to play the first moves better and better. Each round:

    1. Select   walk down the tree, always to the move with the best score (see below)
    2. Expand   at the first place with a move that was never tried, try it
    3. Play     finish the game from there with random moves
    4. Go back  tell every place on the way who won

Which move has the best score? The same question as in bandits.py, with the same answer, the
upper confidence bound:

    share of games won + explore * sqrt(log(visits of this place) / visits of the move)

Each player uses the share of games that this player won. So good moves are looked at more and
more often, for both sides, and the random games matter less and less.

At the end, take the move that was visited most, not the one with the highest share: that
could be a move that was tried twice and was lucky.

It needs no knowledge of the game except its rules. Given enough rounds it finds the best move.
With few rounds it can walk into a trap: a move that looks good in most games, but that has a
single strong answer. AlphaGo Zero put a neural network in the place of the random games.

A game is any object with: player (1 or -1, whose turn it is), moves(), play(move), which gives
a new game, and result(): None while it goes on, then 1, -1 or 0 for a draw.
"""

import numpy as np


class TicTacToe:
    """Three in a row on a board of 9 squares, numbered 0 to 8. Player 1 is X, and starts."""

    LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))

    def __init__(self, board=(0,) * 9, player=1):
        self.board, self.player = tuple(board), player

    @classmethod
    def read(cls, text):
        """A board from a drawing such as "XO. .X. ..O". X and O take turns, so X is next if equal."""
        board = [{"X": 1, "O": -1, ".": 0}[c] for c in text if not c.isspace()]
        return cls(board, 1 if sum(board) == 0 else -1)

    def moves(self):
        return [i for i, square in enumerate(self.board) if square == 0]

    def play(self, move):
        if self.board[move] != 0:
            raise ValueError("this square is taken")
        return TicTacToe(self.board[:move] + (self.player,) + self.board[move + 1 :], -self.player)

    def result(self):
        for a, b, c in self.LINES:
            if self.board[a] != 0 and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None if 0 in self.board else 0


class _Place:
    def __init__(self, game, before=None):
        self.game, self.before = game, before
        self.result = game.result()
        self.untried = list(game.moves()) if self.result is None else []
        self.after = {}  # move -> place
        self.visits = 0
        self.won = 0.0  # by the player who moved here. A draw counts half


def tree_search(game, rounds=1000, explore=1.4, seed=0):
    """Return the best move, and how often each move was visited."""
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    root = _Place(game)
    if root.result is not None:
        raise ValueError("the game is over")
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        place = root
        while not place.untried and place.after:
            log_visits = np.log(place.visits)
            place = max(place.after.values(),
                        key=lambda p: p.won / p.visits + explore * np.sqrt(log_visits / p.visits))
        if place.untried:
            move = place.untried.pop(rng.integers(len(place.untried)))
            place.after[move] = _Place(place.game.play(move), place)
            place = place.after[move]

        end, result = place.game, place.result
        while result is None:
            moves = end.moves()
            end = end.play(moves[rng.integers(len(moves))])
            result = end.result()

        while place is not None:
            place.visits += 1
            moved_here = -place.game.player
            place.won += (1 + result * moved_here) / 2
            place = place.before
    visits = {move: place.visits for move, place in sorted(root.after.items())}
    return max(visits, key=visits.get), visits
