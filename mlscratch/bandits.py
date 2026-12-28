"""Bandits: which slot machine should you play next?

A row of slot machines (old ones are called one-armed bandits) stands in front
of you. Each pays 1 with its own fixed chance and 0 otherwise, and you do not
know the chances. Every play teaches you something about one machine, but costs
you a play on a better one. The same question comes up when you choose which
headline to show, or which treatment to give to the next patient.

It is the smallest problem where you must balance trying things out against
using what you know. Q-learning (q_learning.py) has the same trouble, but there
the actions also change where you are. Here nothing changes except what you know.

How well a strategy does is measured by its regret: how much you lost, on
average, compared with playing the best machine every time.

    explore sometimes   With a small fixed chance play any machine, and otherwise
                        the one with the best mean so far. It keeps wasting plays
                        at the same rate for ever, so its regret grows in a
                        straight line.

    upper confidence    Give every machine the benefit of the doubt. Play the one
    bound (UCB)         with the highest value of

                            mean so far + sqrt(2 * log(plays in total) / its plays)

                        The second part is large for a machine that was seldom
                        played. So a machine is played because it looks good, or
                        because little is known about it. Either way the play is
                        useful.

    Thompson sampling   Keep a belief about every machine: which chances fit the
                        wins and losses seen so far? Draw one chance from each
                        belief, and play the machine with the highest draw. A
                        machine is then played as often as you believe that it is
                        the best one.

If all chances are equally likely before the first play, the belief after w wins
and l losses is a Beta(w + 1, l + 1) curve. It starts flat, and gets narrower
around the true chance with every play.

For the last two, bad machines are played less and less often, so the regret
grows only like the logarithm of the number of plays.
"""

import numpy as np


def _best(values, rng):
    """The column with the highest value in every row. Ties are broken by luck."""
    top = values == values.max(axis=1, keepdims=True)
    return np.where(top, rng.random(values.shape), -1).argmax(axis=1)


def _means(wins, plays):
    """Wins per play. A machine that was never played counts as perfect, so it gets its turn."""
    return np.where(plays > 0, wins / np.maximum(plays, 1), np.inf)


# A strategy gets two tables, wins and plays, with a row for every run and a column
# for every machine. It returns the machine to play next in every run.


class ExploreSometimes:
    def __init__(self, explore=0.1):
        if not 0 <= explore <= 1:
            raise ValueError("explore must be between 0 and 1")
        self.explore = explore

    def choose(self, wins, plays, rng):
        by_luck = rng.integers(wins.shape[1], size=len(wins))
        return np.where(rng.random(len(wins)) < self.explore, by_luck, _best(_means(wins, plays), rng))


class UpperConfidenceBound:
    """width scales the benefit of the doubt. The proof that the regret stays small needs
    about 1. A smaller width often does better in practice, but takes more risk."""

    def __init__(self, width=1.0):
        if width < 0:
            raise ValueError("width must be 0 or more")
        self.width = width

    def choose(self, wins, plays, rng):
        total = np.maximum(plays.sum(axis=1, keepdims=True), 1)
        doubt = np.sqrt(2 * np.log(total) / np.maximum(plays, 1))
        return _best(_means(wins, plays) + self.width * doubt, rng)


class ThompsonSampling:
    def choose(self, wins, plays, rng):
        return rng.beta(wins + 1, plays - wins + 1).argmax(axis=1)


def play(chances, strategy, rounds=1000, runs=100, seed=0):
    """Let a strategy play for a number of rounds, and repeat it in independent runs.

    Returns the regret and the plays. regret[run, r] is what the choices up to
    round r cost, compared with always playing the best machine. It uses the
    true chances instead of the wins, because that leaves out a lot of luck.
    plays[run, machine] counts how often each machine was played.
    """
    chances = np.asarray(chances, dtype=float)
    if chances.ndim != 1 or not ((0 <= chances) & (chances <= 1)).all():
        raise ValueError("chances must be a list of numbers between 0 and 1")
    rng = np.random.default_rng(seed)
    wins, plays = np.zeros((2, runs, len(chances)))
    lost = np.zeros((runs, rounds))
    every_run = np.arange(runs)
    for r in range(rounds):
        machine = strategy.choose(wins, plays, rng)
        plays[every_run, machine] += 1
        wins[every_run, machine] += rng.random(runs) < chances[machine]
        lost[:, r] = chances.max() - chances[machine]
    return lost.cumsum(axis=1), plays
