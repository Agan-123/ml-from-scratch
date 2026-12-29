"""Contextual bandits: choose a machine when every round comes with a hint.

In bandits.py one machine is the best one, for ever. Often it depends. Which headline
should a reader see? That depends on the reader: sports for one, politics for another.
So before every choice you get a hint, a list of numbers x that describes the round. Then
you choose a machine and see its reward, but never what the others would have paid.

Suppose that the mean reward of every machine is linear in the hint:

    mean reward of machine m = weights_m . x

Then each machine is a ridge regression (ridge.py) on the rounds in which it was played.
Besides a guess, it also gives a doubt. With

    A = identity + sum of x x.T over the rounds of this machine
    b = sum of reward * x over the same rounds

    guess = x . inverse(A) @ b
    doubt = sqrt(x . inverse(A) @ x)

The doubt is large if the machine has not yet been played with hints like this one. It
does not matter how often it was played with other hints. From here on, the strategies
are the same as in bandits.py:

    explore sometimes   the best guess, but any machine once in a while
    upper confidence    the highest guess + width * doubt. This is known as LinUCB
    Thompson sampling   draw a number for every machine from a bell curve around its
                        guess, with a spread in step with its doubt. The highest wins

There is no need to invert A again after every round. If x x.T is added to A, the inverse
changes in a simple way, found by Sherman and Morrison:

    v = inverse(A) @ x,   new inverse = inverse(A) - v v.T / (1 + x . v)

A strategy that does not look at the hint can only find the machine that is best on
average. Its regret keeps growing in a straight line, however long it plays.
"""

import numpy as np


class LinearBeliefs:
    """What is known about every machine in every run: a ridge regression for each."""

    def __init__(self, runs, machines, size):
        self.inverse = np.tile(np.eye(size), (runs, machines, 1, 1))
        self.b = np.zeros((runs, machines, size))
        self._runs = np.arange(runs)

    def guess(self, hints):
        """The guessed reward and the doubt, with a row per run and a column per machine."""
        v = np.einsum("rmij,rj->rmi", self.inverse, hints)
        return np.einsum("rmi,rmi->rm", v, self.b), np.sqrt(np.einsum("rmi,ri->rm", v, hints))

    def learn(self, machine, hints, rewards):
        """Add one round: the machine that each run chose, and what it paid."""
        chosen = self.inverse[self._runs, machine]
        v = np.einsum("rij,rj->ri", chosen, hints)
        shrink = 1 + np.einsum("ri,ri->r", v, hints)
        self.inverse[self._runs, machine] = chosen - v[:, :, None] * v[:, None, :] / shrink[:, None, None]
        self.b[self._runs, machine] += rewards[:, None] * hints


# A strategy gets the guesses and the doubts, and returns the machine for every run.


class ExploreSometimes:
    def __init__(self, explore=0.1):
        if not 0 <= explore <= 1:
            raise ValueError("explore must be between 0 and 1")
        self.explore = explore

    def choose(self, guess, doubt, rng):
        by_luck = rng.integers(guess.shape[1], size=len(guess))
        return np.where(rng.random(len(guess)) < self.explore, by_luck, guess.argmax(axis=1))


class UpperConfidenceBound:
    def __init__(self, width=1.0):
        if width < 0:
            raise ValueError("width must be 0 or more")
        self.width = width

    def choose(self, guess, doubt, rng):
        return (guess + self.width * doubt).argmax(axis=1)


class ThompsonSampling:
    """spread should be about the spread of the noise in the rewards."""

    def __init__(self, spread=1.0):
        if spread < 0:
            raise ValueError("spread must be 0 or more")
        self.spread = spread

    def choose(self, guess, doubt, rng):
        return rng.normal(guess, self.spread * doubt).argmax(axis=1)


def play_with_hints(weights, strategy, rounds=1000, runs=50, noise=0.5, look=True, seed=0):
    """Let a strategy play, in independent runs. weights has a row for every machine.

    Hints are drawn from the standard bell curve, and a reward is weights_m . hint plus
    noise. With look=False the strategy gets the number 1 instead of the hint, so it
    can only learn the mean reward of each machine.

    Returns the regret[run, round]: what the choices so far cost, compared with playing
    the machine that is best for each hint.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError("weights must have a row for every machine and a column for every number in a hint")
    rng = np.random.default_rng(seed)
    machines, size = weights.shape
    beliefs = LinearBeliefs(runs, machines, size if look else 1)
    lost = np.zeros((runs, rounds))
    for r in range(rounds):
        hints = rng.normal(size=(runs, size))
        seen = hints if look else np.ones((runs, 1))
        machine = strategy.choose(*beliefs.guess(seen), rng)
        means = hints @ weights.T
        paid = means[np.arange(runs), machine]
        beliefs.learn(machine, seen, paid + rng.normal(0, noise, runs))
        lost[:, r] = means.max(axis=1) - paid
    return lost.cumsum(axis=1)
