"""Particle filter: follow something that moves when the rules are not straight lines.

The Kalman filter (kalman.py) keeps its belief as one bell curve. That is exact if every
rule is a sum of weighted numbers plus noise. But say you only hear how far away a radio
post is. Then you may be on this side of it or on the other, and no single bell curve can
say "one of these two places, and nowhere in between".

A particle filter keeps its belief as a crowd of guesses, the particles. Where there are
many, the thing probably is. For every new reading:

    1. Move every particle by the rule, each with its own random luck.
    2. Weigh every particle: how likely is this reading, if the particle is right?
    3. If a few particles have nearly all the weight, draw a new crowd from the old one.
       Good guesses are copied, and bad ones disappear.

Step 3 is needed, because otherwise after a while one particle has all the weight and the
others are wasted work. It also loses something, because copies are not new ideas. So it
is only done when the useful number of particles, 1 / sum(weights ** 2), falls below half.

The rules can be any code that you can write down. The price is time, and luck: the answer
is a little different with every seed, and gets better with more particles. With many
hidden numbers, more than about 5, you would need far too many of them.

If the rules are straight lines, use the Kalman filter. It is exact, and much faster.
"""

import numpy as np


def draw_evenly(weights, rng):
    """Draw len(weights) places, each as often as its weight says.

    One random number is used for all: like a wheel with evenly spaced pointers, spun
    once. So a weight of 2 / n gives exactly 2 copies, and not 0 or 5 by bad luck.
    """
    n = len(weights)
    pointers = (rng.random() + np.arange(n)) / n
    ends = np.cumsum(weights)
    return np.searchsorted(ends / ends[-1], pointers, side="right")


class ParticleFilter:
    """The world is described by three functions. x has one row per particle.

    start(n, rng)       n particles from what is known before the first reading
    move(x, t, rng)     where they are at time t, one step later, with their luck
    fit(reading, x, t)  for every particle, the logarithm of how likely the reading is
    """

    def __init__(self, start, move, fit, n=1000, seed=0):
        if n < 1:
            raise ValueError("n must be at least 1")
        self.start = start
        self.move = move
        self.fit = fit
        self.n = n
        self.seed = seed

    def filter(self, readings):
        """The mean and the spread of the state at every time, from the readings so far.

        A reading with a nan counts as missing. Afterwards particles_ and weights_ hold
        the last crowd, and log_likelihood_ says how well the rules fit the readings.
        """
        rng = np.random.default_rng(self.seed)
        x = np.asarray(self.start(self.n, rng), dtype=float)
        weights = np.full(self.n, 1 / self.n)
        means, spreads, self.log_likelihood_ = [], [], 0.0
        for t, reading in enumerate(readings):
            if t:
                if 1 / np.sum(weights**2) < self.n / 2:
                    x, weights = x[draw_evenly(weights, rng)], np.full(self.n, 1 / self.n)
                x = self.move(x, t, rng)
            if not np.isnan(reading).any():
                fit = np.asarray(self.fit(reading, x, t), dtype=float)
                top = fit.max()
                if top == -np.inf:
                    raise ValueError(f"no particle can explain the reading at time {t}: use more, or allow more noise")
                # Taking the largest off first keeps the exponentials from all becoming 0.
                weights = weights * np.exp(fit - top)
                self.log_likelihood_ += float(top + np.log(weights.sum()))
                weights = weights / weights.sum()
            means.append(weights @ x)
            spreads.append(np.sqrt(weights @ (x - means[-1]) ** 2))
        self.particles_, self.weights_ = x, weights
        return np.array(means), np.array(spreads)
