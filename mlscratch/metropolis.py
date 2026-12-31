"""Metropolis sampling: draw from a belief when you can only compare two places.

After seeing some data, how likely is each possible answer? Bayes' rule gives a formula, but
only up to a factor: to know the factor you would have to add up over all possible answers,
and with several unknown numbers there are far too many. So you can say "this answer is
twice as likely as that one", but not how likely either of them is.

Metropolis and others (1953) saw that comparing is enough. Go for a walk:

    1. Propose a random step from where you are.
    2. If the new place is more likely, go there.
    3. If it is less likely, go there with chance new / old. Otherwise stay, and count the
       old place once more.

The factor cancels in new / old. In the long run, the walk spends its time in each area
exactly as the belief says. So the places it visited are draws from the belief, and any
question becomes counting: what is the mean, how often is it above 0?

There are two things to watch.

The start may be in an unlikely area. Throw away the first part of the walk.

Neighbours in the walk are alike, so 10 000 rows say less than 10 000 independent draws.
effective_size tells how many independent draws they are worth. The step size decides this.
Tiny steps are nearly always taken, but get nowhere. Huge steps nearly always land in an
unlikely place, so the walk stands still. A common rule is to aim for 20 % to 50 % of the
steps taken.

If the belief has two peaks far apart, the walk may never find the second one, and nothing
in the numbers will tell you. Start from several places and compare.
"""

import numpy as np


def metropolis(log_chance, start, steps=10_000, step_size=1.0, seed=0):
    """Return the places visited, one row per step, and the share of steps that were taken.

    log_chance takes a place, an array of numbers, and returns the logarithm of how likely
    it is. Any constant may be missing. For impossible places it returns -np.inf.
    step_size is the spread of a step: one number, or one for each number in the place.
    """
    if steps < 1 or not np.all(np.asarray(step_size) > 0):
        raise ValueError("steps must be at least 1 and step_size above 0")
    place = np.array(start, dtype=float)
    now = log_chance(place)
    if not now > -np.inf:
        raise ValueError("the start must be a possible place")
    rng = np.random.default_rng(seed)
    chain, taken = np.empty((steps, len(place))), 0
    for t in range(steps):
        proposal = place + rng.normal(size=len(place)) * step_size
        there = log_chance(proposal)
        # 1 - random() is never 0, so the logarithm is always a number.
        if np.log(1 - rng.random()) < there - now:
            place, now = proposal, there
            taken += 1
        chain[t] = place
    return chain, taken / steps


def effective_size(values):
    """How many independent draws a walk is worth, for one of its columns.

    If each value is like the one before, and the one before that, there is less news in it:

        n / (1 + 2 * (correlation at distance 1 + at distance 2 + ...))

    Far apart, the measured correlations are only noise. So the sum is taken in pairs, and
    stops at the first pair that is not above 0.
    """
    values = np.asarray(values, dtype=float)
    n, centred = len(values), values - np.mean(values)
    if not centred.any():
        return 1.0
    # The correlations at all distances at once. The zeros keep the end from meeting the start.
    waves = np.fft.rfft(centred, 2 * n)
    products = np.fft.irfft(np.abs(waves) ** 2)[:n]
    correlation = products / products[0]
    pairs = correlation[: n // 2 * 2].reshape(-1, 2).sum(axis=1)
    noise = np.flatnonzero(pairs <= 0)
    total = pairs[: noise[0]].sum() if len(noise) else pairs.sum()
    # The pairs include distance 0, which is 1, so 1 + 2 * (the rest) is 2 * total - 1.
    return float(np.clip(n / max(2 * total - 1, 1 / n), 1, n))
