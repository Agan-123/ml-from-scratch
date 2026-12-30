"""Survival curves: how long things last, when some have not ended yet.

How long does a light bulb last? You switch on 100 bulbs and watch for a year. 40 burn
out, and you know how long each of them lasted. The other 60 still work. For them you only
know "longer than a year". This is called censoring, and it happens everywhere: patients
move away, customers have not left yet.

There are two tempting mistakes. Leave the 60 out, and only the bad bulbs are counted.
Pretend that they burned out today, and they are cut short. Both make bulbs look worse than
they are.

Kaplan and Meier (1958) found a way to use exactly what is known. Go through the times at
which something ended. Each time, ask only about the things that were still being watched:

    share that got through = 1 - ended now / still watched just before

The chance to last beyond time t is the product of these shares for all times up to t. A
bulb that left early counts as watched until it left, and then drops out of the question.

This has one condition: leaving must say nothing about what comes next. If patients stop
coming because they feel worse, the curve is too hopeful, and the data cannot show it.

How sure is the curve? Greenwood's formula gives its spread:

    spread = survival * sqrt(sum(ended / (watched * (watched - ended))))

Near 0 and 1, survival plus and minus some spreads would leave the possible values. So the
range is made for log(-log(survival)), which may be any number, and then turned back.

log_rank compares two groups. At every time at which something ended, it asks how many of
these ends you would expect in the first group, if the groups did not differ: the same share
as the group has among those still watched. In the end it compares the sum with what really
happened. To see if the difference could be luck, it shuffles who belongs to which group,
and counts how often that gives a difference as large.
"""

import numpy as np


def _check(times, ended):
    times = np.asarray(times, dtype=float)
    ended = np.ones(len(times), dtype=bool) if ended is None else np.asarray(ended)
    if times.ndim != 1 or len(times) == 0 or not (times >= 0).all():
        raise ValueError("times must be a list of at least one number, none below 0")
    if ended.shape != times.shape or not np.isin(ended, [0, 1]).all():
        raise ValueError("ended must have a 1 or a 0 for every time")
    return times, ended.astype(bool)


class KaplanMeier:
    """After fit, survival_ is the height of the curve from each of times_ on."""

    def fit(self, times, ended=None):
        """times says how long each thing was watched. ended is 1 if it ended then, and 0 if
        it was still going on. Without ended, everything did."""
        times, ended = _check(times, ended)
        self.times_ = np.unique(times[ended])
        self.watched_ = np.sum(times >= self.times_[:, None], axis=1)
        self.ended_ = np.sum(times[ended] == self.times_[:, None], axis=1)
        left = self.watched_ - self.ended_
        self.survival_ = np.cumprod(left / self.watched_)
        # If nothing is left, the curve is at 0, and the sum would divide by 0.
        parts = np.divide(self.ended_, self.watched_ * left, out=np.zeros(len(left)), where=left > 0)
        self._unsure = np.sqrt(np.cumsum(parts))
        self.spread_ = self.survival_ * self._unsure
        return self

    def _at(self, values, t, before):
        """The value at time t of something that changes at times_ only."""
        return np.concatenate([[before], values])[np.searchsorted(self.times_, t, side="right")]

    def predict(self, t):
        """The chance to last longer than each time in t.

        After the last time that was watched this is only a guess: the curve stays flat."""
        return self._at(self.survival_, t, 1.0)

    def range_at(self, t):
        """The low and the high end of a 95 % range for the curve at each time in t."""
        survival, unsure = self._at(self.survival_, t, 1.0), self._at(self._unsure, t, 0.0)
        inside = (survival > 0) & (survival < 1)
        steps = 1.96 * unsure[inside] / -np.log(survival[inside])
        low, high = survival.copy(), survival.copy()
        low[inside] = survival[inside] ** np.exp(steps)
        high[inside] = survival[inside] ** np.exp(-steps)
        return low, high

    def median(self):
        """The first time at which half or fewer are left. Infinite if that never happens."""
        below = self.times_[self.survival_ <= 0.5 + 1e-12]
        return float(below[0]) if len(below) else np.inf


def log_rank(times_a, ended_a, times_b, ended_b, shuffles=1000, seed=0):
    """Do two groups last equally long? Returns a score and a chance.

    The score is 0 if the groups behave the same, and grows with the difference. The chance
    says how often groups made by luck differ at least as much: a small one, such as 0.01,
    speaks against luck.
    """
    (times_a, ended_a), (times_b, ended_b) = _check(times_a, ended_a), _check(times_b, ended_b)
    times, ended = np.concatenate([times_a, times_b]), np.concatenate([ended_a, ended_b])
    moments = np.unique(times[ended])[:, None]
    watched, ends = times >= moments, (times == moments) & ended  # a row for each moment
    n, d = watched.sum(axis=1), ends.sum(axis=1)

    def score(in_a):
        share = watched @ in_a / n
        surprise = np.sum(ends @ in_a - d * share)
        # How much the number of ends in the group moves by luck, at each moment.
        luck = np.sum(d * share * (1 - share) * (n - d) / np.maximum(n - 1, 1))
        return surprise**2 / luck if luck > 0 else 0.0

    in_a = np.repeat([1.0, 0.0], [len(times_a), len(times_b)])
    found = score(in_a)
    rng = np.random.default_rng(seed)
    as_large = sum(score(rng.permutation(in_a)) >= found - 1e-9 for _ in range(shuffles))
    # The groups as they are count as one of the ways, so the chance is never exactly 0.
    return float(found), (as_large + 1) / (shuffles + 1)
