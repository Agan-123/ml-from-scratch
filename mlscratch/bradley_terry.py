"""Bradley-Terry: who is the strongest, if not everybody has played against everybody?

Counting wins is not fair: one player beat three beginners, another lost twice against the
champion. And some pairs never met. Yet if A mostly beats B, and B mostly beats C, we can
guess how A would do against C.

Give every player one number, a strength s above 0, and assume:

    chance that i beats j = s_i / (s_i + s_j)

Twice the strength means winning two games out of three. Now look for the strengths that make
the games which really happened as likely as possible. Start with 1 for everybody and repeat:

    s_i = wins of i / sum over all games of i of 1 / (s_i + s_opponent)

The sum is large if the opponents were weak, so wins against them count for less. Each round
makes the games more likely, until nothing changes (Zermelo found this in 1929, for chess).

Only the ratios matter, so strengths_ holds logarithms with a mean of 0. Seen like this, it is
logistic regression: the log odds of a win are the difference between two strengths.

Somebody who won every game would get an endless strength, because no number is high enough.
The same happens if a whole group never lost against the others. prior solves both: it acts as
if everybody had also won and lost that many games against an invisible average player. It also
keeps a player with one lucky win from jumping to the top.

The model knows only one kind of strength. It cannot describe rock, paper and scissors, where
each beats one and loses to the other: there all three come out equal.
"""

import numpy as np


class BradleyTerry:
    def __init__(self, prior=0.0, max_rounds=100_000, tol=1e-10):
        if prior < 0:
            raise ValueError("prior cannot be below 0")
        self.prior = prior
        self.max_rounds = max_rounds
        self.tol = tol

    def fit(self, winners, losers, n_players=None):
        """Game number g was won by player winners[g] against losers[g]. Players are 0, 1, 2 ..."""
        winners, losers = np.asarray(winners, dtype=int), np.asarray(losers, dtype=int)
        if winners.shape != losers.shape or winners.ndim != 1 or len(winners) == 0:
            raise ValueError("winners and losers must be two lists of the same length")
        if np.any(winners == losers):
            raise ValueError("nobody can play against themselves")
        n = max(winners.max(), losers.max()) + 1 if n_players is None else n_players
        beat = np.zeros((n, n))
        np.add.at(beat, (winners, losers), 1)
        if self.prior == 0 and not _all_connected(beat > 0):
            raise ValueError("some players never lost to, or never met, the others. Use prior above 0")

        games, wins = beat + beat.T, beat.sum(axis=1)
        strength = np.ones(n)
        for _ in range(self.max_rounds):
            # The invisible average player has strength 1.
            weight = (games / (strength[:, None] + strength)).sum(axis=1) + 2 * self.prior / (strength + 1)
            new = (wins + self.prior) / weight
            if self.prior == 0:
                new /= np.exp(np.mean(np.log(new)))
            change = np.max(np.abs(np.log(new / strength)))
            strength = new
            if change < self.tol:
                break
        self.strengths_ = np.log(strength) - np.mean(np.log(strength))
        return self

    def predict_proba(self, first, second):
        """The chance that first beats second. Both can be lists."""
        gap = self.strengths_[np.asarray(first)] - self.strengths_[np.asarray(second)]
        return 1 / (1 + np.exp(-gap))


def _all_connected(beat):
    """Can you get from every player to every other one by walking from winners to losers?"""
    reach = beat | np.eye(len(beat), dtype=bool)
    for _ in range(int(np.ceil(np.log2(max(len(beat), 2))))):
        reach = (reach.astype(float) @ reach) > 0  # twice as many steps each time
    return bool(reach.all())
