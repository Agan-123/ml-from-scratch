"""The Kalman filter: follow something that moves, from noisy readings.

A phone wants to know where it is. Every second it gets a position that is some metres
off. The mean of all readings is no good, because the phone moves. The last reading
alone is noisy. The filter combines two sources: where the phone should be by now, going
by its last position and speed, and what the new reading says.

The hidden state is a list of numbers, such as position and speed. Two rules describe
the world, both with noise from a bell curve:

    state now = move @ state before + luck with covariance move_noise
    reading   = see @ state now + luck with covariance see_noise

The filter keeps a belief about the state: a mean and a covariance, which says how
unsure it is. Every new reading takes two steps.

    1. Predict. Move the belief forward. This makes it less sure:
           mean = move @ mean
           cov  = move @ cov @ move.T + move_noise

    2. Correct. Compare the reading with what was expected, and go part of the way:
           gain = cov @ see.T @ inverse(see @ cov @ see.T + see_noise)
           mean = mean + gain @ (reading - see @ mean)
           cov  = cov - gain @ see @ cov

The gain says whom to trust. If the belief is vague and the reading is exact, it is
large, and the reading wins. If the reading is noisy, it is small. Nobody has to tune
it: it follows from the two kinds of noise.

The speed is never measured. But the covariance knows that a phone further on than
expected is probably also faster than expected, so the reading corrects the speed too.

A missing reading (nan) is no trouble. Skip the second step, and the belief moves on and
gets less sure.

The filter only uses the past. When all readings are in, you can do better: a later
reading also tells something about earlier states. smooth() walks backwards through the
beliefs and passes this on.

This is the same idea as the hidden Markov model (hidden_markov.py), with numbers instead
of a few named states. If the two rules are true, no other method has a smaller mean
squared error.
"""

import numpy as np


class KalmanFilter:
    """start_mean and start_cov are the belief before the first reading."""

    def __init__(self, move, see, move_noise, see_noise, start_mean, start_cov):
        self.move, self.see, self.move_noise, self.see_noise, self.start_cov = (
            np.atleast_2d(np.asarray(m, dtype=float)) for m in (move, see, move_noise, see_noise, start_cov))
        self.start_mean = np.atleast_1d(np.asarray(start_mean, dtype=float))
        d, m = len(self.start_mean), len(self.see)
        if self.see.shape != (m, d) or self.see_noise.shape != (m, m) or any(
                a.shape != (d, d) for a in (self.move, self.move_noise, self.start_cov)):
            raise ValueError("the sizes of the tables do not fit together")

    def _run(self, readings):
        """The belief at every time, before and after its reading, and the log likelihood."""
        readings = np.asarray(readings, dtype=float)
        if readings.ndim == 1:
            readings = readings[:, None]
        mean, cov = self.start_mean, self.start_cov
        before, after, log_likelihood = [], [], 0.0
        for t, reading in enumerate(readings):
            if t:
                mean, cov = self.move @ mean, self.move @ cov @ self.move.T + self.move_noise
            before.append((mean, cov))
            if not np.isnan(reading).any():
                surprise = reading - self.see @ mean
                expected = self.see @ cov @ self.see.T + self.see_noise  # how large a surprise is normal
                gain = np.linalg.solve(expected, self.see @ cov).T
                mean, cov = mean + gain @ surprise, cov - gain @ self.see @ cov
                log_likelihood -= (surprise @ np.linalg.solve(expected, surprise)
                                   + np.linalg.slogdet(2 * np.pi * expected)[1]) / 2
            after.append((mean, cov))
        return before, after, float(log_likelihood)

    def filter(self, readings):
        """The mean and the covariance of the state at every time, from the readings so far.

        readings has a row for every time. A row with a nan counts as missing.
        """
        means, covs = zip(*self._run(readings)[1])
        return np.array(means), np.array(covs)

    def smooth(self, readings):
        """The same, but from all readings, also the later ones."""
        before, after, _ = self._run(readings)
        beliefs = [after[-1]]
        for t in reversed(range(len(after) - 1)):
            (mean, cov), (guess, guess_cov) = after[t], before[t + 1]
            # How far to go back along with the correction of the next state.
            share = np.linalg.solve(guess_cov, self.move @ cov).T
            next_mean, next_cov = beliefs[-1]
            beliefs.append((mean + share @ (next_mean - guess), cov + share @ (next_cov - guess_cov) @ share.T))
        means, covs = zip(*beliefs[::-1])
        return np.array(means), np.array(covs)

    def log_likelihood(self, readings):
        """How well the rules fit the readings. Higher is better, so it can choose the noises."""
        return self._run(readings)[2]


def constant_speed(push, see_noise, start_spread=100.0):
    """A filter for a position that is read once per time step, with a speed that changes slowly.

    push is the spread of the random change of the speed in one step, and see_noise the
    spread of the error of a reading. start_spread says how little is known at the start.
    """
    # A push in the middle of a step changes the position half as much as the speed.
    effect = np.array([[0.5], [1.0]])
    return KalmanFilter(move=[[1, 1], [0, 1]], see=[[1, 0]], move_noise=push**2 * effect @ effect.T,
                        see_noise=[[see_noise**2]], start_mean=[0, 0], start_cov=start_spread**2 * np.eye(2))
