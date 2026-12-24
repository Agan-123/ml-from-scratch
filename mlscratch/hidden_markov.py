"""Hidden Markov model: guess a hidden story from the clues it leaves.

Say a friend tells you every day whether they walked, shopped or stayed in,
but never what the weather was. The weather is the hidden state. It follows
its own habits (a rainy day is often followed by another one), and each kind
of weather makes some activities more likely. Three tables describe it all:

    start[i]           the chance that the story begins in state i
    transition[i, j]   the chance that state i is followed by state j
    emission[i, k]     the chance that state i shows symbol k

"Markov" means that the next state depends only on the present one, not on
how it was reached. That is what makes the sums below possible: there are
states ** steps possible paths, far too many to try, but at every step it is
enough to keep one number per state.

Three questions, three methods:

    log_likelihood  How likely is this sequence? The forward algorithm: the
                    chance of being in state j now is the sum over every
                    state i before it, times the chance that j shows the
                    symbol we saw.
    viterbi         Which single path of states explains it best? The same
                    steps with "largest" in place of "sum", and a note of
                    where each largest value came from. Following the notes
                    from the end back to the start gives the path.
    state_chances   How sure are we of the state at each step? The forward
                    pass knows the past, and a backward pass from the end
                    knows the future. Their product knows both.

When the tables are not known, fit learns them from sequences of symbols alone.

A product of many chances soon becomes too small for a computer to store.
The forward pass therefore rescales to a sum of 1 at every step and remembers
the factors, and Viterbi adds logarithms instead of multiplying.
"""

import numpy as np


def _chances(table, name):
    """Check that every row is a set of chances that add up to 1."""
    table = np.asarray(table, dtype=float)
    if np.any(table < 0) or not np.allclose(table.sum(axis=-1), 1):
        raise ValueError(f"every row of {name} must be chances that add up to 1")
    return table


class HiddenMarkovModel:
    """States and symbols are numbers: 0, 1, 2 and so on."""

    def __init__(self, start, transition, emission):
        self.start = _chances(start, "start")
        self.transition = _chances(transition, "transition")
        self.emission = _chances(emission, "emission")
        n = len(self.start)
        if self.transition.shape != (n, n) or self.emission.ndim != 2 or len(self.emission) != n:
            raise ValueError("the three tables must have the same number of states")

    def _check(self, seen):
        seen = np.asarray(seen)
        if seen.ndim != 1 or len(seen) == 0:
            raise ValueError("a sequence needs at least one symbol")
        if not np.isin(seen, np.arange(self.emission.shape[1])).all():
            raise ValueError("the sequence has a symbol that the model does not know")
        return seen.astype(int)

    def _forward(self, seen):
        """Row t: the chance of each state at step t, given the symbols up to t.

        scales[t] is the chance of symbol t given the symbols before it, so
        the product of all scales is the chance of the whole sequence.
        """
        alpha, scales = np.zeros((len(seen), len(self.start))), np.zeros(len(seen))
        before = self.start
        for t, symbol in enumerate(seen):
            now = before * self.emission[:, symbol]
            scales[t] = now.sum()
            if scales[t] == 0:
                raise ValueError("this sequence is impossible for the model")
            alpha[t] = now / scales[t]
            before = alpha[t] @ self.transition
        return alpha, scales

    def _backward(self, seen, scales):
        """Row t: how well each state at step t explains the symbols after t."""
        beta = np.ones((len(seen), len(self.start)))
        for t in range(len(seen) - 2, -1, -1):
            beta[t] = self.transition @ (self.emission[:, seen[t + 1]] * beta[t + 1]) / scales[t + 1]
        return beta

    def log_likelihood(self, seen):
        """The logarithm of the chance of seeing exactly this sequence."""
        return float(np.log(self._forward(self._check(seen))[1]).sum())

    def state_chances(self, seen):
        """Row t: the chance of each state at step t, given the whole sequence."""
        seen = self._check(seen)
        alpha, scales = self._forward(seen)
        return alpha * self._backward(seen, scales)

    def viterbi(self, seen):
        """The most likely path of states, and the logarithm of its chance."""
        seen = self._check(seen)
        with np.errstate(divide="ignore"):  # log(0) is minus infinity: impossible
            start, transition, emission = map(np.log, (self.start, self.transition, self.emission))
        best = start + emission[:, seen[0]]
        came_from = np.zeros((len(seen), len(start)), dtype=int)
        for t in range(1, len(seen)):
            options = best[:, None] + transition  # [i, j]: the best path to i, then a step to j
            came_from[t] = options.argmax(axis=0)
            best = options.max(axis=0) + emission[:, seen[t]]
        if best.max() == -np.inf:
            raise ValueError("this sequence is impossible for the model")
        path = np.zeros(len(seen), dtype=int)
        path[-1] = best.argmax()
        for t in range(len(seen) - 1, 0, -1):
            path[t - 1] = came_from[t, path[t]]
        return path, float(best.max())

    def fit(self, sequences, max_steps=100, tol=1e-3):
        """Improve the three tables with the Baum-Welch algorithm.

        If the hidden states were known, learning would be plain counting: how
        often does state i follow state j, and how often does it show symbol k?
        They are not known, so each step

            1. uses the present tables to work out the chance of every state
               and of every move between states, at every position;
            2. counts with those chances in place of whole numbers, and turns
               the counts into new tables.

        This is expectation maximisation, as in gaussian_mixture.py. No step
        makes the sequences less likely, but it only climbs the nearest hill,
        so the tables the model starts with matter. Do not start with equal
        rows: states that look the same get the same counts and never become
        different. A chance of exactly 0 also stays 0 for ever.

        Stops when a step adds less than tol to the log-likelihood, which is
        kept in log_likelihoods_.
        """
        sequences = [self._check(seen) for seen in sequences]
        if not sequences:
            raise ValueError("at least one sequence is needed")
        self.log_likelihoods_ = []
        for step in range(max_steps + 1):
            first, moves, shown = (np.zeros_like(t) for t in (self.start, self.transition, self.emission))
            total = 0.0
            for seen in sequences:
                alpha, scales = self._forward(seen)
                beta = self._backward(seen, scales)
                total += float(np.log(scales).sum())
                states = alpha * beta
                first += states[0]
                np.add.at(shown.T, seen, states)
                # A move i -> j at step t: reach i, move, show the next symbol, explain the rest.
                after = self.emission[:, seen[1:]].T * beta[1:] / scales[1:, None]
                moves += self.transition * (alpha[:-1].T @ after)
            self.log_likelihoods_.append(total)
            if step == max_steps or (step and total - self.log_likelihoods_[-2] < tol):
                break
            self.start = first / first.sum()
            self.transition = self._shares(moves, self.transition)
            self.emission = self._shares(shown, self.emission)
        return self

    @staticmethod
    def _shares(counts, old):
        """Divide each row by its sum. A row with no counts keeps its old chances."""
        total = counts.sum(axis=1, keepdims=True)
        return np.where(total > 0, counts / np.where(total > 0, total, 1), old)

    def sample(self, steps, seed=0):
        """Make up a sequence with this model. Returns the states and the symbols."""
        rng = np.random.default_rng(seed)

        def draw(chances):
            # Lay the chances end to end from 0 to 1 and see where a random number falls.
            spot = np.searchsorted(chances.cumsum(), rng.random(), side="right")
            return min(spot, np.flatnonzero(chances)[-1])  # in case the sum rounds below 1

        states, seen = np.zeros(steps, dtype=int), np.zeros(steps, dtype=int)
        chances = self.start
        for t in range(steps):
            states[t] = draw(chances)
            seen[t] = draw(self.emission[states[t]])
            chances = self.transition[states[t]]
        return states, seen
