"""Q-learning: find good behaviour by trying things out, with only rewards to go by.

Nobody tells the learner what the right action was, as in classification. It
walks through a world, sometimes gets a reward, and must work out which of its
earlier actions deserve the credit.

It keeps a table Q with one number for every state and action: the total
reward to expect after taking this action here and acting well from then on.
A reward that comes later counts a little less, by a factor `discount` per
step. After each step from state s with action a, giving `reward` and landing
in state s', there is a better guess for that number:

    better guess = reward + discount * max(Q[s'])
    Q[s, a]     += rate * (better guess - Q[s, a])

So values spread backwards: first the step next to the goal becomes valuable,
then the step before it, and so on back to the start.

The learner has to balance two things. If it always takes the action that
looks best, it never finds out that another one is better. If it always acts
at random, it seldom gets far. So with chance `explore` it takes a random
action, and otherwise the best one it knows.

Value iteration is here to compare with. It is not learning: it is given the
full rules of the world, with the chance of every outcome, and calculates the
right table. Q-learning only sees what happens to it, yet gets close.

If the rewards are noisy, max(Q[s']) is too hopeful. Say four actions are all
worth 0, and the table holds 0 plus some bad or good luck for each. The largest
of the four is then usually above 0: it is the luckiest one, not the best one.
That hope is passed on to the states before it.

Double Q-learning (double=True) keeps two tables that learn from different
steps, picked by a coin. To update table A, A says which action looks best in
s', and B says what that action is worth:

    better guess = reward + discount * B[s', argmax(A[s'])]

An action that was lucky in A was usually not lucky in B as well, so the luck
is not counted. The guess can now be a little too low instead. And each table
sees only half of the steps, so without noise it learns more slowly.
"""

import numpy as np

ACTIONS = "^>v<"  # up, right, down, left
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]


class GridWorld:
    """A small world drawn with letters, one string per row.

        S start    G goal, reward +1, ends the walk
        . floor    T trap, reward -1, ends the walk
        # wall; walking into it, or off the map, means staying in place

    Every step also costs step_cost, so shorter ways are better. With chance
    `slip` the floor is slippery and the walker goes sideways, half of the
    time to one side and half to the other.

    With `noise` above 0, luck is added to every reward: a number from a bell
    curve with mean 0 and this spread. It changes nothing on average.
    """

    def __init__(self, rows, slip=0.0, step_cost=0.04, noise=0.0):
        self.rows = list(rows)
        if len({len(row) for row in self.rows}) != 1:
            raise ValueError("all rows must have the same length")
        text = "".join(self.rows)
        if text.count("S") != 1 or "G" not in text or set(text) - set("SG.T#"):
            raise ValueError("the map needs one S, at least one G, and only the letters S G . T #")
        self.width = len(self.rows[0])
        self.cells = text  # state number i is letter i, reading row by row
        self.start = text.index("S")
        self.slip = slip
        self.step_cost = step_cost
        self.noise = noise

    def is_end(self, state):
        return self.cells[state] in "GT"

    def _move(self, state, action):
        row, col = divmod(state, self.width)
        row, col = row + MOVES[action][0], col + MOVES[action][1]
        inside = 0 <= row < len(self.rows) and 0 <= col < self.width
        return row * self.width + col if inside and self.rows[row][col] != "#" else state

    def outcomes(self, state, action):
        """All that can happen: a list of (chance, next state, mean reward)."""
        ways = [(1 - self.slip, action), (self.slip / 2, (action + 1) % 4), (self.slip / 2, (action - 1) % 4)]
        result = []
        for chance, way in ways:
            if chance > 0:
                after = self._move(state, way)
                reward = {"G": 1.0, "T": -1.0}.get(self.cells[after], 0.0) - self.step_cost
                result.append((chance, after, reward))
        return result

    def step(self, state, action, rng):
        """Take one step, and let luck pick one of the outcomes."""
        luck = rng.random()
        for chance, after, reward in self.outcomes(state, action):
            luck -= chance
            if luck < 0:
                break
        if self.noise:
            reward += rng.normal(0, self.noise)
        return after, reward

    def draw(self, Q):
        """The map, with an arrow for the best action on every floor cell."""
        shown = [letter if letter in "GT#" else ACTIONS[int(best)]
                 for letter, best in zip(self.cells, Q.argmax(axis=1))]
        return ["".join(shown[i : i + self.width]) for i in range(0, len(shown), self.width)]


def value_iteration(world, discount=0.95, tol=1e-10):
    """The right Q table, calculated from the rules of the world."""
    Q = np.zeros((len(world.cells), 4))
    while True:
        new = np.zeros_like(Q)
        for state, letter in enumerate(world.cells):
            if letter in "S.":  # walks end in G and T, so nothing comes after them
                for action in range(4):
                    new[state, action] = sum(chance * (reward + discount * Q[after].max())
                                             for chance, after, reward in world.outcomes(state, action))
        if np.abs(new - Q).max() < tol:
            return new
        Q = new


class QLearner:
    """After fit, Q_ is the table. With double=True it is the mean of the two tables."""

    def __init__(self, walks=3000, explore=0.2, discount=0.95, max_steps=200, double=False, seed=0):
        if not 0 <= explore <= 1:
            raise ValueError("explore must be between 0 and 1")
        self.walks = walks
        self.explore = explore
        self.discount = discount
        self.max_steps = max_steps
        self.double = double
        self.seed = seed

    def fit(self, world):
        rng = np.random.default_rng(self.seed)
        # One table, or two. Each has its own count of visits.
        tables = np.zeros((2 if self.double else 1, len(world.cells), 4))
        visits = np.zeros_like(tables)
        learns = judges = 0  # which table learns, and which says what the next state is worth
        self.totals_ = []  # the summed reward of every walk
        for _ in range(self.walks):
            state, total = world.start, 0.0
            for _ in range(self.max_steps):
                if rng.random() < self.explore:
                    action = int(rng.integers(4))
                else:
                    action = int(tables[:, state].sum(axis=0).argmax())
                after, reward = world.step(state, action, rng)
                if self.double:
                    learns = int(rng.integers(2))
                    judges = 1 - learns
                # A new pair learns fast. Later the rate falls, so that lucky and
                # unlucky steps average out instead of pulling the value around.
                visits[learns, state, action] += 1
                rate = visits[learns, state, action] ** -0.7
                looks_best = tables[learns, after].argmax()  # with one table, this is just the maximum
                better_guess = reward + self.discount * tables[judges, after, looks_best]
                tables[learns, state, action] += rate * (better_guess - tables[learns, state, action])
                total += reward
                state = after
                if world.is_end(state):
                    break
            self.totals_.append(total)
        self.Q_ = tables.mean(axis=0)
        return self
