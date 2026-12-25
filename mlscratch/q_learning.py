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
    """

    def __init__(self, rows, slip=0.0, step_cost=0.04):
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

    def is_end(self, state):
        return self.cells[state] in "GT"

    def _move(self, state, action):
        row, col = divmod(state, self.width)
        row, col = row + MOVES[action][0], col + MOVES[action][1]
        inside = 0 <= row < len(self.rows) and 0 <= col < self.width
        return row * self.width + col if inside and self.rows[row][col] != "#" else state

    def outcomes(self, state, action):
        """All that can happen: a list of (chance, next state, reward)."""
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
    def __init__(self, walks=3000, explore=0.2, discount=0.95, max_steps=200, seed=0):
        if not 0 <= explore <= 1:
            raise ValueError("explore must be between 0 and 1")
        self.walks = walks
        self.explore = explore
        self.discount = discount
        self.max_steps = max_steps
        self.seed = seed

    def fit(self, world):
        rng = np.random.default_rng(self.seed)
        self.Q_ = np.zeros((len(world.cells), 4))
        visits = np.zeros_like(self.Q_)
        self.totals_ = []  # the summed reward of every walk
        for _ in range(self.walks):
            state, total = world.start, 0.0
            for _ in range(self.max_steps):
                if rng.random() < self.explore:
                    action = int(rng.integers(4))
                else:
                    action = int(self.Q_[state].argmax())
                after, reward = world.step(state, action, rng)
                # A new pair learns fast. Later the rate falls, so that lucky and
                # unlucky steps average out instead of pulling the value around.
                visits[state, action] += 1
                rate = visits[state, action] ** -0.7
                better_guess = reward + self.discount * self.Q_[after].max()
                self.Q_[state, action] += rate * (better_guess - self.Q_[state, action])
                total += reward
                state = after
                if world.is_end(state):
                    break
            self.totals_.append(total)
        return self
