"""Policy gradient (REINFORCE): learn behaviour directly, without a table of values.

Q-learning (q_learning.py) learns what every action is worth, and then takes
the best one. Policy gradient skips the values. It learns the behaviour itself:
the policy, which gives a chance for each action. Here the chances come from
softmax regression on numbers that describe the state, its features:

    chances = softmax(features(state) @ weights)

It learns from whole walks. After each walk, every action is judged by its
return, the total reward that came after it, where later rewards count less:

    return[t] = reward[t] + discount * reward[t + 1] + discount^2 * reward[t + 2] ...

Then the weights move so that actions with a high return become more likely:

    weights += rate * discount^t * (return[t] - baseline[t]) * slope of log(chance of action t)

On average this is exactly the slope of the expected total reward. That may be
surprising, as nobody told the learner how the world works. The world decides
which walks happen, but its rules do not depend on the weights, so they drop
out of the slope.

The baseline is the mean return at step t over the walks of this batch. It
asks "was this better than usual?" instead of "was this good?". Comparing with
"usual" hardly moves the average slope, but makes it far less noisy.

Why use it, when Q-learning needs fewer walks on a small map?

- It works with actions that cannot be listed in a table.
- It can learn to act at random, and sometimes that is best. If two places
  look the same but need opposite actions, any fixed choice gets stuck in one
  of them. A coin flip gets out of both.
"""

import numpy as np

from mlscratch.softmax_regression import softmax


def policy_value(world, chances, discount=0.95):
    """The expected return from every state when acting with these chances.

    chances has one row per state and one column per action. The value of a
    state is its expected reward plus discount times the value of where it
    leads. That is one linear equation per state, so all can be solved at once.
    """
    n = len(world.cells)
    leads_to, rewards = np.zeros((n, n)), np.zeros(n)
    for state, letter in enumerate(world.cells):
        if letter in "S.":  # nothing comes after a goal or a trap
            for action in range(4):
                for chance, after, reward in world.outcomes(state, action):
                    leads_to[state, after] += chances[state, action] * chance
                    rewards[state] += chances[state, action] * chance * reward
    return np.linalg.solve(np.eye(n) - discount * leads_to, rewards)


class PolicyGradient:
    """features has one row of numbers per state. None gives every state a
    column of its own. States with equal rows look the same to the learner."""

    def __init__(self, updates=300, walks=20, learning_rate=1.0, discount=0.95, max_steps=50,
                 features=None, seed=0):
        self.updates = updates
        self.walks = walks  # in each batch
        self.learning_rate = learning_rate
        self.discount = discount
        self.max_steps = max_steps
        self.features = features
        self.seed = seed

    def _start(self, world):
        self._seen = np.eye(len(world.cells)) if self.features is None else np.asarray(self.features, dtype=float)
        self.weights_ = np.zeros((self._seen.shape[1], 4))  # all actions equally likely

    def chances(self):
        """The policy: the chance of each action, one row per state."""
        return softmax(self._seen @ self.weights_)

    def _walk(self, world, start, chances, rng):
        state, states, actions, rewards = start, [], [], []
        for _ in range(self.max_steps):
            action = int(rng.choice(4, p=chances[state]))
            after, reward = world.step(state, action, rng)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            state = after
            if world.is_end(state):
                break
        return states, actions, rewards

    def _slope(self, walks, chances):
        """The estimated slope of the expected return, for every weight."""
        returns = np.zeros((len(walks), self.max_steps))  # 0 after the end of a walk
        for w, (_, _, rewards) in enumerate(walks):
            total = 0.0
            for t in reversed(range(len(rewards))):
                total = rewards[t] + self.discount * total
                returns[w, t] = total
        better = returns - returns.mean(axis=0)
        slope = np.zeros_like(self.weights_)
        for w, (states, actions, _) in enumerate(walks):
            push = self.discount ** np.arange(len(states)) * better[w, : len(states)]
            # The slope of log softmax, as in softmax regression: chosen minus chances.
            chosen_minus_chances = np.eye(4)[actions] - chances[states]
            slope += self._seen[states].T @ (push[:, None] * chosen_minus_chances)
        return slope / len(walks)

    def fit(self, world, starts=None):
        """starts lists the states to begin from, picked at random. None: always S."""
        rng = np.random.default_rng(self.seed)
        starts = [world.start] if starts is None else list(starts)
        self._start(world)
        self.totals_ = []  # the mean summed reward of the walks in each batch
        for _ in range(self.updates):
            chances = self.chances()
            walks = [self._walk(world, starts[rng.integers(len(starts))], chances, rng)
                     for _ in range(self.walks)]
            self.weights_ += self.learning_rate * self._slope(walks, chances)
            self.totals_.append(float(np.mean([sum(rewards) for _, _, rewards in walks])))
        return self
