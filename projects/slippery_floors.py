"""How much exploring is best for Q-learning, on dry and on slippery floors?

A walker has to get past a row of traps:

    ........
    ........
    STTTTTTG

The shortest way runs right along the traps. On a dry floor that is safe. On a
slippery floor, where one step in five goes sideways, it is better to stay one
row away from them.

With chance `explore`, Q-learning takes a random action instead of the best one
it knows. This project tries five amounts and measures two different things:

    while learning  the mean total reward per walk. Random steps next to a trap
                    are costly, so exploring has a price.
    afterwards      how good the learned way is when all exploring has stopped.
                    It is calculated exactly from the rules of the world, and
                    given as the part that is lost compared with the best way.

What came out:

- On the dry floor exploring is not needed at all. Untried actions start at a
  value of 0, which looks better than a tried one that cost something. So the
  learner tries everything anyway, out of hope.
- On the slippery floor that is not enough. One unlucky slip into a trap makes
  a good action look bad, and without exploring it may never get a second chance.
- Exploring has a price while learning. On the slippery floor 5 % random steps
  still earn more than they cost. With 50 % the learner found the best way, or
  one just as good, every time, but its walks on the way there were poor.
- Only random steps is too much. Such walks usually end in a trap before they
  get to the far side, so the learner knows little about it.

Run from the main folder: python -m projects.slippery_floors
"""

import numpy as np

from mlscratch.policy_gradient import policy_value
from mlscratch.q_learning import GridWorld, QLearner, value_iteration

MAP = ["........",
       "........",
       "STTTTTTG"]
AMOUNTS = (0.0, 0.05, 0.2, 0.5, 1.0)
SEEDS = range(10)
WALKS = 1000


def main():
    for slip, floor in [(0.0, "Dry floor"), (0.2, "Slippery floor, one step in five goes sideways")]:
        world = GridWorld(MAP, slip=slip)
        best = value_iteration(world)
        print(f"{floor}. The best way is worth {best[world.start].max():.3f}:")
        print("\n".join("    " + row for row in world.draw(best)))
        print(f"  {'':8}{'while learning':>16}{'afterwards, lost':>30}")
        print(f"  {'explore':8}{'reward per walk':>16}{'mean':>12}{'worst':>9}{'below 0.01':>12}")
        for explore in AMOUNTS:
            rewards, lost = [], []
            for seed in SEEDS:
                learner = QLearner(walks=WALKS, explore=explore, seed=seed).fit(world)
                always_best = np.eye(4)[learner.Q_.argmax(axis=1)]
                rewards.append(np.mean(learner.totals_))
                lost.append(best[world.start].max() - policy_value(world, always_best)[world.start])
            good = sum(loss < 0.01 for loss in lost)
            print(f"  {explore:<8}{np.mean(rewards):16.2f}{abs(np.mean(lost)):12.3f}{abs(np.max(lost)):9.3f}"
                  f"{f'{good} of {len(SEEDS)}':>12}")
        print()


if __name__ == "__main__":
    main()
