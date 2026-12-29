"""Learning rate schedules: large steps at first, small ones at the end.

One learning rate has two jobs that do not go together. At the start the weights are far
from good, and large steps get there faster. At the end large steps do harm. Every batch
points in a slightly different direction, so the weights keep jumping around the lowest
point, and the jumps are as large as the learning rate makes them. A schedule changes the
rate during training. It gives a factor for the learning rate at every moment:

    constant   1 all the time
    steps      1 for the first half, then 0.1, and 0.01 for the last quarter
    linear     goes down in a straight line, from 1 to 0
    cosine     follows half a wave from 1 to 0: slow at first, fast in the middle, and
               slow again at the end

Warming up is the opposite, and only for the first moments. Fresh random weights can give
steep and sudden slopes, and one large step there can throw the network to a place that it
does not come back from. So the rate grows in a straight line from almost 0 to its full
size, and only then does the schedule begin.

A schedule must know how long the training will take. If you stop early, the small steps
at the end never happen.
"""

import numpy as np

SCHEDULES = {
    "constant": lambda done: 1.0,
    "steps": lambda done: 1.0 if done < 0.5 else 0.1 if done < 0.75 else 0.01,
    "linear": lambda done: 1 - done,
    "cosine": lambda done: (1 + np.cos(np.pi * done)) / 2,
}


def make_schedule(name, total_steps, warm_up=0.0):
    """Return a function that gives the factor for step 0, 1, ... total_steps - 1.

    warm_up is the share of the steps in which the rate grows to its full size.
    """
    if name not in SCHEDULES:
        raise ValueError(f"schedule must be one of {sorted(SCHEDULES)}")
    if not 0 <= warm_up < 1:
        raise ValueError("warm_up must be at least 0 and below 1")
    warm_steps = round(warm_up * total_steps)

    def factor(step):
        if step < warm_steps:
            return (step + 1) / (warm_steps + 1)
        return float(SCHEDULES[name]((step - warm_steps) / max(total_steps - warm_steps, 1)))

    return factor
