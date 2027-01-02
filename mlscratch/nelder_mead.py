"""Nelder-Mead: walk downhill without slopes, with a triangle that stretches and shrinks.

Gradient descent needs slopes. Sometimes there are none: the cost comes from an experiment, or
from a program that you cannot look into. You can only ask "how good is this place?".

Imagine three people on a hill in the fog, who stand in a triangle and can call out how high
they are. The one who stands highest moves. Where to? Away from the worst place, straight
through the middle between the other two, to the far side:

    reflect    flip the worst corner over to the other side
    expand     if that is the best place so far, go twice as far in this direction
    contract   if it is not even better than the second worst, try only half as far
    shrink     if that does not help either, pull all corners towards the best one

So the triangle grows on long slopes, gets thin in narrow valleys, and shrinks at the bottom.
With more than two settings it has one corner more than there are settings.

Stop when all corners are close together and about equally high.

It needs only one or two new measurements per step. But it finds the bottom of the valley where
it starts, which may not be the deepest one. It gets slow with more than about 10 settings, and
there are smooth hills on which it stops too early. If you have slopes, use them (optimisers.py).
For hills with many valleys, see simulated_annealing.py.
"""

import numpy as np


def nelder_mead(cost, start, step=1.0, tol=1e-8, max_steps=10_000):
    """Return the best place found, its cost, and how often cost was asked.

    The first triangle is start, and start with step added to one setting at a time.
    """
    start = np.asarray(start, dtype=float)
    if start.ndim != 1 or len(start) == 0:
        raise ValueError("start must be a list of at least one number")
    if step == 0:
        raise ValueError("step cannot be 0, or the triangle is only a point")
    corners = np.vstack([start, start + step * np.eye(len(start))])
    heights = np.array([cost(corner) for corner in corners], dtype=float)
    asked = len(corners)

    for _ in range(max_steps):
        order = np.argsort(heights, kind="stable")
        corners, heights = corners[order], heights[order]
        if np.ptp(heights) <= tol and np.max(np.abs(corners - corners[0])) <= tol:
            break
        middle, worst = corners[:-1].mean(axis=0), corners[-1]

        reflected = middle + (middle - worst)
        height = cost(reflected)
        asked += 1
        if heights[0] <= height < heights[-2]:
            corners[-1], heights[-1] = reflected, height
            continue

        if height < heights[0]:
            second = middle + 2 * (middle - worst)
            limit = height  # expand: keep it only if it is better still
        elif height < heights[-1]:
            second = middle + 0.5 * (middle - worst)
            limit = np.nextafter(height, np.inf)  # contract on the far side: as good is good enough
        else:
            second = middle - 0.5 * (middle - worst)
            limit = heights[-1]  # contract on the near side
        second_height = cost(second)
        asked += 1
        if second_height < limit:
            corners[-1], heights[-1] = second, second_height
        elif height < heights[0]:
            corners[-1], heights[-1] = reflected, height
        else:
            corners[1:] = corners[0] + 0.5 * (corners[1:] - corners[0])
            heights[1:] = [cost(corner) for corner in corners[1:]]
            asked += len(corners) - 1

    best = np.argmin(heights)
    return corners[best], float(heights[best]), asked
