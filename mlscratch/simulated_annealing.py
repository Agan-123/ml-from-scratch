"""Simulated annealing: a search that sometimes walks uphill, to get out of a small valley.

You want the shortest round trip through 30 towns. There are more trips than you could ever
try. A simple search starts with any trip, makes a small change, and keeps it if the trip
gets shorter. Soon no small change helps any more. But that is often only a small valley: to
reach a much better trip, you would first have to make this one a bit worse.

So allow some steps up. At first many, later fewer:

    a step that makes things better is always taken
    a step that makes them worse is taken with chance exp(-how much worse / heat)

While the heat is high, the search wanders freely over the whole landscape. As it cools down,
small climbs are still possible, but large ones are not, and in the end it only walks down.
The name comes from metal, which gets hard and even if it is cooled slowly.

At a fixed heat, this is exactly Metropolis sampling (metropolis.py), for a belief that
calls places with a low cost likely.

How to choose the heat? Start at about the size of a typical bad step, so that most of them
are taken. End where even a small one is almost never taken. Slower cooling gives better
answers, but nothing promises that the answer is the best one.

The cost can be anything that you can calculate. No slopes are needed. If there are slopes,
use them (optimisers.py): that is much faster.
"""

import numpy as np


def anneal(cost, start, neighbour, steps, hot, cold, seed=0):
    """Return the best place that was visited, and its cost.

    neighbour(place, rng) returns a new place close to the old one, and must not change the
    old one. The heat falls from hot to cold by the same factor in every step.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if not hot >= cold > 0:
        raise ValueError("cold must be above 0, and hot at least as large")
    rng = np.random.default_rng(seed)
    place, now = start, cost(start)
    best, best_cost = place, now
    for heat in np.geomspace(hot, cold, steps):
        proposal = neighbour(place, rng)
        there = cost(proposal)
        if there <= now or rng.random() < np.exp((now - there) / heat):
            place, now = proposal, there
            if now < best_cost:
                best, best_cost = place, now
    return best, best_cost


def reverse_a_part(tour, rng):
    """A neighbour for round trips: walk a random part of the tour the other way around.

    This changes only two of the roads. If two roads cross, turning the part between them
    around takes the crossing away.
    """
    first, last = np.sort(rng.choice(len(tour), 2, replace=False))
    new = np.array(tour)
    new[first : last + 1] = new[first : last + 1][::-1]
    return new
