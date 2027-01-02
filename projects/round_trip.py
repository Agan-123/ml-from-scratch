"""Round trip: nearest town first, only downhill, or simulated annealing?

A driver must visit every town on a made-up map once and come home. Five ways to plan it:

    random order             the start of two of the searches
    nearest town first       always drive to the nearest town that is still missing
    only downhill            turn a random part of the trip around, keep it if that is shorter
    nearest, then downhill   the same, but start from the nearest-first trip
    annealing                also accept longer trips, many at first and fewer later

What came out:

- With 10 towns the best trip can be worked out. Nearest first is 12.5 % too long on average
  and finds the best trip on 1 of 20 maps: the towns it leaves out cost a lot at the end.
  Going only downhill finds it on 18 maps, and annealing on 19.
- With 50 towns it depends on how long you can wait. After 2000 steps annealing is the worst
  of the three searches, 733 km against 614 km for starting from nearest first, and it loses
  on all 20 maps. It is still hot for most of that time.
- After 50000 steps it is the best, 579 km against 602 km, and wins on 18 of 20 maps.
  The searches that only go downhill got nothing from the steps after the first 10000: they
  are stuck.
- The first heat matters less than the time. Anything from 3 to 300 gives 580 to 587 km, and
  starting nearly cold 595 km.

So a clever start is best if you are in a hurry, and annealing if you are not. Nobody knows here
how far 579 km is from the best trip: with 50 towns it cannot be worked out in this way.

Run from the main folder: python -m projects.round_trip (this takes about two minutes)
"""

import numpy as np

from mlscratch.simulated_annealing import anneal, reverse_a_part


def make_towns(n, seed):
    """Made-up towns in a square of 100 by 100 km."""
    return np.random.default_rng(seed).random((n, 2)) * 100


def distances(towns):
    return np.linalg.norm(towns[:, None] - towns, axis=2)


def length(tour, far):
    return far[tour[:-1], tour[1:]].sum() + far[tour[-1], tour[0]]


def nearest_first(far, start=0):
    """Always drive to the nearest town that is still missing."""
    tour, missing = [start], set(range(len(far))) - {start}
    while missing:
        tour.append(min(missing, key=lambda town: far[tour[-1], town]))
        missing.remove(tour[-1])
    return np.array(tour)


def best_trip(far):
    """The length of the best trip, exactly. The work doubles with every town, so only for a few.

    shortest[visited][last] is the best way from town 0 through a set of towns, ending at last.
    The set is a number: bit i says if town i + 1 was visited.
    """
    n = len(far) - 1
    shortest = np.full((1 << n, n), np.inf)
    for town in range(n):
        shortest[1 << town, town] = far[0, town + 1]
    for visited in range(1, 1 << n):
        for town in range(n):
            if not visited >> town & 1:
                ways = shortest[visited] + far[1:, town + 1]
                new = visited | 1 << town
                shortest[new, town] = min(shortest[new, town], ways.min())
    return (shortest[-1] + far[1:, 0]).min()


def search(far, start, hot, cold, steps, seed):
    return anneal(lambda tour: length(tour, far), start, reverse_a_part, steps, hot, cold, seed)[1]


def trips(far, steps, seed):
    """The length of the trip that each way finds."""
    luck = np.random.default_rng(seed).permutation(len(far))
    nearest = nearest_first(far)
    return {
        "random order": length(luck, far),
        "nearest town first": length(nearest, far),
        # A heat of almost nothing never walks uphill.
        "only downhill": search(far, luck, 1e-9, 1e-9, steps, seed),
        "nearest, then downhill": search(far, nearest, 1e-9, 1e-9, steps, seed),
        "annealing": search(far, luck, 30, 0.3, steps, seed),
    }


def main():
    print("10 made-up towns, where the best trip can be worked out. 20 maps, 3000 steps")
    small = []
    for seed in range(20):
        far = distances(make_towns(10, seed))
        best = best_trip(far)
        small.append({name: found / best - 1 for name, found in trips(far, 3000, seed).items()})
    print(f"{'':24}{'too long by':>12}{'best trip found':>17}")
    for name in small[0]:
        extra = np.array([row[name] for row in small])
        print(f"{name:24}{extra.mean():12.1%}{np.sum(extra < 1e-9):11} of 20")

    print("\n50 made-up towns, 20 maps. Mean length in km, by number of steps")
    budgets = (2000, 10_000, 50_000)
    large = {steps: [trips(distances(make_towns(50, seed)), steps, seed) for seed in range(20)] for steps in budgets}
    print(f"{'':24}" + "".join(f"{steps:>10}" for steps in budgets))
    for name in large[budgets[0]][0]:
        print(f"{name:24}" + "".join(f"{np.mean([row[name] for row in large[steps]]):10.0f}" for steps in budgets))
    for name in ("only downhill", "nearest, then downhill"):
        gaps = [np.array([row[name] - row["annealing"] for row in large[steps]]) for steps in budgets]
        print(f"  annealing against {name}: " + ", ".join(
            f"{np.sum(gap > 1e-9)} better {np.sum(gap < -1e-9)} worse" for gap in gaps))

    print("\nDoes the first heat matter? The first 10 of these maps, 50000 steps")
    for hot in (300, 30, 3, 0.3):
        found = []
        for seed in range(10):
            far = distances(make_towns(50, seed))
            luck = np.random.default_rng(seed).permutation(50)
            found.append(search(far, luck, hot, 0.3, 50_000, seed))
        print(f"  from {hot:5} down to 0.3: {np.mean(found):5.0f} km")


if __name__ == "__main__":
    main()
