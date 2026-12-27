"""Which settings should you try next? A Gaussian process against a grid and luck.

A kernel SVM has two settings, C and gamma, and good values must be found by
trying. If one try took a day, you would think hard about the next one. This is
what the Gaussian process (gaussian_process.py) is good at. From the tries so
far it predicts the accuracy for all other settings, and says how unsure it is.
So the next try goes where the accuracy could be highest:

    hope = predicted accuracy + 2 * spread

That is high where the prediction is good, and also where nothing is known yet.
The rule balances the two, and it is called an upper confidence bound. Choosing
experiments in this way is known as Bayesian optimisation.

The data is a part of the tumour data: 240 rows. Here one try is quick, so all
17 x 17 pairs of settings are tried first, to know the best answer. Then three
ways to choose are compared by what they have found after 4, 9, 16 and 25 tries:
an even grid, luck, and the Gaussian process, whose first 4 tries are luck too.
Luck and the Gaussian process get 20 runs each.

What came out:

- The best settings form a narrow band across the map: with a larger C, gamma
  must be smaller. In almost half of the map the SVM only names the more common
  class, which gives 62 %.
- After 16 tries the Gaussian process was within half a point of the best in 19
  of 20 runs, and after 25 in all 20. Luck managed 14 and 17.
- After its first four tries, 15 % of its tries landed below 80 % accuracy,
  against 47 % with luck. It learns where not to look.
- Luck is not bad at all. Two settings and a band this long are easy to hit, and
  after 9 tries the difference is small.
- The grid of 16 found less than the grid of 9. What a grid finds depends on
  whether one of its points happens to lie on the band.

The best of many cross-validated scores is always a little lucky. To say how
good the chosen model really is, you would need rows that no try has seen.

Run from the main folder: python -m projects.next_experiment
"""

import numpy as np
from sklearn.datasets import load_breast_cancer

from mlscratch.cross_validation import cross_val_scores
from mlscratch.gaussian_process import GaussianProcess
from mlscratch.kernel_svm import KernelSVM
from mlscratch.metrics import accuracy

SIDE = 17
LOG_C = np.linspace(-2, 4, SIDE)
LOG_GAMMA = np.linspace(-5, 1, SIDE)
PLACES = np.array([(c, g) for c in LOG_C for g in LOG_GAMMA])  # every pair of settings
TRIES = (4, 9, 16, 25)
SEEDS = range(20)


def all_scores():
    """The cross-validated accuracy, in percent, for every pair of settings."""
    X, y = load_breast_cancer(return_X_y=True)
    rows = np.random.default_rng(0).permutation(len(X))[:240]
    X, y = X[rows], y[rows]
    return np.array([100 * np.mean(cross_val_scores(lambda: KernelSVM(C=10**c, gamma=10**g), X, y,
                                                    accuracy, k=4, scale=True)) for c, g in PLACES])


def grid(k):
    """k values for each setting, spread evenly over the map."""
    ticks = np.round((np.arange(k) + 0.5) * SIDE / k - 0.5).astype(int)
    return [a * SIDE + b for a in ticks for b in ticks]


def by_luck(scores, rng):
    return list(rng.permutation(len(PLACES))[: max(TRIES)])


def by_gaussian_process(scores, rng):
    """Four tries at random. After that, always the place that could be best."""
    tried = list(rng.permutation(len(PLACES))[:4])
    model = GaussianProcess(length=1.5, height=10, noise=0.5)
    while len(tried) < max(TRIES):
        model.tune(PLACES[tried], scores[tried], steps=40)
        mean, spread = model.predict(PLACES, return_spread=True)
        hope = mean + 2 * spread
        hope[tried] = -np.inf
        tried.append(int(hope.argmax()))
    return tried


def main():
    scores = all_scores()
    print("Accuracy for all settings (rows: C from small to large, columns: gamma)")
    for row in scores.reshape(SIDE, SIDE):
        print("  " + " ".join(f"{s:4.0f}" for s in row))
    print(f"best {scores.max():.1f}, median {np.median(scores):.1f}, "
          f"within half a point of the best: {np.sum(scores >= scores.max() - 0.5)} of {len(scores)}\n")

    print(f"{'Best accuracy found after':28}" + "".join(f"{n:>5} tries" for n in TRIES))
    print(f"{'  grid':28}" + "".join(f"{scores[grid(round(n**0.5))].max():11.1f}" for n in TRIES))
    runs = {name: [scores[choose(scores, np.random.default_rng(seed))] for seed in SEEDS]
            for name, choose in [("random", by_luck), ("Gaussian process", by_gaussian_process)]}
    for name, found in runs.items():
        print(f"{f'  {name}, mean':28}" + "".join(f"{np.mean([r[:n].max() for r in found]):11.1f}" for n in TRIES))
        print(f"{f'  {name}, worst':28}" + "".join(f"{min(r[:n].max() for r in found):11.1f}" for n in TRIES))

    print(f"\nRuns out of {len(SEEDS)} that got within half a point of the best")
    for name, found in runs.items():
        print(f"{f'  {name}':28}" + "".join(
            f"{sum(r[:n].max() >= scores.max() - 0.5 for r in found):11}" for n in TRIES))

    print("\nTries after the fourth that gave less than 80 % accuracy")
    for name, found in runs.items():
        print(f"{f'  {name}':28}{np.mean([np.mean(r[4:] < 80) for r in found]):11.0%}")


if __name__ == "__main__":
    main()
