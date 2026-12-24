"""Catching a loaded die with a hidden Markov model.

A made-up player rolls a fair die, but now and then swaps it for a loaded one
that shows a six half of the time, and later swaps back. We see only the
rolls. Which die was in use at each roll?

One roll says little, since a fair die shows sixes too. But the player keeps a
die for a while, so the rolls around it help. These guesses are compared:

    always fair     ignores the rolls
    roll by roll    says loaded at every six, and ignores the rolls around it
    Viterbi         the single most likely story of swaps
    state chances   the more likely die at each roll, given all the rolls

First the model is told the true tables. Then it gets only rough starting
tables and has to learn them from the rolls, with no labels at all.

Run from the main folder: python -m projects.loaded_die
"""

import numpy as np

from mlscratch.hidden_markov import HiddenMarkovModel
from mlscratch.metrics import accuracy, precision_recall_f1

FAIR, LOADED = 0, 1
TRUE = HiddenMarkovModel(
    start=[0.5, 0.5],
    transition=[[0.95, 0.05], [0.10, 0.90]],  # a die is kept for 20 or 10 rolls on average
    emission=[[1 / 6] * 6, [0.1] * 5 + [0.5]],
)
# Only a hint: dice are kept for a while, and one of them likes sixes a bit more.
ROUGH = dict(
    start=[0.5, 0.5],
    transition=[[0.8, 0.2], [0.2, 0.8]],
    emission=[[1 / 6] * 6, [0.15] * 5 + [0.25]],
)


def report(name, dice, guess):
    precision, recall, _ = precision_recall_f1(dice, guess, positive=LOADED)
    print(f"  {name:32}{accuracy(dice, guess):9.1%}{precision:11.1%}{recall:9.1%}")


def show_tables(name, model):
    kept = np.diag(model.transition)
    print(f"  {name:16} fair die kept {kept[FAIR]:.3f}, loaded die kept {kept[LOADED]:.3f}, "
          f"six on the fair die {model.emission[FAIR, 5]:.3f}, on the loaded one {model.emission[LOADED, 5]:.3f}")


def main():
    dice, rolls = TRUE.sample(5000, seed=0)  # roll 5 is a six, as symbols start at 0
    print(f"{len(rolls)} made-up rolls, {np.mean(dice == LOADED):.1%} of them with the loaded die\n")

    # New rolls to learn from, so that the comparison is on rolls the model never saw.
    learned = HiddenMarkovModel(**ROUGH).fit([TRUE.sample(5000, seed=1)[1]], max_steps=300)

    print(f"  {'':32}{'accuracy':>9}{'precision':>11}{'recall':>9}")
    report("always fair", dice, np.zeros_like(dice))
    report("roll by roll", dice, (rolls == 5).astype(int))
    for name, model in [("true tables", TRUE), ("learned tables", learned)]:
        report(f"Viterbi, {name}", dice, model.viterbi(rolls)[0])
        report(f"state chances, {name}", dice, model.state_chances(rolls).argmax(axis=1))

    print(f"\nTables learned from 5000 other rolls in {len(learned.log_likelihoods_) - 1} steps:")
    show_tables("true", TRUE)
    show_tables("rough start", HiddenMarkovModel(**ROUGH))
    show_tables("learned", learned)

    print("\n60 of the rolls, the true die (L is loaded), and the Viterbi guess with the learned tables:")
    window = slice(100, 160)
    print("  rolls    " + "".join(str(r + 1) for r in rolls[window]))
    for name, path in [("true", dice), ("Viterbi", learned.viterbi(rolls)[0])]:
        print(f"  {name:9}" + "".join(".L"[d] for d in path[window]))


if __name__ == "__main__":
    main()
