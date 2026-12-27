"""What does one transformer block do instead of a look-up? It measures a distance.

The two blocks project left a question open. One block continues repeating
patterns of 3 to 5 letters perfectly. But after a jump in the pattern, such as
b e a d and then e, it gave the look-up answer (a, which followed the last e) in
only 63 % of the cases. So which rule does it follow?

Sorting the jumps by one number answers it: how many places back was the same
letter last seen? The one block follows the look-up rule nearly always if the
answer is 3, 4 or 5, and never if it is 1 or 2. That fits this rule:

    1. Find how far back the letter I see now came up before. In steady
       repetition this is the length of one round.
    2. Copy the letter that stands one round before the next place.

It needs no note about "the letter before", so one block is enough. And after a
jump of 3 to 5 places it gives the same answer as a look-up. Distances of 1 and 2
never came up in training, so there the rule is not defined. The model does
something there all the same: for 1 it usually goes back 5 places, for 2 it goes
back 4. That explains the 63 %: it is the share of jumps of 3 places or more in
that test.

A good explanation should predict something new. If the block only knows rounds
of 3, 4 and 5, it must fail on longer patterns, though they are just as regular.
It does: it gets 0 to 4 % right on patterns of 6 and 7 letters. With 2 letters it
is right in 93 %, as going back 4 is also right there. Two blocks can really look
up, and get 90 to 94 % right with 6 letters and 70 to 77 % with 7. They are not
perfect either: they never saw such patterns, or a letter that follows itself (1
back), where they fail as well.

So the two models agree on all the data they were trained for, and learned
different rules. Only data from outside can tell them apart.

Run from the main folder: python -m projects.one_block
"""

import numpy as np

from projects.letter_patterns import K, LENGTH, make_patterns, repeat
from projects.two_blocks import SmallLanguageModel

SEEDS = (2, 3)


def jumps(patterns):
    """One round of a pattern, then a jump to one of its letters.

    Returns the sequences, how far back the letter jumped to was seen, and the
    letter that came after it there: the look-up answer.
    """
    rows = [(p, i) for p in patterns for i in range(len(p))]
    result = []
    for size in sorted({len(p) for p in patterns}):
        some = [(p, i) for p, i in rows if len(p) == size]
        letters = np.array([[*p, p[i]] for p, i in some])
        after = np.array([letters[n, i + 1] for n, (_, i) in enumerate(some)])
        result.append((letters, np.array([size - i for _, i in some]), after))
    return result


def main():
    rng = np.random.default_rng(0)
    train = make_patterns(rng, 2000)
    known = set(train)
    test = [p for p in make_patterns(rng, 2000)
            if not any(p[i:] + p[:i] in known for i in range(len(p)))]
    tests = jumps(test)

    models = {}
    for blocks in (1, 2):
        for seed in SEEDS:
            batches = np.random.default_rng(seed)
            models[blocks, seed] = SmallLanguageModel(blocks).train(
                lambda: repeat([train[i] for i in batches.integers(len(train), size=64)], LENGTH + 1))

    print("After a jump, how often does the guess follow the look-up rule?")
    print(f"  {'the letter was last seen':28}" + "".join(f"{d:>5} back" for d in range(1, 6)))
    for (blocks, seed), model in models.items():
        right = {d: [] for d in range(1, 6)}
        for letters, back, after in tests:
            guess = model.proba(letters)[:, -1].argmax(axis=1)
            for d in range(1, 6):
                right[d] += (guess == after)[back == d].tolist()
        print(f"  {f'blocks {blocks}, run {seed}':28}" + "".join(f"{np.mean(right[d]):10.0%}" for d in range(1, 6)))

    print("\nOne block: how many places before the next letter is the letter it copies?")
    print(f"  {'':28}" + "".join(f"{k:>5} back" for k in range(2, 7)) + f"{'elsewhere':>11}")
    for seed in SEEDS:
        for d in range(1, 6):
            copied = []
            for letters, back, _ in tests:
                guess = models[1, seed].proba(letters)[:, -1].argmax(axis=1)
                # The next place is letters.shape[1], so k places before it is column -k.
                same = letters[:, :-1] == guess[:, None]
                k = np.where(same.any(axis=1), letters.shape[1] - same.argmax(axis=1), 0)
                copied += k[back == d].tolist()
            copied = np.array(copied)
            shares = [np.mean(copied == k) for k in range(2, 7)]
            print(f"  {f'run {seed}, last seen {d} back':28}" + "".join(f"{s:10.0%}" for s in shares)
                  + f"{1 - sum(shares):11.0%}")

    print("\nNext letter right in steady repetition, by length of the pattern")
    print(f"  {'':28}" + "".join(f"{size:>10}" for size in range(2, 8)))
    fresh = {size: [tuple(int(x) for x in rng.permutation(K)[:size]) for _ in range(500)] for size in range(2, 8)}
    for (blocks, seed), model in models.items():
        scores = []
        for size, patterns in fresh.items():
            asked = np.zeros((len(patterns), LENGTH), dtype=bool)
            asked[:, size:] = True
            scores.append(model.accuracy(repeat(patterns, LENGTH + 1), asked))
        print(f"  {f'blocks {blocks}, run {seed}':28}" + "".join(f"{s:10.0%}" for s in scores))


if __name__ == "__main__":
    main()
