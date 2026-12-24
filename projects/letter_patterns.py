"""A causal attention head learns to continue repeating patterns of letters.

Each made-up sequence repeats a pattern of 3 to 5 different letters, such as
b e a b e a b e. At every position the model guesses the next letter, seeing
only the letters so far. It cannot learn the patterns by heart: the test uses
patterns that were never in the training data. It has to learn a rule:

    find the place where the letter I see now came up before,
    and copy the letter that followed it.

A single attention head can do this if each position holds two letters, the
one there now and the one just before it:

    query  the letter now: "I am an a. Who came right after an a?"
    key    the letter before: "I came right after an a."
    value  the letter now: "And I am a b."

Large language models have heads that do the same, called induction heads.
There, a head in an earlier layer passes on the letter before. Here it is
given. A second head, without the letter before, shows why it is needed.

The first round of a pattern cannot be guessed, so accuracy is measured from
the point where the first letter has come up again.

Run from the main folder: python -m projects.letter_patterns
"""

import numpy as np

from mlscratch.attention import AttentionHead
from mlscratch.optimisers import Adam
from mlscratch.softmax_regression import softmax

LETTERS = "abcdefgh"
K = len(LETTERS)
LENGTH = 16
SIZE = 16  # numbers in each query, key and value


def make_patterns(rng, n):
    """n patterns, each a tuple of 3 to 5 different letters, as numbers."""
    return [tuple(int(x) for x in rng.permutation(K)[: rng.integers(3, 6)]) for _ in range(n)]


def repeat(patterns, length):
    return np.array([[p[i % len(p)] for i in range(length)] for p in patterns])


class NextLetter:
    """An attention head, then one linear layer that scores every letter."""

    def __init__(self, sees_before):
        self.sees_before = sees_before
        self.head = AttentionHead(2 * K, SIZE, causal=True)
        self.readout = np.random.default_rng(1).normal(0, 1 / np.sqrt(SIZE), (SIZE, K))

    def rows(self, letters):
        """One-hot letter now, then one-hot letter before (zeros at the start)."""
        now = np.eye(K)[letters]
        before = np.zeros_like(now)
        if self.sees_before:
            before[:, 1:] = now[:, :-1]
        return np.concatenate([now, before], axis=2)

    def proba(self, letters):
        out = self.head.forward(self.rows(letters))
        self._out = out.reshape(-1, SIZE)
        return softmax(self._out @ self.readout).reshape(*letters.shape, K)

    def train(self, patterns, rng, steps=1500, batch=64):
        optimiser = Adam(learning_rate=0.01)
        for _ in range(steps):
            chosen = [patterns[i] for i in rng.integers(len(patterns), size=batch)]
            letters = repeat(chosen, LENGTH + 1)
            seen, following = letters[:, :-1], letters[:, 1:]
            error = (self.proba(seen) - np.eye(K)[following]).reshape(-1, K) / following.size
            self.head.backward((error @ self.readout.T).reshape(batch, LENGTH, SIZE))
            optimiser.step(self.head.params + [self.readout], self.head.grads_ + [self._out.T @ error])
        return self

    def accuracy(self, patterns, length=LENGTH):
        letters = repeat(patterns, length + 1)
        right = self.proba(letters[:, :-1]).argmax(axis=2) == letters[:, 1:]
        # Position len(p) is where the first letter comes up for the second time.
        known = np.arange(length) >= np.array([len(p) for p in patterns])[:, None]
        return right[known].mean()

    def continue_(self, text, n):
        for _ in range(n):
            letters = np.array([[LETTERS.index(c) for c in text]])
            text += LETTERS[self.proba(letters)[0, -1].argmax()]
        return text


def main():
    rng = np.random.default_rng(0)
    train = make_patterns(rng, 2000)
    known = set(train)
    # A turned pattern, such as eab for abe, repeats the same way, so it counts as known too.
    test = [p for p in make_patterns(rng, 2000)
            if not any(p[i:] + p[:i] in known for i in range(len(p)))]
    print(f"{len(train)} training patterns, {len(test)} test patterns that are not among them\n")

    models = {name: NextLetter(sees).train(train, np.random.default_rng(2))
              for name, sees in [("letter now only", False), ("letter now and before", True)]}
    print(f"{'Next letter right, new patterns':34}{LENGTH} letters   {4 * LENGTH} letters")
    for name, model in models.items():
        print(f"  {name:32}{model.accuracy(test):10.1%}{model.accuracy(test, 4 * LENGTH):13.1%}")

    model = models["letter now and before"]
    print("\nContinuing patterns:")
    for start in ("beabe", "hcfgdhc", "adad"):
        print(f"  {start} -> {model.continue_(start, 10)}")

    text = "beabeabe"
    model.proba(np.array([[LETTERS.index(c) for c in text]]))
    weights = model.head.weights_[0, -1]
    print(f"\nWhere the last letter of {text!r} looks (it needs the letters after an e):")
    print("  " + "  ".join(f"{c:>4}" for c in text))
    print("  " + "  ".join(f"{w:4.2f}" for w in weights))


if __name__ == "__main__":
    main()
