"""One transformer block or two: a perfect score can hide a missing skill.

The letter patterns project helped its attention head: each position was given
two letters, the one there now and the one just before it. Here a position holds
only its own letter and its place in the sequence. To continue b e a b e a b by
looking up what came after the last b, a model then needs two steps:

    step 1  every place looks one back, and notes which letter was there
    step 2  look for a place whose note says "I came right after a b", and
            copy the letter found there

Step 2 works on what step 1 wrote down, so this takes two blocks. Yet one block
continues new patterns just as perfectly. Does it use another rule? The test
with a jump shows it: after one round of a pattern, such as b e a d, comes e.
The look-up rule then says a. Another rule that is always right on repeating
patterns, "take the letter seen longest ago", says b.

The model with one block picks the look-up answer far less often than the one
with two. But it never picks the letter seen longest ago either. It learned
something else that works for steady repetition, and nothing in its perfect
score gave that away. The next project, one_block.py, finds out what it is.

The second task does not repeat. It is a made-up phone book, where each
sequence gives its own number (e to h) to each name (a to d):

    a g  c e  a g  b g  c ?      the answer is e

One block does much better than guessing here, but only two blocks get it all
right. Their attention shows the two steps: a head in block 1 looks one place
back, and the heads in block 2 look at the places that came after the name.

Run from the main folder: python -m projects.two_blocks
"""

import numpy as np

from mlscratch.optimisers import Adam
from mlscratch.softmax_regression import softmax
from mlscratch.transformer import LayerNorm, TransformerBlock
from projects.letter_patterns import LENGTH, K, make_patterns, repeat

SIZE = 32  # numbers per position
HEADS = 2


class SmallLanguageModel:
    """Letter and place -> blocks -> layer normalisation -> a score for every letter."""

    def __init__(self, blocks):
        rng = np.random.default_rng(1)
        self.letter = rng.normal(0, 0.5, (K, SIZE))  # one learned row per letter
        self.place = rng.normal(0, 0.5, (LENGTH, SIZE))  # and one per place
        self.blocks = [TransformerBlock(SIZE, HEADS, hidden=64, causal=True, seed=s) for s in range(blocks)]
        self.norm = LayerNorm(SIZE)
        self.readout = rng.normal(0, 1 / np.sqrt(SIZE), (SIZE, K))

    @property
    def params(self):
        inside = [p for block in self.blocks for p in block.params]
        return [self.letter, self.place, *inside, *self.norm.params, self.readout]

    def proba(self, letters):
        X = self.letter[letters] + self.place[: letters.shape[1]]
        for block in self.blocks:
            X = block.forward(X)
        self._out = self.norm.forward(X)
        return softmax((self._out @ self.readout).reshape(-1, K)).reshape(*letters.shape, K)

    def gradients(self, letters, following):
        error = (self.proba(letters) - np.eye(K)[following]) / following.size
        grad = self.norm.backward(error @ self.readout.T)
        for block in reversed(self.blocks):
            grad = block.backward(grad)
        # Every use of a letter sends its error to that letter's row.
        grad_letter = np.eye(K)[letters].reshape(-1, K).T @ grad.reshape(-1, SIZE)
        inside = [g for block in self.blocks for g in block.grads_]
        return [grad_letter, grad.sum(axis=0), *inside, *self.norm.grads_,
                self._out.reshape(-1, SIZE).T @ error.reshape(-1, K)]

    def train(self, make_batch, steps=1500):
        optimiser = Adam(learning_rate=0.003)
        for _ in range(steps):
            letters = make_batch()
            optimiser.step(self.params, self.gradients(letters[:, :-1], letters[:, 1:]))
        return self

    def accuracy(self, letters, asked):
        """Share of right next letters, at the places where `asked` is True."""
        right = self.proba(letters[:, :-1]).argmax(axis=2) == letters[:, 1:]
        return right[asked].mean()


def phone_books(rng, n):
    """n sequences of names and numbers in turn, and where a number can be known."""
    pairs = LENGTH // 2 + 1
    names = rng.integers(4, size=(n, pairs))
    numbers = rng.integers(4, 8, size=(n, 4))  # each sequence has its own phone book
    letters = np.stack([names, np.take_along_axis(numbers, names, axis=1)], axis=2).reshape(n, -1)
    seen_before = [[name in row[:i] for i, name in enumerate(row)] for row in names.tolist()]
    asked = np.zeros((n, LENGTH), dtype=bool)
    asked[:, ::2] = np.array(seen_before)[:, : LENGTH // 2]
    return letters[:, : LENGTH + 1], asked


def jump_test(model, patterns):
    """One round of a pattern, then a jump. How often does each rule give the guess?"""
    look_up = longest_ago = total = 0
    for p in patterns:
        for i in range(1, len(p) - 1):
            guess = model.proba(np.array([[*p, p[i]]]))[0, -1].argmax()
            look_up += guess == p[i + 1]
            longest_ago += guess == p[0]
            total += 1
    return look_up / total, longest_ago / total


def print_attention(model, letters, asked):
    """Where each head looks, measured where the look-up needs it."""
    letters = letters[:, :LENGTH]
    model.proba(letters)
    one_back = np.eye(LENGTH, k=-1, dtype=bool)
    came_after = np.zeros((len(letters), LENGTH, LENGTH), dtype=bool)
    came_after[:, :, 1:] = letters[:, :, None] == letters[:, None, :-1]
    came_after &= np.tri(LENGTH, dtype=bool)
    even = np.broadcast_to(np.tri(LENGTH) / np.arange(1, LENGTH + 1)[:, None], came_after.shape)
    rows = [(f"block {b}, head {h}", head.weights_) for b, block in enumerate(model.blocks, 1)
            for h, head in enumerate(block.attention.heads, 1)]
    print(f"  {'':16}{'numbers looking':>17}{'names looking for places':>27}")
    print(f"  {'':16}{'one place back':>17}{'that came after them':>27}")
    for name, weights in [*rows, ("looking evenly", even)]:
        back = (weights * one_back).sum(axis=2)[:, 1::2].mean()
        after = (weights * came_after).sum(axis=2)[asked].mean()
        print(f"  {name:16}{back:17.0%}{after:27.0%}")


def main():
    rng = np.random.default_rng(0)
    train = make_patterns(rng, 2000)
    known = set(train)
    # A turned pattern, such as eab for abe, repeats the same way, so it counts as known too.
    test = [p for p in make_patterns(rng, 2000)
            if not any(p[i:] + p[:i] in known for i in range(len(p)))]
    test_letters = repeat(test, LENGTH + 1)
    # From here on the first letter has come up again, so the next one can be known.
    test_asked = np.arange(LENGTH) >= np.array([len(p) for p in test])[:, None]
    book_letters, book_asked = phone_books(rng, 2000)

    print(f"{'Next letter right':22}{'repeating patterns':>20}{'phone books':>13}   after a jump, the guess follows")
    for blocks in (1, 2):
        batches = np.random.default_rng(2)
        on_patterns = SmallLanguageModel(blocks).train(
            lambda: repeat([train[i] for i in batches.integers(len(train), size=64)], LENGTH + 1))
        on_books = SmallLanguageModel(blocks).train(lambda: phone_books(batches, 64)[0])
        look_up, longest_ago = jump_test(on_patterns, test)
        print(f"{f'  {blocks} block' + 's' * (blocks > 1):22}{on_patterns.accuracy(test_letters, test_asked):20.1%}"
              f"{on_books.accuracy(book_letters, book_asked):13.1%}"
              f"   look-up {look_up:.0%}, longest ago {longest_ago:.0%}")
    print(f"{'  guessing a number':42}{1 / 4:13.1%}")

    print("\nAttention of the two blocks that learned the phone books:")
    print_attention(on_books, book_letters, book_asked)


if __name__ == "__main__":
    main()
