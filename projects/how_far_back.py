"""How far back can it remember? Three ways to read a sequence, on longer and longer ones.

The task is made up and very simple. A sequence is a row of random letters, and
a bell rings at the first one. After the last letter comes the question: which
letter came with the bell? Everything in between is there to distract. With 4
letters, guessing is right in 25 % of the cases.

    plain recurrent  writes its whole memory anew at every step
    GRU              has a gate that can keep the memory as it is
    attention        looks back at all steps at once

Each one gets the same 500 training batches, from three different starting
points. The table shows the mean accuracy, and the worst of the three.

What came out:

- The plain layer is perfect up to 10 steps, has trouble with 20, and only
  guesses at 80. The error vanishes on its way back, so the first letter never
  gets the credit for a right answer.
- The GRU is perfect up to 40 steps. At 80 it depends on how the keep gate
  starts. If it keeps about 0.73 of the memory per step, then 0.73 ** 79 is
  nearly nothing, and it only guesses. If it starts at 0.98, a share of
  0.98 ** 79 = 0.2 is left, enough to learn from, and it is perfect again.
- Attention does not care about the distance. It needs a single jump, whether
  the letter is 5 steps back or 80.
- Doing it for longer than it was trained to is harder. After training on 20
  steps, a GRU that is perfect there forgets some of it by step 80, as no
  training sequence ever asked it to hold on for that long. Attention stays
  perfect.

Attention has a price of its own, which this table does not show: it compares
the steps in pairs, so a sequence twice as long takes four times the work. A
recurrent layer takes two times the work, and only has to carry its memory.

Run from the main folder: python -m projects.how_far_back
"""

import numpy as np

from mlscratch.attention import AttentionHead
from mlscratch.gru import GRULayer
from mlscratch.optimisers import Adam
from mlscratch.recurrent import RecurrentLayer, clip_gradients
from mlscratch.softmax_regression import softmax

K = 4  # different letters
SIZE = 24
LENGTHS = (5, 10, 20, 40, 80)
SEEDS = range(3)
LAYERS = {
    "plain recurrent": lambda seed: RecurrentLayer(K + 1, SIZE, seed=seed),
    "GRU, keep starts at 0.73": lambda seed: GRULayer(K + 1, SIZE, keep_bias=1, seed=seed),
    "GRU, keep starts at 0.98": lambda seed: GRULayer(K + 1, SIZE, keep_bias=4, seed=seed),
    "attention": lambda seed: AttentionHead(K + 1, SIZE, causal=True, seed=seed),
}


def make_batch(rng, n, length):
    """Random letters, one-hot. The last column is the bell: it rings at the first one."""
    letters = rng.integers(K, size=(n, length))
    X = np.zeros((n, length, K + 1))
    X[:, :, :K] = np.eye(K)[letters]
    X[:, 0, K] = 1
    return X, letters[:, 0]


class Reader:
    """A layer, then one linear layer on its output at the last step."""

    def __init__(self, layer, seed):
        self.layer = layer
        self.readout = np.random.default_rng(seed).normal(0, 0.2, (SIZE, K))

    def train(self, length, rng, updates=500, batch=32):
        optimiser = Adam(learning_rate=0.01)
        for _ in range(updates):
            X, answer = make_batch(rng, batch, length)
            out = self.layer.forward(X)
            error = (softmax(out[:, -1] @ self.readout) - np.eye(K)[answer]) / batch
            grad = np.zeros_like(out)
            grad[:, -1] = error @ self.readout.T
            self.layer.backward(grad)
            grads = clip_gradients(self.layer.grads_ + [out[:, -1].T @ error])
            optimiser.step(self.layer.params + [self.readout], grads)
        return self

    def accuracy(self, length):
        X, answer = make_batch(np.random.default_rng(99), 500, length)
        return np.mean((self.layer.forward(X)[:, -1] @ self.readout).argmax(axis=1) == answer)


def main():
    print("Right answers: mean of three runs (and the worst). Guessing gives 25 %.\n")
    print(f"{'':26}" + "trained and tested on sequences of this length".center(13 * len(LENGTHS)) + f"{'trained on 20,':>18}")
    print(f"{'':26}" + "".join(f"{n:>13}" for n in LENGTHS) + f"{'tested on 80':>18}")
    for name, make in LAYERS.items():
        cells = []
        for length in LENGTHS:
            readers = [Reader(make(seed), seed).train(length, np.random.default_rng(seed)) for seed in SEEDS]
            scores = [reader.accuracy(length) for reader in readers]
            cells.append(f"{np.mean(scores):6.0%} ({min(scores):4.0%})")
            if length == 20:
                longer = [reader.accuracy(80) for reader in readers]
        print(f"{name:26}" + "".join(cells) + f"{np.mean(longer):11.0%} ({min(longer):4.0%})")


if __name__ == "__main__":
    main()
