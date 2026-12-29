"""Word vectors: words that appear in the same places get similar numbers.

For a bag of words (text.py), "cat" and "kitten" are as different as "cat" and
"Tuesday": each is just another column. Word vectors give every word a short list of
numbers instead, so that words with similar use lie close together. Nobody has to say
which words are similar. The text shows it: "the cat sleeps" and "the kitten sleeps"
have the same neighbours around the word in the middle.

Skip-gram turns this into a guessing game with yes/no questions. Take a word, and ask
about a second one: does it stand near the first? Real pairs come from the text: every
word with each word at most `window` places away. For every real pair, some second words
are drawn by luck, and there the answer should be no. This is called negative sampling.

Every word has two vectors: one for when it is the word asked about, and one for when it
is the neighbour. The model is as simple as it can be:

    chance of a real pair = sigmoid(word vector . neighbour vector)

"cat" and "kitten" must give high scores with the same neighbours, so they end up with
similar word vectors. They never need to stand in the same sentence themselves.

What do the scores mean? With enough numbers per word, the best score for a pair is

    log( share of the neighbours of this word that are this neighbour
         / (negatives * chance of drawing the neighbour by luck) )

So the model measures how much more often two words meet than luck would explain. With
few numbers per word it cannot store the whole table, and has to use what words have in
common. That is what makes the vectors useful.

The lucky words are drawn by how often they appear, to the power 0.75. That gives rare
words a few more turns, and was found by trying.
"""

import numpy as np

from mlscratch.logistic_regression import sigmoid
from mlscratch.optimisers import Adam


class SkipGram:
    """size is how many numbers each word gets, and negatives how many made-up pairs
    are asked about for every real one."""

    def __init__(self, size=10, window=2, negatives=5, power=0.75, learning_rate=0.01, epochs=20,
                 batch_size=256, seed=0):
        if min(size, window, negatives) < 1:
            raise ValueError("size, window and negatives must be at least 1")
        self.size = size
        self.window = window
        self.negatives = negatives
        self.power = power
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def pairs(self, sentences):
        """Every word with every neighbour in its window, as two lists of word numbers."""
        found = []
        for sentence in sentences:
            codes = [self.index_[word] for word in sentence]
            for i, code in enumerate(codes):
                near = codes[max(0, i - self.window) : i] + codes[i + 1 : i + 1 + self.window]
                found += [(code, other) for other in near]
        if not found:
            raise ValueError("no word has a neighbour: give sentences of at least two words")
        return np.array(found).T

    def loss_and_gradients(self, words, neighbours, wrong):
        """wrong has a row for every pair, with the second words drawn by luck."""
        word_vectors, neighbour_vectors = self.params_
        others = np.column_stack([neighbours, wrong])  # the real neighbour comes first
        a, b = word_vectors[words], neighbour_vectors[others]
        scores = np.einsum("ps,pos->po", a, b)
        real = np.zeros(scores.shape)
        real[:, 0] = 1
        # The cross-entropy, written so that large scores cannot overflow.
        loss = np.sum(np.logaddexp(0, scores) - real * scores) / len(words)
        error = (sigmoid(scores) - real) / len(words)
        grads = [np.zeros_like(p) for p in self.params_]
        # A word can be in the batch many times. add.at adds up all its parts.
        np.add.at(grads[0], words, np.einsum("po,pos->ps", error, b))
        np.add.at(grads[1], others, error[:, :, None] * a[:, None, :])
        return float(loss), grads

    def fit(self, sentences):
        """Each sentence is a list of words. text.words() can make one from a string."""
        sentences = [list(sentence) for sentence in sentences]
        self.words_, counts = np.unique([w for s in sentences for w in s], return_counts=True)
        self.index_ = {str(word): i for i, word in enumerate(self.words_)}
        self.luck_ = counts**self.power / np.sum(counts**self.power)
        rng = np.random.default_rng(self.seed)
        n = len(self.words_)
        self.params_ = [rng.normal(0, 1 / np.sqrt(self.size), (n, self.size)), np.zeros((n, self.size))]
        words, neighbours = self.pairs(sentences)
        optimiser = Adam(self.learning_rate)
        self.losses_ = []
        for _ in range(self.epochs):
            losses = []
            order = rng.permutation(len(words))
            for start in range(0, len(words), self.batch_size):
                batch = order[start : start + self.batch_size]
                wrong = rng.choice(n, size=(len(batch), self.negatives), p=self.luck_)
                loss, grads = self.loss_and_gradients(words[batch], neighbours[batch], wrong)
                optimiser.step(self.params_, grads)
                losses.append(loss)
            self.losses_.append(float(np.mean(losses)))
        return self

    def vector(self, word):
        return self.params_[0][self.index_[word]]

    def similarity(self, first, second):
        """The cosine of the angle between two words: 1 is the same direction, 0 is no relation."""
        a, b = self.vector(first), self.vector(second)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    def most_similar(self, word, n=3):
        """The n other words that point most nearly the same way, the closest first."""
        others = [str(w) for w in self.words_ if w != word]
        return sorted(others, key=lambda other: -self.similarity(word, other))[:n]
