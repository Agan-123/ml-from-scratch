"""Topic model: what is a pile of texts about, if nobody has sorted them?

Imagine that every text was written like this. First choose how much of each topic it has, such
as 80 % sport and 20 % money. Then, for every word, draw a topic from that mix, and a word from
that topic. This is no way to write, but it can be turned around: which topics would make these
texts likely? The model is called latent Dirichlet allocation (Blei, Ng and Jordan, 2003). It
has nothing to do with lda.py, which only shares the three letters.

Gibbs sampling finds the topics. Give every word in every text a random topic. Then go through
them one by one. Take away the topic of this word, and draw a new one. A topic is likely if

    it is common in this text already       (words of this topic in the text + alpha)
    and it likes this word already          (times it has this word + beta) / (its size + all betas)

At first everything is a mess. But words that appear in the same texts pull each other into the
same topic, and after some sweeps the topics are clear. Nobody told the model what words mean.

alpha says how many topics a text may mix: with a small one, most texts have only one or two.
beta says how many words a topic may have. The first sweeps are thrown away, because they still
remember the random start, and the answer is the mean of the later ones.

The topics come without names: you have to read their top words. They have no order either, so
another seed may give the same topics with other numbers. You must choose how many there are.
The texts are word counts (text.py), so the order of the words is lost. Words like "the" are in
every topic, so take them out first.
"""

import numpy as np


class TopicModel:
    def __init__(self, n_topics, alpha=0.1, beta=0.1, sweeps=100, warm_up=50, seed=0):
        if n_topics < 1 or alpha <= 0 or beta <= 0:
            raise ValueError("n_topics must be at least 1, alpha and beta above 0")
        if not 0 <= warm_up < sweeps:
            raise ValueError("warm_up must be less than sweeps")
        self.n_topics = n_topics
        self.alpha, self.beta = alpha, beta
        self.sweeps, self.warm_up = sweeps, warm_up
        self.seed = seed

    def fit(self, counts):
        """counts has a row for each text and a column for each word.

        topic_words_[t] says how likely each word is in topic t, and text_topics_[d] how much
        of each topic text d has. Every row of both adds up to 1.
        """
        self._start(counts)
        topic_words, text_topics = 0.0, 0.0
        for sweep in range(self.sweeps):
            self._sweep()
            if sweep >= self.warm_up:
                topic_words = topic_words + _shares(self._in_topic + self.beta)
                text_topics = text_topics + _shares(self._in_text + self.alpha)
        kept = self.sweeps - self.warm_up
        self.topic_words_, self.text_topics_ = topic_words / kept, text_topics / kept
        return self

    def _start(self, counts):
        counts = np.asarray(counts)
        if counts.ndim != 2 or counts.min(initial=0) < 0 or not np.array_equal(counts, counts.astype(int)):
            raise ValueError("counts must be a table of whole numbers, none below 0")
        if counts.sum() == 0:
            raise ValueError("there are no words")
        counts = counts.astype(int)
        self._rng = np.random.default_rng(self.seed)
        # One entry for each single word: which text it is in, which word it is, and its topic.
        texts, words = np.nonzero(counts)
        times = counts[texts, words]
        self._texts, self._words = np.repeat(texts, times), np.repeat(words, times)
        self._topics = self._rng.integers(self.n_topics, size=len(self._texts))
        self._in_text = np.zeros((counts.shape[0], self.n_topics))
        self._in_topic = np.zeros((self.n_topics, counts.shape[1]))
        np.add.at(self._in_text, (self._texts, self._topics), 1)
        np.add.at(self._in_topic, (self._topics, self._words), 1)
        self._size = self._in_topic.sum(axis=1)

    def _sweep(self):
        """Draw a new topic for every single word, one after the other."""
        all_betas = self.beta * self._in_topic.shape[1]
        luck = self._rng.random(len(self._topics))
        for i, (text, word) in enumerate(zip(self._texts, self._words)):
            old = self._topics[i]
            self._in_text[text, old] -= 1
            self._in_topic[old, word] -= 1
            self._size[old] -= 1
            likely = (self._in_text[text] + self.alpha) * (self._in_topic[:, word] + self.beta) / (self._size + all_betas)
            steps = likely.cumsum()
            new = min(int(steps.searchsorted(luck[i] * steps[-1], side="right")), self.n_topics - 1)
            self._topics[i] = new
            self._in_text[text, new] += 1
            self._in_topic[new, word] += 1
            self._size[new] += 1

    def top_words(self, vocabulary, n=5):
        """The n most likely words of each topic, to find out what it is about."""
        return [[vocabulary[j] for j in np.argsort(-row, kind="stable")[:n]] for row in self.topic_words_]


def _shares(table):
    return table / table.sum(axis=1, keepdims=True)
