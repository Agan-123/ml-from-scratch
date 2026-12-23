"""Turn text into numbers: count how often each word appears.

This is called a bag of words, because the order of the words is thrown away:
"dog bites man" and "man bites dog" give the same counts. That loses meaning,
but it is often enough to tell what a message is about.
"""

import re

import numpy as np

# A word is two or more letters, digits or underscores, the same as
# scikit-learn's CountVectorizer by default.
WORD = re.compile(r"(?u)\b\w\w+\b")


def words(text):
    return WORD.findall(text.lower())


class WordCounter:
    """Learn a vocabulary from some texts, then count its words in any text.

    Words that were not in the training texts are ignored, because the model
    has no column for them.
    """

    def fit(self, texts):
        self.vocabulary_ = sorted({w for text in texts for w in words(text)})
        self.index_ = {w: i for i, w in enumerate(self.vocabulary_)}
        return self

    def transform(self, texts):
        counts = np.zeros((len(texts), len(self.vocabulary_)), dtype=int)
        for row, text in enumerate(texts):
            for w in words(text):
                if w in self.index_:
                    counts[row, self.index_[w]] += 1
        return counts

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


class TfidfTransformer:
    """Turn word counts into TF-IDF weights: term frequency times inverse
    document frequency.

    Plain counts treat every word alike, but "the" and "is" appear in almost
    every text and say little about any of them. A word that appears in only
    a few texts says much more about those texts. So each count is multiplied
    by the word's idf, which is large for rare words:

        idf = ln((1 + texts) / (1 + texts that contain the word)) + 1

    The two 1s inside act as if one more text held every word once, so that
    no division by 0 can happen. The + 1 at the end keeps a word that is in
    every text from getting a weight of exactly 0.

    Last, every row is divided by its length (the square root of its sum of
    squares). Otherwise a long text would get big weights just for being
    long. This is the same as scikit-learn's TfidfTransformer with its
    default settings.
    """

    def fit(self, counts):
        counts = np.asarray(counts)
        in_texts = (counts > 0).sum(axis=0)
        self.idf_ = np.log((1 + len(counts)) / (1 + in_texts)) + 1
        return self

    def transform(self, counts):
        weights = np.asarray(counts) * self.idf_
        length = np.linalg.norm(weights, axis=1, keepdims=True)
        # A text with no known words keeps its row of zeros.
        return weights / np.where(length == 0, 1, length)

    def fit_transform(self, counts):
        return self.fit(counts).transform(counts)
