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
