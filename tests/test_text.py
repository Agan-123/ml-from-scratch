import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from mlscratch.text import WordCounter, words

TEXTS = [
    "Win a FREE prize now!!! Call 0800 now",
    "Are we still meeting at 6? I'll bring the notes.",
    "a b c: single letters are not words",
    "Café, naïve and über count as words too",
]


def test_matches_sklearn_count_vectorizer():
    ours, theirs = WordCounter(), CountVectorizer()
    np.testing.assert_array_equal(ours.fit_transform(TEXTS), theirs.fit_transform(TEXTS).toarray())
    assert ours.vocabulary_ == list(theirs.get_feature_names_out())


def test_order_is_lost_and_case_is_ignored():
    counter = WordCounter().fit(["dog bites man"])
    np.testing.assert_array_equal(counter.transform(["Man BITES dog"]), [[1, 1, 1]])
    assert words("Now now NOW") == ["now", "now", "now"]


def test_unknown_words_are_ignored():
    counter = WordCounter().fit(["hello world"])
    np.testing.assert_array_equal(counter.transform(["hello there hello"]), [[2, 0]])
