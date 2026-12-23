import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from mlscratch.text import TfidfTransformer, WordCounter, words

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


def test_tfidf_matches_sklearn():
    counter = WordCounter().fit(TEXTS)
    tfidf = TfidfTransformer().fit(counter.transform(TEXTS))
    theirs = TfidfVectorizer().fit(TEXTS)
    np.testing.assert_allclose(tfidf.idf_, theirs.idf_)
    new = ["free notes now", "words words words", "nothing known here"]
    np.testing.assert_allclose(tfidf.transform(counter.transform(new)), theirs.transform(new).toarray())


def test_rare_words_weigh_more_and_rows_have_length_one():
    texts = ["the cat sat", "the dog sat", "the dog ran"]
    counter = WordCounter().fit(texts)
    weights = TfidfTransformer().fit_transform(counter.transform(texts))
    first = dict(zip(counter.vocabulary_, weights[0]))
    # "the" is in every text, "sat" in two, "cat" in only this one.
    assert first["cat"] > first["sat"] > first["the"] > 0
    np.testing.assert_allclose(np.linalg.norm(weights, axis=1), 1)


def test_a_word_in_every_text_gets_the_smallest_idf_of_one():
    idf = TfidfTransformer().fit([[1, 2], [3, 0], [1, 0]]).idf_
    assert idf[0] == 1
    assert idf[1] == pytest.approx(np.log(4 / 2) + 1)
