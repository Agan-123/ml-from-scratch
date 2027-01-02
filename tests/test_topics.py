from itertools import product
from math import lgamma

import numpy as np
import pytest

from mlscratch.text import WordCounter
from mlscratch.topics import TopicModel


def made_up_texts(n_texts=60, length=40, seed=0):
    """Three topics with five words each, and texts that mix them."""
    rng = np.random.default_rng(seed)
    topics = np.kron(np.eye(3), np.full(5, 0.2))
    mixes = rng.dirichlet(np.full(3, 0.2), n_texts)
    return np.array([rng.multinomial(length, mix @ topics) for mix in mixes]), topics, mixes


def test_finds_the_topics_and_the_mixes():
    counts, topics, mixes = made_up_texts()
    model = TopicModel(3, sweeps=60, warm_up=30).fit(counts)
    order = [int(np.argmax(model.topic_words_ @ topic)) for topic in topics]
    assert sorted(order) == [0, 1, 2]
    np.testing.assert_allclose(model.topic_words_[order], topics, atol=0.06)
    assert np.mean(np.abs(model.text_topics_[:, order] - mixes)) < 0.04


def log_chance(topics, texts, words, n_topics, n_words, alpha, beta):
    """The exact log chance of giving these topics to the single words, up to a constant."""
    in_text, in_topic = np.zeros((max(texts) + 1, n_topics)), np.zeros((n_topics, n_words))
    for topic, text, word in zip(topics, texts, words):
        in_text[text, topic] += 1
        in_topic[topic, word] += 1
    total = sum(lgamma(n + alpha) for n in in_text.ravel()) + sum(lgamma(n + beta) for n in in_topic.ravel())
    return total - sum(lgamma(row.sum() + n_words * beta) for row in in_topic)


def test_draws_each_answer_as_often_as_it_should():
    # Two tiny texts with 5 single words have only 32 answers, so the truth can be worked out.
    counts = np.array([[2, 1, 0], [0, 1, 1]])
    texts, words = [0, 0, 0, 1, 1], [0, 0, 1, 1, 2]
    answers = list(product(range(2), repeat=5))
    chances = np.exp([log_chance(a, texts, words, 2, 3, 0.5, 0.4) for a in answers])
    chances /= chances.sum()

    model = TopicModel(2, alpha=0.5, beta=0.4)
    model._start(counts)
    drawn = np.zeros(32)
    for _ in range(20_000):
        model._sweep()
        drawn[int("".join(map(str, model._topics)), 2)] += 1
    np.testing.assert_allclose(drawn / drawn.sum(), chances, atol=0.012)


def test_the_counts_stay_right():
    counts, _, _ = made_up_texts(10)
    model = TopicModel(4, sweeps=5, warm_up=2).fit(counts)
    np.testing.assert_array_equal(model._in_topic.sum(axis=0), counts.sum(axis=0))
    np.testing.assert_array_equal(model._in_text.sum(axis=1), counts.sum(axis=1))
    np.testing.assert_array_equal(model._in_topic.sum(axis=1), model._size)
    np.testing.assert_allclose(model.topic_words_.sum(axis=1), 1)
    np.testing.assert_allclose(model.text_topics_.sum(axis=1), 1)


def test_top_words_of_short_texts():
    texts = ["ball goal team goal", "team ball ball", "bread oven flour", "flour bread bread oven"] * 5
    counter = WordCounter()
    model = TopicModel(2).fit(counter.fit_transform(texts))
    groups = {frozenset(top) for top in model.top_words(counter.vocabulary_, 3)}
    assert groups == {frozenset({"ball", "goal", "team"}), frozenset({"bread", "oven", "flour"})}


def test_bad_input_is_refused():
    for bad in ([[0, 0]], [[1, -1]], [[0.5, 1]], [1, 2]):
        with pytest.raises(ValueError):
            TopicModel(2).fit(bad)
    with pytest.raises(ValueError):
        TopicModel(0)
    with pytest.raises(ValueError):
        TopicModel(2, sweeps=5, warm_up=5)
