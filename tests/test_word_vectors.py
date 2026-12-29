import numpy as np
import pytest

from mlscratch.word_vectors import SkipGram

PETS, FRUITS = ["cat", "dog", "hamster"], ["apple", "pear", "plum"]


@pytest.fixture(scope="module")
def small_world():
    """Made-up sentences with one pet or one fruit each, so two pets never meet."""
    rng = np.random.default_rng(0)
    sentences = []
    for _ in range(600):
        if rng.random() < 0.5:
            sentences.append(["the", rng.choice(PETS), rng.choice(["sleeps", "runs", "barks"])])
        else:
            sentences.append(["the", rng.choice(FRUITS), rng.choice(["tastes", "ripens", "falls"])])
    return SkipGram(size=5, epochs=25).fit(sentences)


def test_pairs_are_the_words_in_the_window():
    model = SkipGram(window=1)
    model.index_ = {"a": 0, "b": 1, "c": 2}
    words, neighbours = model.pairs([["a", "b", "c"], ["c", "a"]])
    assert list(zip(words, neighbours)) == [(0, 1), (1, 0), (1, 2), (2, 1), (2, 0), (0, 2)]
    model.window = 2
    assert len(model.pairs([["a", "b", "c"]])[0]) == 6


def test_gradients_match_numerical_ones():
    rng = np.random.default_rng(0)
    model = SkipGram()
    model.params_ = [rng.normal(size=(4, 3)), rng.normal(size=(4, 3))]
    # Words and wrong neighbours come more than once, so their parts must add up.
    batch = np.array([0, 0, 2]), np.array([1, 3, 1]), np.array([[2, 2], [1, 0], [3, 1]])
    _, grads = model.loss_and_gradients(*batch)
    for param, grad in zip(model.params_, grads):
        numerical = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + 1e-6
            up = model.loss_and_gradients(*batch)[0]
            param[i] = old - 1e-6
            down = model.loss_and_gradients(*batch)[0]
            param[i] = old
            numerical[i] = (up - down) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-8)


def test_words_with_the_same_neighbours_become_similar(small_world):
    for group in (PETS, FRUITS):
        for word in group:
            assert set(small_world.most_similar(word, 2)) == set(group) - {word}
    assert small_world.similarity("cat", "dog") > 0.8 > small_world.similarity("cat", "pear")
    assert small_world.losses_[-1] < small_world.losses_[0]


def test_scores_measure_how_much_more_often_words_meet_than_by_luck():
    # Every word is mostly followed by the next letter. With 5 numbers for 5 words,
    # nothing stops the model from reaching the best score for every pair.
    rng = np.random.default_rng(1)
    follow = 0.1 + 0.5 * np.roll(np.eye(5), 1, axis=1)
    letters = [0]
    for _ in range(20000):
        letters.append(rng.choice(5, p=follow[letters[-1]]))
    sentence = [list("abcde")[i] for i in letters]
    model = SkipGram(size=5, window=1, negatives=2, epochs=15, learning_rate=0.003).fit([sentence])

    words, neighbours = model.pairs([sentence])
    table = np.zeros((5, 5))
    np.add.at(table, (words, neighbours), 1)
    best = np.log(table / table.sum(axis=1, keepdims=True) / (2 * model.luck_))
    np.testing.assert_allclose(model.params_[0] @ model.params_[1].T, best, atol=0.12)
    assert best.max() - best.min() > 1  # there was something to learn


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        SkipGram(size=0)
    with pytest.raises(ValueError):
        SkipGram().fit([["alone"], ["words"]])
