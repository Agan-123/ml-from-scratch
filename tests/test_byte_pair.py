import pytest

from mlscratch.byte_pair import BytePairEncoder

TEXTS = ["the cat sat on the mat", "the dog sat on the log", "the cat and the dog ran and ran"]


def test_joins_by_hand():
    # aa is most common (4 times). Then ab appears twice, and so does aa + a:
    # the lower numbers win, so ab is joined. Then aa + ab appears twice.
    model = BytePairEncoder(merges=10).fit(["aaabdaaabac"])
    assert model.pieces_[256:] == [b"aa", b"ab", b"aaab"]
    assert model.cut("aaabdaaabac") == ["aaab", "d", "aaab", "a", "c"]


@pytest.mark.parametrize("text", [
    "", "the cat", "a word it never saw: xylophone", "  gaps \n\n and\ttabs  ", "caf\u00e9 \u4f60\u597d \U0001f600",
])
def test_every_text_survives_the_round_trip(text):
    model = BytePairEncoder(merges=30).fit(TEXTS)
    assert model.decode(model.encode(text)) == text
    if text.isascii():
        assert "".join(model.cut(text)) == text


def test_common_words_become_one_piece_and_unknown_words_many():
    model = BytePairEncoder(merges=30).fit(TEXTS)
    assert model.cut("on the dog") == ["o", "n", " the", " dog"]
    assert len(model.cut(" zebra")) == 6


def test_more_joins_make_texts_shorter():
    lengths = [len(BytePairEncoder(merges=m).fit(TEXTS).encode(TEXTS[2])) for m in (0, 5, 10, 20)]
    assert lengths[0] == len(TEXTS[2])
    assert lengths == sorted(lengths, reverse=True) and len(set(lengths)) == 4


def test_pieces_never_reach_across_words():
    model = BytePairEncoder(merges=1000).fit(["in the end", "in the end", "in the end"])
    assert model.cut("in the end") == ["in", " the", " end"]


def test_stops_when_no_pair_comes_up_twice():
    assert BytePairEncoder(merges=50).fit(["abcdef"]).joins_ == {}
    assert BytePairEncoder(merges=50).fit([]).encode("ab") == [97, 98]


def test_a_letter_of_two_bytes_can_be_cut_in_the_middle():
    model = BytePairEncoder(merges=0).fit([])
    assert len(model.encode("\u00e9")) == 2
    assert model.decode(model.encode("\u00e9")[:1]) == "\ufffd"


def test_merges_must_not_be_negative():
    with pytest.raises(ValueError):
        BytePairEncoder(merges=-1)
