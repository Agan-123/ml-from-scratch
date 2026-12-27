"""Byte-pair encoding: how language models cut text into pieces.

A model needs numbers, so text must be cut into pieces, and every piece gets a
number. Whole words are one choice, as in text.py, but then a new word has no
number at all. Single letters are another, but then the texts get very long.
Byte-pair encoding finds something in between. It starts with single
characters and makes longer pieces out of what is common in the training text:

    1. Count how often each pair of neighbouring pieces appears.
    2. Join the most common pair into one new piece, everywhere.
    3. Go back to step 1, until there are enough pieces.

So a common word soon becomes a single piece, a rare one is spelled with a few
pieces, and an unknown one with many small ones. Nothing is ever impossible to
write.

To cut a new text, the same joins are made in the order in which they were
learned. The first joins are the most common ones, and later ones build on them.

Two details, both as in GPT-2:

- It starts from bytes, not letters. Every text in every language is a row of
  bytes in UTF-8, so 256 first pieces are enough for all of them. A letter such
  as e with an accent is two bytes.
- Pieces never reach across words, and a space belongs to the word after it. So
  " the" is one piece, and it is not the same piece as "the" at the start of a
  text.
"""

import re
from collections import Counter

# A word with the space before it, or a longer gap. Together they cover every text.
CHUNK = re.compile(r" ?\S+|\s+")


def _join(ids, pair, new):
    """Replace every `pair` in ids by `new`, from left to right."""
    out, i = [], 0
    while i < len(ids):
        if tuple(ids[i : i + 2]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BytePairEncoder:
    """merges is how many pieces to add to the first 256. Learning stops early
    when no pair appears twice, as such a join would not make the text simpler."""

    def __init__(self, merges=200):
        if merges < 0:
            raise ValueError("merges must be 0 or more")
        self.merges = merges

    def fit(self, texts):
        # Equal words are always cut in the same way, so each is kept once, with its count.
        counts = Counter(chunk for text in texts for chunk in CHUNK.findall(text))
        words = [(list(chunk.encode()), n) for chunk, n in counts.items()]
        self.pieces_ = [bytes([b]) for b in range(256)]  # piece number i, as bytes
        self.joins_ = {}  # pair of numbers -> number of the new piece, in the order learned
        for _ in range(self.merges):
            pairs = Counter()
            for ids, n in words:
                for pair in zip(ids, ids[1:]):
                    pairs[pair] += n
            # The most common pair. For equal counts, the one with the lowest numbers.
            pair = min(pairs, key=lambda p: (-pairs[p], p), default=None)
            if pair is None or pairs[pair] < 2:
                break
            new = len(self.pieces_)
            self.joins_[pair] = new
            self.pieces_.append(self.pieces_[pair[0]] + self.pieces_[pair[1]])
            words = [(_join(ids, pair, new), n) for ids, n in words]
        return self

    def encode(self, text):
        """The text as a list of piece numbers."""
        done = {}
        result = []
        for chunk in CHUNK.findall(text):
            if chunk not in done:
                ids = list(chunk.encode())
                while len(ids) > 1:
                    # New pieces get rising numbers, so the lowest is the join learned first.
                    pair = min(zip(ids, ids[1:]), key=lambda p: self.joins_.get(p, float("inf")))
                    if pair not in self.joins_:
                        break
                    ids = _join(ids, pair, self.joins_[pair])
                done[chunk] = ids
            result += done[chunk]
        return result

    def decode(self, ids):
        """Back to text. A letter that was cut in the middle is shown as a question mark."""
        return b"".join(self.pieces_[i] for i in ids).decode(errors="replace")

    def cut(self, text):
        """The pieces themselves, to look at."""
        return [self.decode([i]) for i in self.encode(text)]
