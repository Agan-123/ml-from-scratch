"""Beam search: write the most likely sequence without trying them all.

A language model says how likely each next piece is, after the pieces so far. The chance of
a whole text is the product of these chances. Which text is the most likely one? With 50
pieces to choose from and 10 steps there are 50 ** 10 texts, far too many to try.

The quick way is to take the most likely piece at every step. This is called greedy, and it
can walk into a trap. Say

    "the" has a chance of 0.6, and whatever follows it at most 0.5:   0.6 * 0.5 = 0.30
    "a"   has a chance of 0.4, and one thing follows it with 0.9:     0.4 * 0.9 = 0.36

Greedy takes "the", and can never go back.

Beam search keeps several beginnings alive, the beam. At every step it makes all sequences
that are one piece longer, and keeps the best `width` of them. Width 1 is the greedy way.
With a very large width nothing is ever thrown away, and the answer is exact. In between, a
beginning that looks bad now and would be great later can still be lost. So the answer is
usually good, but nothing promises that it is the best.

The Viterbi algorithm (hidden_markov.py) is exact and fast, but only works if the next step
depends on nothing but the present state. A language model looks at the whole text so far.

The chances are kept as logarithms, which are added up. Every new piece makes the sum lower,
so when sequences may stop at an end sign, short ones have an advantage. length_power works
against this. Sequences are compared by

    log chance / length ** length_power

With 0 this is the plain chance, and with 1 the mean per piece.
"""

import numpy as np


def beam_search(log_chances, steps, width, start=(), end=None, length_power=0.0):
    """Return up to width pairs (sequence, log chance), best first.

    log_chances takes a tuple of symbols, the sequence so far, and returns the logarithm of
    the chance of every possible next symbol. Symbols are the numbers 0, 1, 2 and so on.
    A sequence is finished when it reaches the symbol `end`, or after `steps` new symbols.
    The chance and the length do not count the symbols of `start`.
    """
    if steps < 1 or width < 1:
        raise ValueError("steps and width must be at least 1")
    start = tuple(start)

    def rank(found):
        sequence, score = found
        return score / (len(sequence) - len(start)) ** length_power

    beam, finished = [(start, 0.0)], []
    for _ in range(steps):
        longer = []
        for sequence, score in beam:
            chances = np.asarray(log_chances(sequence), dtype=float)
            # No sequence can have more than width children in the next beam.
            for symbol in np.argsort(-chances, kind="stable")[:width]:
                if chances[symbol] > -np.inf:
                    longer.append((sequence + (int(symbol),), score + float(chances[symbol])))
        # All of these have the same length, so the plain chance is enough to compare them.
        longer.sort(key=lambda found: -found[1])
        beam = []
        for found in longer[:width]:
            (finished if found[0][-1] == end else beam).append(found)
        if not beam:
            break
    return sorted(finished + beam, key=rank, reverse=True)[:width]
