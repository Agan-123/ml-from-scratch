"""PageRank: a page matters if pages that matter point to it.

Which of a million pages about cooking should come first? Counting the links to each page is
easy to cheat: make a thousand empty pages that all point to yours. A link should count more
if it comes from a page that matters. But that is a circle: to know which pages matter, you
must already know which pages matter.

Think of a reader who clicks on links at random, for ever. PageRank is the share of the time
spent on each page. A page is visited often if many links lead there, or if a few links lead
there from pages that are visited often. So the circle is no problem. Start by giving every
page the same share, let everybody click once, and again, until nothing changes any more.

Two things would go wrong with this simple reader:

- A page without links is a dead end. From there the reader jumps to any page.
- A few pages that only point to each other are a trap. So at every step the reader follows
  a link only with chance 0.85, and otherwise gets bored and jumps to any page.

Because of the jumps there is exactly one answer, and each round brings the shares closer to
it by a factor of 0.85 or better.

favourites changes where the jumps go. If the reader always goes back to one page, the
shares say which pages matter as seen from there. This works for more than web pages: papers
that cite each other, people who follow each other, teams that lose to each other.
"""

import numpy as np


def pagerank(links, follow=0.85, favourites=None, tol=1e-12):
    """Return the share of every page. They add up to 1.

    links[i, j] is above 0 if page i points to page j. Larger numbers mean stronger links.
    favourites says how often a jump goes to each page. Without it, all are equal.
    """
    links = np.asarray(links, dtype=float)
    if links.ndim != 2 or links.shape[0] != links.shape[1] or not (links >= 0).all():
        raise ValueError("links must be a square table without negative numbers")
    if not 0 <= follow < 1:
        raise ValueError("follow must be at least 0 and below 1")
    n = len(links)
    jump = np.ones(n) if favourites is None else np.asarray(favourites, dtype=float)
    if jump.shape != (n,) or not (jump >= 0).all() or not jump.sum() > 0:
        raise ValueError("favourites must have a number for every page, none negative and not all 0")
    jump = jump / jump.sum()

    out = links.sum(axis=1)
    dead_end = out == 0
    chances = links / np.where(dead_end, 1, out)[:, None]
    ranks = jump
    while True:
        jumping = 1 - follow + follow * ranks[dead_end].sum()
        new = follow * ranks @ chances + jumping * jump
        if np.abs(new - ranks).sum() < tol:
            return new
        ranks = new
