"""Recommend made-up films from a table of ratings that is mostly empty.

300 made-up people each rated a few of 24 made-up films with 1 to 5 stars.
Behind the scenes every film has some action, humour and romance, and every
person likes each of these more or less. The model never sees that. It only
gets the table of stars, and has to guess the missing ones.

A fifth of the ratings is hidden for the test. Another part is set aside to
choose the settings, so that the test ratings play no role in that choice.

There are three kinds of content, yet two numbers per film turn out to be
enough. The three add up to nearly the same total for every film, so knowing
two of them almost gives the third.

Run from the main folder: python -m projects.film_ratings
"""

import numpy as np

from mlscratch.matrix_factorisation import MatrixFactorisation

KINDS = ("action", "humour", "romance")
# How much action, humour and romance each made-up film has.
FILMS = {
    "Rocket at Dawn": (3, 0, 0), "The Last Convoy": (3, 0, 0), "Storm Runners": (3, 0, 0),
    "Steel Harbour": (3, 0, 0), "Night of the Comet Wolves": (3, 0, 0), "Escape from Level Nine": (3, 0, 0),
    "My Neighbour's Goat": (0, 3, 0), "Three Dentists": (0, 3, 0), "The Wrong Suitcase": (0, 3, 0),
    "Grandma Robs a Bank": (0, 3, 0), "Pancakes for the Mayor": (0, 3, 0), "Office of Mistakes": (0, 3, 0),
    "Letters to Lisbon": (0, 0, 3), "A Summer by the Lake": (0, 0, 3), "The Pianist's Garden": (0, 0, 3),
    "Dancing in the Rain Again": (0, 0, 3), "Two Tickets North": (0, 0, 3), "Before the Snow Melts": (0, 0, 3),
    "Spies in Slippers": (2, 2, 0), "Clumsy Commando": (2, 2, 0),
    "Love in the Lift": (0, 2, 2), "Wedding of Errors": (0, 2, 2),
    "Hearts under Fire": (2, 0, 2), "The Captain's Promise": (2, 0, 2),
}
TITLES = list(FILMS)


def make_ratings(rng, people=300):
    """Stars from 1 to 5 in a table of people by films, with np.nan for films not seen."""
    traits = np.array(list(FILMS.values())) / 3
    traits = traits - traits.mean(axis=0)
    tastes = rng.normal(0, 1.3, (people, 3))
    stars = (3.3 + rng.normal(0, 0.4, (people, 1)) + rng.normal(0, 0.4, len(FILMS))
             + tastes @ traits.T + rng.normal(0, 0.5, (people, len(FILMS))))
    stars = np.clip(np.round(stars), 1, 5)
    # Some people see many films, others only a few.
    seen = rng.random(stars.shape) < rng.uniform(0.15, 0.6, (people, 1))
    return np.where(seen, stars, np.nan)


def hide(table, share, rng):
    """Split the known cells: a table with some of them removed, and a mask of those."""
    hidden = ~np.isnan(table) & (rng.random(table.shape) < share)
    return np.where(hidden, np.nan, table), hidden


def error(guess, table, cells):
    """The typical error in stars (root mean squared error)."""
    guess = np.clip(np.broadcast_to(guess, table.shape), 1, 5)
    return np.sqrt(np.mean((guess - table)[cells] ** 2))


def main():
    rng = np.random.default_rng(0)
    table = make_ratings(rng)
    train, test_cells = hide(table, 0.2, rng)
    fit_part, val_cells = hide(train, 0.2, rng)
    print(f"{table.shape[0]} people, {table.shape[1]} films, {np.isnan(table).mean():.0%} of the table is empty")
    print(f"{(~np.isnan(train)).sum()} ratings to learn from, {test_cells.sum()} hidden for the test\n")

    penalties = (0.3, 1, 3, 10)
    sizes = (0, 1, 2, 3, 5, 8)
    print("Error in stars on the ratings set aside for choosing the settings:")
    print(f"{'numbers per film':>18}" + "".join(f"  penalty {p:<4}" for p in penalties))
    results = {}
    for size in sizes:
        for penalty in penalties:
            guess = MatrixFactorisation(size, penalty).fit(fit_part).predict()
            results[size, penalty] = error(guess, table, val_cells)
        print(f"{size:>18}" + "".join(f"{results[size, p]:14.3f}" for p in penalties))
    size, penalty = min(results, key=results.get)
    best_plain = min(penalties, key=lambda p: results[0, p])

    model = MatrixFactorisation(size, penalty).fit(train)
    print("\nError in stars on the hidden test ratings:")
    for name, guess in {
        "the mean of all ratings": np.nanmean(train),
        "the mean of each film": np.nanmean(train, axis=0),
        "biases of people and films": MatrixFactorisation(0, best_plain).fit(train).predict(),
        f"{size} numbers per film, penalty {penalty}": model.predict(),
    }.items():
        print(f"  {name:34}{error(guess, table, test_cells):.3f}")

    print("\nThe same model, for people with few and with many ratings to learn from:")
    counts = (~np.isnan(train)).sum(axis=1)
    for low, high in ((0, 4), (5, 8), (9, 24)):
        cells = test_cells & ((counts >= low) & (counts <= high))[:, None]
        print(f"  {low:2} to {high:2} ratings: {error(model.predict(), table, cells):.3f}  ({cells.sum()} test ratings)")

    directions = model.traits_ / np.linalg.norm(model.traits_, axis=1, keepdims=True)
    alike = directions @ directions.T
    np.fill_diagonal(alike, -1)
    print("\nFilms with the most similar learned numbers:")
    for title in ("Three Dentists", "Steel Harbour", "Letters to Lisbon", "Spies in Slippers"):
        nearest = alike[TITLES.index(title)].argsort()[::-1][:3]
        print(f"  {title}: " + ", ".join(TITLES[i] for i in nearest))

    person = int(np.argmin(np.abs(counts - 8)))  # the first person with 8 ratings
    print("\nOne person's ratings:")
    for i in np.argsort(-np.nan_to_num(train[person]))[: counts[person]]:
        print(f"  {train[person, i]:.0f}  {TITLES[i]}")
    unseen = np.where(np.isnan(train[person]), model.predict()[person], -np.inf)
    print("What the model recommends to them:")
    for i in unseen.argsort()[::-1][:3]:
        print(f"  {np.clip(unseen[i], 1, 5):.1f}  {TITLES[i]}")


if __name__ == "__main__":
    main()
