"""Search notes for the ones most similar to a question.

Every note becomes a row of numbers, one column per word. So does the
question. Two texts about the same thing share words, so their rows point in
about the same direction. Cosine similarity measures that:

    cosine = (a . b) / (|a| * |b|)      1 same direction, 0 no shared word

Dividing by the lengths means that a long note does not win just by being
long. The notes are ranked twice: with plain word counts, and with TF-IDF
weights, where rare words count more than words like "the" and "how".

The notes and questions are made up for this project. The last two questions
use other words than the note that answers them, to show where matching words
stops working.

Run from the main folder: python -m projects.note_search
"""

import numpy as np

from mlscratch.text import TfidfTransformer, WordCounter

# Made-up notes: a short name, then the text.
NOTES = {
    "bread": "Bread dough: mix flour, water, salt and yeast, let the dough rise for two hours, then bake it in a hot oven",
    "soup": "Tomato soup: fry an onion, add the tomatoes and stock, cook for half an hour and blend",
    "pancakes": "Pancakes need flour, milk and eggs. Let the batter rest, and keep the pan hot",
    "tomatoes": "Water the tomatoes in the morning, and tie the plants to a stick when they get tall",
    "roses": "Cut the roses back at the end of winter, just above a bud",
    "compost": "Compost needs green and brown waste. Turn the heap every month so that it gets air",
    "tyre": "Flat bike tyre: take the wheel off, find the hole in the tube, clean it, glue a patch on and pump it up",
    "chain": "Clean the bike chain with a brush, dry it, and put a drop of oil on every link",
    "brakes": "Bike brakes squeal when the pads are dirty or worn. Clean the rim and change the pads",
    "tap": "The kitchen tap drips when the rubber ring is worn. Turn the water off before you open the tap",
    "paint": "Before you paint a wall, fill the holes, sand it, and clean off the dust. Two thin coats are better than one",
    "shelf": "To hang a shelf, find the studs in the wall, drill the holes level and use long screws",
    "backup": "Back up the laptop every week to the external disk, and test that the files open",
    "password": "Use a different password for every account, and keep them in a password manager",
    "wifi": "When the wifi is slow, restart the router first, then move it away from the kitchen",
    "git": "To undo the last git commit but keep the changes, use git reset with the soft option",
    "overfitting": "A model that is good on the training data and bad on new data is overfitting. Use more data or a simpler model",
    "scaling": "Scale the columns before nearest neighbours, or the column with the largest numbers decides the distance",
    "sleep": "To sleep better, go to bed at the same time every day and keep the phone out of the bedroom",
    "running": "For a first five kilometre run, train three times a week and take a rest day in between",
}

# Made-up questions, each with the note that answers it.
QUESTIONS = [
    ("how long does the dough have to rise", "bread"),
    ("how do I repair the hole in a bike tube", "tyre"),
    ("what do I do to the wall before I paint it", "paint"),
    ("when should I water the plants", "tomatoes"),
    ("how do I undo a commit in git", "git"),
    ("the tap in the kitchen drips", "tap"),
    ("the brakes on the bike squeal", "brakes"),
    ("why is the wifi in the bedroom so slow", "wifi"),
    ("why is my model bad on new data", "overfitting"),
    ("what do I do with the roses in winter", "roses"),
    ("how often do I turn the heap", "compost"),
    ("is it better to train every day or to rest in between", "running"),
    ("my bicycle has a puncture", "tyre"),
    ("the internet connection keeps dropping", "wifi"),
]


def cosine(a, b):
    """Cosine similarity of every row of a with every row of b."""
    lengths = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)
    return (a @ b.T) / np.where(lengths == 0, 1, lengths)  # no known word: similarity 0


def main():
    names = np.array(list(NOTES))
    questions = [question for question, _ in QUESTIONS]
    answers = np.array([np.flatnonzero(names == answer)[0] for _, answer in QUESTIONS])
    counter = WordCounter()
    notes = counter.fit_transform(list(NOTES.values()))
    asked = counter.transform(questions)
    tfidf = TfidfTransformer().fit(notes)
    similarity = {
        "word counts": cosine(asked, notes),
        "TF-IDF": cosine(tfidf.transform(asked), tfidf.transform(notes)),
    }
    print(f"{len(NOTES)} made-up notes, {len(notes[0])} different words, {len(QUESTIONS)} questions\n")

    rows = np.arange(len(questions))
    for name, table in similarity.items():
        right = table[rows, answers]
        # Notes at least as similar as the right one. Ties count against it.
        rank = (table >= right[:, None]).sum(axis=1)
        print(f"{name:12} right note first {np.sum(rank == 1):2} / {len(rank)}, "
              f"in the top three {np.sum(rank <= 3):2} / {len(rank)}")

    for name, table in similarity.items():
        print(f"\nBest note by {name}:")
        for i, question in enumerate(questions):
            best = table[i].argmax()
            if table[i, best] == 0:
                print(f"  ----  {question!r}: no word in common with any note")
            else:
                mark = "ok" if best == answers[i] else f"wrong, should be {names[answers[i]]}"
                print(f"  {table[i, best]:.2f}  {question!r}: {names[best]} ({mark})")

    words = np.array(counter.vocabulary_)
    order = np.argsort(tfidf.idf_, kind="stable")
    print("\nWords with the smallest weight: " +
          ", ".join(f"{words[i]} {tfidf.idf_[i]:.1f}" for i in order[:5]))
    print(f"A word found in only one note weighs {tfidf.idf_.max():.1f}")


if __name__ == "__main__":
    main()
