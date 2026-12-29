"""Old data: a model meets rows that slowly change, and must notice that it is out of date.

A model learns from the first 10 days and then goes to work. Every day it predicts 50 new
rows, and afterwards the true labels come in. The data is made up, in three worlds:

    nothing changes
    the rule turns     from day 40 to 80 the labels come to depend on another column, while
                       the inputs look the same as ever
    the inputs slide   from day 40 to 80 the rows move to a new area, but the rule stays

When should the model be trained again? Two of the plans below wait for an alarm: one for a
rise in the mistakes of the last 5 days, the other for a move in the mean of a column.

What came out:

- If the rule turns, a model that is never trained again falls from 88.2 % to 49.8 %, which
  is a coin flip. The alarm on the inputs stays silent in all 20 runs: nothing about the
  inputs is unusual. Only the labels can show it.
- More data is not better when it is old. Training every day on all rows is the best plan
  as long as the rule stays, but after the turn it gets only 64.7 %, because the old rows
  vote for the old rule. The last 10 days alone get 87.9 %.
- The alarm on mistakes gets 85.0 % after the turn, with 3 trainings instead of 110. It came
  first on day 52 in the median run, 12 days after the change began. That is the price of
  waiting until it cannot be luck. It also rang for nothing in 3 of 20 runs where nothing
  changed.
- If only the inputs slide, the old model falls to 85.0 %, although the rule never changed.
  Its line was slightly wrong from the start, and that matters more far from the rows it
  has seen. Here the alarm on the inputs is the better one: it rang in all 20 runs, and the
  alarm on mistakes in 7.

Run from the main folder: python -m projects.old_data
"""

import numpy as np

from mlscratch.metrics import accuracy
from mlscratch.ridge import Ridge

DAYS, PER_DAY = 120, 50
START, END = 40, 80  # the days between which the world changes
FIRST = 10  # the days of rows for the first model
RUNS = 20
WORLDS = ("nothing changes", "the rule turns", "the inputs slide")


def world(name, seed):
    """DAYS tables of rows with labels. The rule is a line through two columns."""
    rng = np.random.default_rng(seed)
    days = []
    for day in range(DAYS):
        change = np.clip((day - START) / (END - START), 0, 1)
        X = rng.normal(size=(PER_DAY, 2))
        angle = 0.0
        if name == "the rule turns":
            angle = change * np.pi / 2  # in the end only the other column matters
        elif name == "the inputs slide":
            X[:, 1] += 3 * change  # along the border, so the old rule stays right
        y = (X @ [np.cos(angle), np.sin(angle)] > 0).astype(int)
        wrong = rng.random(PER_DAY) < 0.1
        days.append((X, np.where(wrong, 1 - y, y)))
    return days


class LineBetween:
    """Ridge regression on the labels 0 and 1. It is solved in one go, which matters here,
    as the models are trained thousands of times."""

    def __init__(self, days):
        X, y = (np.concatenate(part) for part in zip(*days))
        self.ridge = Ridge(alpha=1.0).fit(X, y)

    def predict(self, X):
        return (self.ridge.predict(X) > 0.5).astype(int)


def never(day, days, state):
    return None


def every_day(day, days, state):
    return days[:day]


def last_ten(day, days, state):
    return days[day - FIRST : day]


def error_alarm(day, days, state):
    """Retrain when the last 5 days have clearly more mistakes than the first 5 after training."""
    mistakes = state["mistakes"]
    if len(mistakes) < 10:
        return None
    before, now = np.mean(mistakes[:5]), np.mean(mistakes[-5:])
    luck = np.sqrt(2 * max(before * (1 - before), 0.01) / (5 * PER_DAY))
    return days[day - 5 : day] if now > before + 3 * luck else None


def input_alarm(day, days, state):
    """Retrain when the mean of a column has clearly moved. This needs no labels."""
    if len(state["mistakes"]) < 5:
        return None
    old = np.concatenate([X for X, _ in state["trained_on"]])
    now = np.concatenate([X for X, _ in days[day - 5 : day]])
    luck = np.sqrt(old.var(axis=0) / len(old) + now.var(axis=0) / len(now))
    return days[day - 5 : day] if (np.abs(now.mean(axis=0) - old.mean(axis=0)) > 4 * luck).any() else None


PLANS = {
    "never again": never,
    "every day, on all rows": every_day,
    "every day, on the last 10 days": last_ten,
    "when mistakes rise": error_alarm,
    "when the inputs move": input_alarm,
}


def live(days, plan):
    """Go through the days: first predict the rows of a day, and only then see its labels."""
    state = dict(mistakes=[], trained_on=days[:FIRST])
    model, trained, scores = LineBetween(days[:FIRST]), [], []
    for day in range(FIRST, DAYS):
        chosen = plan(day, days, state)
        if chosen is not None:
            model = LineBetween(chosen)
            trained.append(day)
            state = dict(mistakes=[], trained_on=chosen)
        X, y = days[day]
        scores.append(accuracy(y, model.predict(X)))
        state["mistakes"].append(1 - scores[-1])
    return np.array(scores), trained


def main():
    print(f"{DAYS} days with {PER_DAY} rows each, and 10 % false labels, so 90 % is the best possible.")
    print(f"The change goes on from day {START} to day {END}. Mean of {RUNS} runs.")
    for name in WORLDS:
        print(f"\n{name[0].upper() + name[1:]}")
        print(f"{'train again':32}{'before':>8}{'during':>8}{'after':>8}{'trainings':>11}{'runs with one':>15}"
              f"{'first (median)':>16}")
        worlds = [world(name, seed) for seed in range(RUNS)]
        for title, plan in PLANS.items():
            runs = [live(days, plan) for days in worlds]
            scores = np.mean([scores for scores, _ in runs], axis=0)
            parts = np.split(scores, [START - FIRST, END - FIRST])
            firsts = [trained[0] for _, trained in runs if trained]
            first = f"day {np.median(firsts):.0f}" if firsts else "-"
            print(f"{title:32}" + "".join(f"{part.mean():8.1%}" for part in parts)
                  + f"{np.mean([len(trained) for _, trained in runs]):11.1f}{len(firsts):15}{first:>16}", flush=True)


if __name__ == "__main__":
    main()
