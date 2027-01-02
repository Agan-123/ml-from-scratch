"""When do customers leave? Survival curves for made-up subscriptions.

6000 made-up customers signed up at some time during the last two years. There are two kinds:
some only want to try it and leave with a risk of 25 % per month, and the settled ones leave
with 2 %. Help at the start halves the risk for both. No risk ever changes with time, and
the shop does not know who is of which kind.

What came out:

- Looking only at those who left, 8.8 % stay longer than a year. The truth is 56.6 %. The
  Kaplan-Meier curve says 56.9 %, from the same data, because it also uses the customers who
  are still here.
- In the first month 7.4 % leave, and after a year only 2.0 % per month. It looks as if
  customers become loyal. But nobody has changed: those who only try it leave first, so
  their share among those still here falls from 38.8 % to 9.7 %. The early leavers hide this.
- A discount seems to make the risk 2.4 times larger. It does nothing: it only brings more
  people who want to try. Once the model knows who they are, the factor is 1.05, and its
  range holds the true 1.
- The help looks weaker than it is, 0.67 instead of 0.50, and weaker still later on: 0.59 in
  the first two months, and 0.82 in the second year. It kept many people who only try it, so
  after a while there are more of them among the helped ones. This happens although the help
  was given at random.

So a falling curve of risks is no proof of loyalty, and a factor that fades is no proof that
the help wears off. A column that nobody wrote down can do both.

Run from the main folder: python -m projects.customers
"""

import numpy as np

from mlscratch.cox_regression import CoxRegression
from mlscratch.survival import KaplanMeier

N, MONTHS = 6000, 24
RISK_TRYING, RISK_SETTLED = 0.25, 0.02  # the chance to leave, per month
HELP_FACTOR = 0.5


def make_customers(seed=0):
    rng = np.random.default_rng(seed)
    discount, helped = rng.random(N) < 0.5, rng.random(N) < 0.5
    # A discount brings more people who only want to try it. It changes nobody's risk.
    trying = rng.random(N) < np.where(discount, 0.6, 0.2)
    risk = np.where(trying, RISK_TRYING, RISK_SETTLED) * np.where(helped, HELP_FACTOR, 1)
    stays = rng.exponential(1 / risk)
    watched = rng.uniform(0, MONTHS, N)  # how long ago each of them signed up
    return discount, helped, trying, stays, np.minimum(stays, watched), stays <= watched


def main():
    discount, helped, trying, stays, seen, left = make_customers()
    print(f"{N} made-up customers who signed up during the last {MONTHS} months. {left.mean():.1%} have left")

    curve = KaplanMeier().fit(seen, left)
    ways = {
        "truth": lambda t: np.mean(stays > t),
        "only those who left": lambda t: np.mean(seen[left] > t),
        "as if all left today": lambda t: np.mean(seen > t),
        "Kaplan-Meier": lambda t: curve.predict([t])[0],
    }
    print("\nWho stays longer than ...    3 months   12 months   20 months")
    for name, share in ways.items():
        print(f"  {name:24}" + "".join(f"{share(t):12.1%}" for t in (3, 12, 20)))

    print("\nOf those who are still here, how many leave within the next month?")
    print(f"  {'after':10}{'leave':>8}{'only trying it':>17}")
    for t in (0, 3, 6, 12, 20):
        now, later = curve.predict([t, t + 1])
        print(f"  {t:2} months {1 - later / now:8.1%}{np.mean(trying[stays > t]):17.1%}")

    print("\nCox regression: the factor on the risk to leave, with a 95 % range")
    tables = {
        "without knowing who is only trying": {"discount": discount, "helped": helped},
        "knowing it": {"discount": discount, "helped": helped, "only trying": trying},
    }
    for title, columns in tables.items():
        model = CoxRegression().fit(np.column_stack(list(columns.values())).astype(float), seen, left)
        print(f"  {title}")
        for name, weight, spread in zip(columns, model.coef_, model.spread_):
            low, high = np.exp(weight - 1.96 * spread), np.exp(weight + 1.96 * spread)
            print(f"    {name:14}{np.exp(weight):6.2f}  ({low:.2f} to {high:.2f})")
    print(f"  True factors: discount 1, helped {HELP_FACTOR}, only trying {RISK_TRYING / RISK_SETTLED:.1f}")

    print("\nThe factor of the help, without knowing who is only trying, by month")
    for start, end in ((0, 2), (2, 6), (6, 12), (12, 24)):
        # Only those still here at the start, and nobody is watched beyond the end.
        here = seen > start
        model = CoxRegression().fit(helped[here, None].astype(float), np.minimum(seen[here], end) - start,
                                    left[here] & (seen[here] <= end))
        print(f"  months {start:2} to {end:2}{np.exp(model.coef_[0]):8.2f}")


if __name__ == "__main__":
    main()
