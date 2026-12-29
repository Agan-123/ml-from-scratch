# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Huber regression: a straight line that a few wild values cannot pull away
- Poisson regression: predict counts, which are never below zero
- Kalman filter: follow something that moves, from noisy readings
- Learning rate schedules: warm up, then slow down, and see when it helps
- Contextual bandits: choose a machine when every round comes with a hint
- Local outlier factor: a point is odd if it is lonelier than its own neighbours
- Bayesian linear regression: many lines that fit, instead of the single best one
- Bootstrap: how much would the answer change with other rows from the same source?
- Particle filter: follow something that moves when the rules are not straight lines
- Stacking: a model that learns which of the other models to trust
- Beam search: write the most likely sequence without trying them all
- Survival curves (Kaplan-Meier): how long things last, when some have not ended yet

## Projects
- Missing values: fill the gaps with a mean, with neighbours or with a model, and see what the gaps cost
- Old data: a model meets rows that slowly change, and must notice that it is out of date
- Three ways to say what matters: Shapley values, shuffled columns and lasso on the same data
- New digits: let the variational autoencoder draw some, and ask a classifier if it can read them
- Lost in a tunnel: a Kalman filter on a made-up drive with no readings for a while
- Honest ranges: conformal prediction on the diabetes data, checked for small and large values apart
