# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Word vectors (skip-gram): words that appear in the same places get similar numbers
- Spectral clustering: find groups by cutting a graph of neighbours
- Non-negative matrix factorisation: build digits from parts that can only be added
- Independent component analysis: take apart signals that were mixed together
- Variational autoencoder: an autoencoder that can make up new rows
- Shapley values: share out one prediction fairly between the columns
- Huber regression: a straight line that a few wild values cannot pull away
- Poisson regression: predict counts, which are never below zero
- Kalman filter: follow something that moves, from noisy readings
- Learning rate schedules: warm up, then slow down, and see when it helps
- Contextual bandits: choose a machine when every round comes with a hint

## Projects
- Wrong labels: train on digits where some labels are false, and see which models suffer least
- A score too good to be true: pick columns before cross-validation, and pure noise looks predictable
- Many rows: a kernel SVM against random Fourier features, in accuracy and in time
- Missing values: fill the gaps with a mean, with neighbours or with a model, and see what the gaps cost
- Old data: a model meets rows that slowly change, and must notice that it is out of date
- Three ways to say what matters: Shapley values, shuffled columns and lasso on the same data
- Honest ranges: conformal prediction on the diabetes data, checked for small and large values apart
