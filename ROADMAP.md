# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Byte-pair encoding: how language models cut text into pieces
- Gradient boosting for more than two classes
- Kernel PCA: PCA that can unroll rings and moons
- Random Fourier features: kernel methods for data with many rows
- Double Q-learning: why taking the best of noisy values makes you too hopeful
- Bandits: which of several slot machines to play next, with upper confidence bounds and Thompson sampling
- Word vectors (skip-gram): words that appear in the same places get similar numbers
- Quantile regression: predict a range instead of one number
- Conformal prediction: ranges that hold as often as promised, around any model
- Spectral clustering: find groups by cutting a graph of neighbours
- Non-negative matrix factorisation: build digits from parts that can only be added
- Independent component analysis: take apart signals that were mixed together
- Variational autoencoder: an autoencoder that can make up new rows
- Shapley values: share out one prediction fairly between the columns

## Projects
- The next experiment: a Gaussian process picks which settings to try next, against a grid and random tries
- How far back can it remember? A recurrent layer against attention, on ever longer sequences
- Digits with noise: an autoencoder that learns to clean them, compared with PCA
- What does one transformer block do instead of a look-up? Test the rules it could be using, as asked in two_blocks
- Wrong labels: train on digits where some labels are false, and see which models suffer least
- A score too good to be true: pick columns before cross-validation, and pure noise looks predictable
- Many rows: a kernel SVM against random Fourier features, in accuracy and in time
