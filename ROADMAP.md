# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Gated recurrent units (GRU): a memory with gates, so that the error does not vanish
- Byte-pair encoding: how language models cut text into pieces
- Gradient boosting for more than two classes
- Kernel PCA: PCA that can unroll rings and moons
- Random Fourier features: kernel methods for data with many rows
- Double Q-learning: why taking the best of noisy values makes you too hopeful

## Projects
- Five ways to find groups, compared on shapes that suit some and break others
- Batch normalisation, dropout and early stopping: which one helps the digit network, and when
- Two stacked transformer blocks on the letter patterns, without being given the letter before
- The next experiment: a Gaussian process picks which settings to try next, against a grid and random tries
- How far back can it remember? A recurrent layer against attention, on ever longer sequences
- Digits with noise: an autoencoder that learns to clean them, compared with PCA
- What does one transformer block do instead of a look-up? Test the rules it could be using, as asked in two_blocks
