# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Gradient boosting for classification: small trees that add up to log odds
- Gaussian processes: predictions that say how unsure they are
- A recurrent network, trained by backpropagation through time
- An autoencoder: a network that squeezes digits through a narrow middle layer
- Policy gradient: learn behaviour directly, without a table of values

## Projects
- Five ways to find groups, compared on shapes that suit some and break others
- Batch normalisation, dropout and early stopping: which one helps the digit network, and when
- Pixels of digits as a map: PCA, LDA and t-SNE side by side
- Rare tumours: when accuracy and AUC look good and average precision does not
- Honest probabilities: how overconfident is naive Bayes on tumours, and does isotonic regression repair it
- Two stacked transformer blocks on the letter patterns, without being given the letter before
- Slippery floors: how exploring more or less changes what Q-learning finds
