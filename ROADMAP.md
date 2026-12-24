# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Multi-head attention, and a small transformer block with layer normalisation
- Elastic net: ridge and lasso in one model
- t-SNE, to draw data with many columns on a flat map
- Isotonic regression and calibration curves, to make probabilities honest
- Q-learning on a small made-up grid world
- Matrix factorisation, to fill in missing ratings

## Projects
- Five ways to find groups, compared on shapes that suit some and break others
- Batch normalisation, dropout and early stopping: which one helps the digit network, and when
- Pixels of digits as a map: PCA, LDA and t-SNE side by side
- Rare tumours: when accuracy and AUC look good and average precision does not
- Recommend made-up films from a table of ratings with many gaps
