# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Beam search: write the most likely sequence without trying them all
- Survival curves (Kaplan-Meier): how long things last, when some have not ended yet
- Metropolis sampling: draw from a belief when you can only compare two places
- Simulated annealing: a search that sometimes walks uphill, to get out of a small valley
- Cox regression: which columns make things last longer, when some have not ended yet
- K-d tree: find the nearest neighbours without measuring all distances
- Dynamic time warping: compare two curves when one of them is slower
- PageRank: a page matters if pages that matter point to it

## Projects
- Three ways to say what matters: Shapley values, shuffled columns and lasso on the same data
- New digits: let the variational autoencoder draw some, and ask a classifier if it can read them
- Lost in a tunnel: a Kalman filter on a made-up drive with no readings for a while
- City and village: which ways to find odd points cope with crowded and empty areas together?
- Better together: does stacking beat its best member, or only add work?
- When do customers leave: survival curves for made-up subscriptions, and what early leavers hide
- Honest ranges: conformal prediction on the diabetes data, checked for small and large values apart
