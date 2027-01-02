# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Nelder-Mead: walk downhill without slopes, with a triangle that stretches and shrinks
- Change detection (CUSUM): add up small surprises, and notice early that something is different
- Locality-sensitive hashing: put similar rows in the same drawer, for data with many columns
- Gibbs sampling for topics: what is a pile of texts about, if nobody has sorted them?
- Monte Carlo tree search: find a good move by playing many random games to the end
- Learning to rank: put things in order from pairs such as "this one before that one", with columns

## Projects
- Round trip: nearest town first, only downhill, or simulated annealing, on made-up towns
- Slow and fast: does time warping name made-up gestures better than comparing point by point?
- Fair table: made-up leagues where some only play weak teams, by number of wins against Bradley-Terry
