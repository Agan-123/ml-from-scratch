# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Isolation forest, to find odd points
- Hidden Markov model with the Viterbi algorithm
- Batch normalisation for the neural network
- Grid search: try every combination of settings with cross-validation and keep the best
- Kernel SVM with the RBF kernel, for classes that no straight line can separate
- Mean shift clustering: every point climbs to the most crowded place near it

## Projects
- Choosing the number of groups: the elbow and the silhouette score on made-up blobs
- Finding odd readings among made-up sensor data
- Search made-up notes for the ones most similar to a question, with TF-IDF and cosine similarity
- A causal attention head learns to continue made-up repeating patterns of letters
