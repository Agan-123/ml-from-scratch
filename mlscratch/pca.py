"""PCA: describe data with fewer columns while losing as little as possible."""

import numpy as np


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.n_components <= min(X.shape):
            raise ValueError("n_components must be between 1 and the smaller side of X")
        self.mean_ = X.mean(axis=0)
        # The rows of vt are the directions of most spread, strongest first.
        _, strength, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.components_ = vt[: self.n_components]
        variance = strength**2
        self.explained_ratio_ = (variance / variance.sum())[: self.n_components]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        """Back to the original columns, without the detail that was dropped."""
        return np.asarray(Z) @ self.components_ + self.mean_
