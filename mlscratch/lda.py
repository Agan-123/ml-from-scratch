"""Linear discriminant analysis (LDA): bell curves that share one shape.

Gaussian naive Bayes gives every class a bell curve, but treats the columns
as unrelated. LDA allows the columns to be related, as height and weight are,
through a covariance matrix. It assumes that every class has the same one,
so the classes differ only in where their centre is:

    shared covariance = mean over all rows of (row - its class mean) outer itself

To classify a row, compare how likely it is under each class's bell curve,
times how common the class is. Because the shape is shared, the curved parts
cancel, and what is left is a straight-line score for each class:

    score = x @ inv(cov) @ mean  -  0.5 * mean @ inv(cov) @ mean  +  ln(prior)

LDA can also compress the data, like PCA (pca.py), but with a different aim.
PCA keeps the directions where the rows spread out most, whatever their
class. LDA looks for the directions where the class centres are far apart
compared with the spread inside each class:

    between = covariance of the class centres (each weighted by its class size)
    within  = the shared covariance above
    best directions: between @ v = value * within @ v, largest values first

With k classes there are at most k - 1 such directions: k centres always lie
in a space of k - 1 dimensions.
"""

import numpy as np

from mlscratch.softmax_regression import softmax


class LinearDiscriminantAnalysis:
    """Columns must not be exact copies of other columns, or constant within
    every class: then the shared covariance cannot be inverted."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, codes = np.unique(y, return_inverse=True)
        self.priors_ = np.bincount(codes) / len(X)
        self.means_ = np.array([X[codes == c].mean(axis=0) for c in range(len(self.classes_))])
        centred = X - self.means_[codes]
        self.covariance_ = centred.T @ centred / len(X)

        self.coef_ = np.linalg.solve(self.covariance_, self.means_.T).T
        self.intercept_ = -0.5 * (self.means_ * self.coef_).sum(axis=1) + np.log(self.priors_)

        overall = X.mean(axis=0)
        spread = self.means_ - overall
        between = (spread * self.priors_[:, None]).T @ spread
        # Solve between @ v = value * within @ v by turning it into an
        # ordinary symmetric problem. With within = L @ L.T (Cholesky),
        # u = L.T @ v gives inv(L) @ between @ inv(L.T) @ u = value * u.
        L = np.linalg.cholesky(self.covariance_)
        inv_L = np.linalg.inv(L)
        values, u = np.linalg.eigh(inv_L @ between @ inv_L.T)
        order = values.argsort()[::-1][: len(self.classes_) - 1]
        self.explained_ratio_ = values[order] / values[order].sum()
        # Each direction is scaled so that the spread inside the classes is 1 along it.
        self.directions_ = inv_L.T @ u[:, order]
        self.mean_ = overall
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_.T + self.intercept_

    def predict_proba(self, X):
        return softmax(self.decision_function(X))

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]

    def transform(self, X, dimensions=None):
        """Project onto the directions that separate the classes best."""
        return (np.asarray(X, dtype=float) - self.mean_) @ self.directions_[:, :dimensions]
