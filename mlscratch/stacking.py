"""Stacking: a model that learns which of the other models to trust.

You have trained three models, and each is right in places where the others are wrong.
You could take the mean of their answers. But maybe one deserves more trust, and two
always make the same mistakes. How much to trust each is something a model can learn: its
columns are the answers of the other models, and its target is still y.

There is one trap. Do not ask the models about rows that they were trained on. A model
that learns its rows by heart is perfect there, so it would get all the trust, and then
fail on new rows. Every answer must come from a model that has not seen the row. Cut the
rows into k folds, as in cross-validation:

    1. For every fold, train the models on the other folds and note their answers for this
       one. In the end every row has an honest answer from every model.
    2. Train the final model on these answers.
    3. Train the first models again, now on all rows. They will answer for new rows.

Stacking helps most if the models are good in different ways. If they all make the same
mistakes, there is nothing to choose between. With little data, the final model can also
get the trust wrong, so keep it simple: a linear model is the usual choice.
"""

import numpy as np

from mlscratch.cross_validation import k_fold


class Stacking:
    """make_models is a list of classes or functions that are called with no arguments,
    such as [LinearRegression, lambda: Ridge(alpha=10)], and make_final is one of them.

    To predict a number, leave use as it is. For classes, take use="predict_proba": then
    the final model, a classifier, sees how sure each model is of each class.
    """

    def __init__(self, make_models, make_final, k=5, use="predict", seed=0):
        if not make_models:
            raise ValueError("at least one model is needed")
        if use not in ("predict", "predict_proba"):
            raise ValueError("use must be predict or predict_proba")
        self.make_models = make_models
        self.make_final = make_final
        self.k = k
        self.use = use
        self.seed = seed

    def _answers(self, model, X):
        """What a model says about every row, as one or more columns."""
        answers = np.asarray(getattr(model, self.use)(X), dtype=float)
        return answers.reshape(len(X), -1)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        folds = list(k_fold(len(X), self.k, self.seed))
        if self.use == "predict_proba":
            n_classes = len(np.unique(y))
            if any(len(np.unique(y[train])) < n_classes for train, _ in folds):
                raise ValueError("a class is so rare that one fold holds all its rows")
        columns = []
        for make_model in self.make_models:
            parts = [self._answers(make_model().fit(X[train], y[train]), X[test]) for train, test in folds]
            honest = np.empty((len(X), parts[0].shape[1]))
            for (_, test), part in zip(folds, parts):
                honest[test] = part
            columns.append(honest)
        self.final_ = self.make_final().fit(np.column_stack(columns), y)
        self.models_ = [make_model().fit(X, y) for make_model in self.make_models]
        return self

    def columns(self, X):
        """The answers of all models: the table that the final model works with."""
        X = np.asarray(X, dtype=float)
        return np.column_stack([self._answers(model, X) for model in self.models_])

    def predict(self, X):
        return self.final_.predict(self.columns(X))

    def predict_proba(self, X):
        return self.final_.predict_proba(self.columns(X))
