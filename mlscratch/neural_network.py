"""A neural network for classification, trained with backpropagation.

The network is a stack of layers. Each layer multiplies its input by a weight
matrix, adds a bias, and, except for the last layer, applies ReLU, which
keeps positive numbers and turns negative ones into 0. Without that bend, any
number of layers would add up to one straight-line model. The last layer
gives one score per class, and softmax turns the scores into probabilities.

Training walks downhill on the cross-entropy loss, as softmax regression does.
Backpropagation finds the gradient for every weight with the chain rule,
starting at the output and going back one layer at a time:

    output error  = (probabilities - true answers) / rows
    weight grad   = (input to this layer).T @ error
    error further back = (error @ weights.T), zeroed where ReLU gave 0

Each step uses a small random batch of rows instead of all of them. That is
much cheaper, and the noise it adds even helps to escape poor spots.

Dropout switches off a random share of the hidden units at every training
step. The network cannot lean on any single unit, so it learns several ways to
reach each answer, which usually makes it better on new data. The units that
stay on are scaled up by 1 / (1 - dropout), so that the average signal is the
same as when nothing is dropped, and nothing is dropped when predicting.

Early stopping sets some training rows aside as a validation set and checks
the loss on them after every pass. When the network starts to learn the
training rows by heart, that loss stops falling and starts to rise. Training
stops after `patience` passes without a new best, and the best weights are
put back.
"""

import numpy as np

from mlscratch.optimisers import make_optimiser
from mlscratch.softmax_regression import softmax


class MLPClassifier:
    """hidden gives the size of each hidden layer. Scale the columns first.

    optimiser is "sgd", "momentum", "rmsprop" or "adam"; see optimisers.py.
    RMSProp and Adam usually want a smaller learning rate, such as 0.001.
    validation_fraction above 0 turns on early stopping with that share of rows.
    dropout is the share of hidden units switched off at each training step.
    """

    def __init__(self, hidden=(32,), learning_rate=0.1, epochs=100, batch_size=32, l2=0.0, dropout=0.0,
                 optimiser="sgd", validation_fraction=0.0, patience=10, seed=0):
        self.hidden = tuple(hidden)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be at least 0 and below 1")
        self.l2 = l2
        self.dropout = dropout
        self.optimiser = optimiser
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.seed = seed

    def _start(self, n_in, n_out, rng):
        """He initialisation: random weights with spread sqrt(2 / inputs).

        Equal starting weights would make every unit in a layer learn the
        same thing. The spread keeps signals from shrinking or exploding as
        they pass through ReLU layers.
        """
        sizes = (n_in, *self.hidden, n_out)
        self.params_ = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.params_ += [rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)]

    def _forward(self, X, rng=None):
        """Return the input of every layer, the output probabilities, and the
        dropout scaling of each hidden layer. Dropout happens only when a
        random generator is given, which training does."""
        inputs, scales = [X], []
        for i in range(0, len(self.params_) - 2, 2):
            hidden = np.maximum(0, inputs[-1] @ self.params_[i] + self.params_[i + 1])
            scale = 1.0
            if rng is not None and self.dropout > 0:
                keep = 1 - self.dropout
                scale = (rng.random(hidden.shape) < keep) / keep
            inputs.append(hidden * scale)
            scales.append(scale)
        scores = inputs[-1] @ self.params_[-2] + self.params_[-1]
        return inputs, softmax(scores), scales

    def loss_and_gradients(self, X, onehot, rng=None):
        """Cross-entropy loss with the L2 penalty, and its gradient for every
        parameter. With rng, dropout is applied."""
        inputs, proba, scales = self._forward(X, rng)
        weights = self.params_[::2]
        loss = -np.mean(np.log(proba[onehot == 1] + 1e-300))
        loss += self.l2 / 2 * sum((w**2).sum() for w in weights)

        grads = [None] * len(self.params_)
        error = (proba - onehot) / len(X)
        for layer in reversed(range(len(weights))):
            grads[2 * layer] = inputs[layer].T @ error + self.l2 * weights[layer]
            grads[2 * layer + 1] = error.sum(axis=0)
            if layer:
                # A dropped unit passed nothing on, so no error flows back through it.
                error = (error @ weights[layer].T) * (inputs[layer] > 0) * scales[layer - 1]
        return float(loss), grads

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, codes = np.unique(y, return_inverse=True)
        onehot = np.eye(len(self.classes_))[codes]
        rng = np.random.default_rng(self.seed)
        if self.validation_fraction > 0:
            rows = rng.permutation(len(X))
            n_val = max(1, round(len(X) * self.validation_fraction))
            val, rows = rows[:n_val], rows[n_val:]
            X_val, onehot_val = X[val], onehot[val]
            X, onehot = X[rows], onehot[rows]
        self._start(X.shape[1], len(self.classes_), rng)
        optimiser = make_optimiser(self.optimiser, self.learning_rate)
        self.losses_, self.val_losses_ = [], []
        best, waited = np.inf, 0
        for epoch in range(self.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                batch = order[start : start + self.batch_size]
                _, grads = self.loss_and_gradients(X[batch], onehot[batch], rng)
                optimiser.step(self.params_, grads)
            self.losses_.append(self.loss_and_gradients(X, onehot)[0])
            if self.validation_fraction > 0:
                self.val_losses_.append(self.loss_and_gradients(X_val, onehot_val)[0])
                if self.val_losses_[-1] < best:
                    best, waited, self.best_epoch_ = self.val_losses_[-1], 0, epoch
                    best_params = [p.copy() for p in self.params_]
                else:
                    waited += 1
                    if waited >= self.patience:
                        break
        if self.validation_fraction > 0:
            self.params_ = best_params
        return self

    def predict_proba(self, X):
        return self._forward(np.asarray(X, dtype=float))[1]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
