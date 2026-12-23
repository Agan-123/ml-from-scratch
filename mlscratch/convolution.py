"""A convolution layer: small filters that slide over an image.

A normal network layer gives every pixel its own weight, so a stroke that
moves one pixel to the left looks like a brand new input. A convolution layer
instead learns a few small filters, such as 3 x 3 squares of weights, and
slides each one over every position of the image. At each position it
multiplies the filter by the patch of pixels under it and adds everything up.
The result is a new image, called a feature map, that is bright wherever the
patch looked like the filter.

    the same filter is used everywhere, so it finds a pattern wherever it is
    a 3 x 3 filter has only 9 weights per input channel, however big the image

Images come as arrays of shape (rows, channels, height, width). A grey image
has 1 channel; the feature maps of one layer are the channels of the next.

Padding adds a border of zeros around the image first. With a 3 x 3 filter, a
padding of 1 makes the feature map as big as the image. Without it, the map
loses size - 1 pixels in each direction, because the filter must fit inside.

Backward pass. Every output pixel is (patch * filter).sum() + bias, so:

    filter grad  = sum over all positions of (output grad) * (patch there)
    bias grad    = sum of all output grads of that filter
    input grad   = every pixel collects (output grad) * (filter weight) from
                   each position where the filter covered it

Strictly speaking this is cross-correlation: true convolution would flip the
filter first. Machine learning libraries all skip the flip, because the
network learns the filter either way.

Max pooling then shrinks each feature map: it cuts the map into 2 x 2 squares
and keeps only the largest number of each. A pattern found one pixel to the
left usually still lands in the same square, so small shifts stop mattering,
and the next layer has 4 times fewer numbers to look at. In the backward
pass, only the pixel that was the largest gets the gradient; the other three
did not change the output.

ConvNetClassifier puts it all together into a small convolutional network:

    image -> convolution -> ReLU -> max pooling -> one dense layer -> softmax
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from mlscratch.optimisers import make_optimiser
from mlscratch.softmax_regression import softmax


class Conv2D:
    """filters is the number of filters, which is the number of output channels.

    Call forward, then backward with the gradient of the loss for the output.
    backward stores the gradients of the weights in grads_ and returns the
    gradient for the input, so that the layer before can continue.
    """

    def __init__(self, in_channels, filters, size=3, padding=0, seed=0):
        self.size = size
        self.padding = padding
        rng = np.random.default_rng(seed)
        fan_in = in_channels * size * size
        # He initialisation, as in neural_network.py.
        self.weights = rng.normal(0, np.sqrt(2 / fan_in), (filters, in_channels, size, size))
        self.bias = np.zeros(filters)

    @property
    def params(self):
        return [self.weights, self.bias]

    def _pad(self, X):
        p = self.padding
        return np.pad(X, ((0, 0), (0, 0), (p, p), (p, p)))

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 4 or X.shape[1] != self.weights.shape[1]:
            raise ValueError("X must have shape (rows, channels, height, width) "
                             f"with {self.weights.shape[1]} channels")
        # patches[n, c, y, x] is the size x size square with its top left corner
        # at (y, x). It is a view, so no pixels are copied.
        self._patches = sliding_window_view(self._pad(X), (self.size, self.size), axis=(2, 3))
        self._shape = X.shape
        out = np.tensordot(self._patches, self.weights, axes=([1, 4, 5], [1, 2, 3]))
        # tensordot gives (rows, height, width, filters); put filters second.
        return out.transpose(0, 3, 1, 2) + self.bias[:, None, None]

    def backward(self, grad_out):
        self.grads_ = [
            np.tensordot(grad_out, self._patches, axes=([0, 2, 3], [0, 2, 3])),
            grad_out.sum(axis=(0, 2, 3)),
        ]
        n, c, h, w = self._shape
        p, out_h, out_w = self.padding, grad_out.shape[2], grad_out.shape[3]
        grad_in = np.zeros((n, c, h + 2 * p, w + 2 * p))
        # Each filter weight (i, j) touched the input shifted by (i, j).
        for i in range(self.size):
            for j in range(self.size):
                grad_in[:, :, i : i + out_h, j : j + out_w] += np.einsum(
                    "nfyx,fc->ncyx", grad_out, self.weights[:, :, i, j])
        return grad_in[:, :, p : p + h, p : p + w]


class MaxPool2D:
    """Keep the largest number of every size x size square.

    Rows and columns that do not fill a whole square at the edge are dropped.
    """

    def __init__(self, size=2):
        self.size = size

    def _squares(self, X):
        """Shape (rows, channels, height, width, size * size): one square per output pixel."""
        n, c, h, w = X.shape
        s = self.size
        X = X[:, :, : h // s * s, : w // s * s]
        X = X.reshape(n, c, h // s, s, w // s, s).transpose(0, 1, 2, 4, 3, 5)
        return X.reshape(n, c, h // s, w // s, s * s)

    def forward(self, X):
        self._shape = X.shape
        squares = self._squares(X)
        self._largest = squares.argmax(axis=-1)[..., None]
        return np.take_along_axis(squares, self._largest, axis=-1)[..., 0]

    def backward(self, grad_out):
        n, c, h, w = self._shape
        s = self.size
        squares = np.zeros((*grad_out.shape, s * s))
        np.put_along_axis(squares, self._largest, grad_out[..., None], axis=-1)
        # Undo the reshaping in _squares, and give dropped edges a gradient of 0.
        grad = squares.reshape(n, c, h // s, w // s, s, s).transpose(0, 1, 2, 4, 3, 5)
        grad_in = np.zeros(self._shape)
        grad_in[:, :, : h // s * s, : w // s * s] = grad.reshape(n, c, h // s * s, w // s * s)
        return grad_in


class ConvNetClassifier:
    """A small convolutional network for images of shape (rows, height, width).

    filters is the number of 3 x 3 filters. Padding 1 keeps the feature maps
    as big as the image before pooling halves them. Training works as in
    MLPClassifier: small random batches and one of the optimisers.
    """

    def __init__(self, filters=8, learning_rate=0.01, epochs=20, batch_size=32,
                 optimiser="adam", seed=0):
        self.filters = filters
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.optimiser = optimiser
        self.seed = seed

    def _start(self, height, width, n_classes, rng):
        self.conv_ = Conv2D(1, self.filters, size=3, padding=1, seed=self.seed)
        self.pool_ = MaxPool2D(2)
        n_in = self.filters * (height // 2) * (width // 2)
        self.dense_ = [rng.normal(0, np.sqrt(2 / n_in), (n_in, n_classes)), np.zeros(n_classes)]
        self.params_ = self.conv_.params + self.dense_

    def _forward(self, X):
        """Return the probabilities, and what the backward pass needs."""
        maps = self.conv_.forward(X[:, None])  # add the single grey channel
        relu = np.maximum(0, maps)
        flat = self.pool_.forward(relu).reshape(len(X), -1)
        return softmax(flat @ self.dense_[0] + self.dense_[1]), (maps, flat)

    def loss_and_gradients(self, X, onehot):
        proba, (maps, flat) = self._forward(X)
        loss = -np.mean(np.log(proba[onehot == 1] + 1e-300))
        # The same steps backwards: dense layer, pooling, ReLU, convolution.
        error = (proba - onehot) / len(X)
        dense_grads = [flat.T @ error, error.sum(axis=0)]
        pooled_shape = (len(X), self.filters, maps.shape[2] // 2, maps.shape[3] // 2)
        grad = (error @ self.dense_[0].T).reshape(pooled_shape)
        grad = self.pool_.backward(grad) * (maps > 0)
        self.conv_.backward(grad)
        return float(loss), self.conv_.grads_ + dense_grads

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError("X must have shape (rows, height, width)")
        self.classes_, codes = np.unique(y, return_inverse=True)
        onehot = np.eye(len(self.classes_))[codes]
        rng = np.random.default_rng(self.seed)
        self._start(X.shape[1], X.shape[2], len(self.classes_), rng)
        optimiser = make_optimiser(self.optimiser, self.learning_rate)
        self.losses_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                batch = order[start : start + self.batch_size]
                _, grads = self.loss_and_gradients(X[batch], onehot[batch])
                optimiser.step(self.params_, grads)
            self.losses_.append(self.loss_and_gradients(X, onehot)[0])
        return self

    def predict_proba(self, X):
        return self._forward(np.asarray(X, dtype=float))[0]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
