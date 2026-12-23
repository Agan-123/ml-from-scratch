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
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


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
