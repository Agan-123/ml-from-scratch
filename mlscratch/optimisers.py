"""Optimisers: smarter ways to walk downhill than plain gradient descent.

Plain gradient descent (SGD) takes a step against the gradient, of the same
size everywhere. That is slow in a long narrow valley: the gradient points
mostly across the valley, so the steps zigzag from side to side while moving
only slowly along it.

    Momentum keeps a running sum of past gradients, like a ball rolling
             downhill. Zigzags across the valley cancel out, while steps along
             it add up.
    RMSProp  divides each step by the recent size of that parameter's
             gradients, so steep directions take small steps and flat ones
             take large steps.
    Adam     does both: momentum, then RMSProp's scaling. Both running
             averages start at 0, which makes them too small in the first
             steps, so Adam divides by (1 - beta ** step) to correct that.

Each optimiser updates the parameter arrays in place and keeps its own memory
for each of them, so use a fresh optimiser for each model.
"""

import numpy as np


class SGD:
    def __init__(self, learning_rate=0.1):
        self.learning_rate = learning_rate

    def step(self, params, grads):
        for param, grad in zip(params, grads):
            param -= self.learning_rate * grad


class Momentum:
    def __init__(self, learning_rate=0.1, beta=0.9):
        self.learning_rate = learning_rate
        self.beta = beta
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [np.zeros_like(p) for p in params]
        for param, grad, v in zip(params, grads, self.velocity):
            v *= self.beta
            v += grad
            param -= self.learning_rate * v


class RMSProp:
    def __init__(self, learning_rate=0.001, beta=0.9, eps=1e-8):
        self.learning_rate = learning_rate
        self.beta = beta
        self.eps = eps
        self.square = None

    def step(self, params, grads):
        if self.square is None:
            self.square = [np.zeros_like(p) for p in params]
        for param, grad, s in zip(params, grads, self.square):
            s *= self.beta
            s += (1 - self.beta) * grad**2
            param -= self.learning_rate * grad / (np.sqrt(s) + self.eps)


class Adam:
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.steps = 0
        self.mean = self.square = None

    def step(self, params, grads):
        if self.mean is None:
            self.mean = [np.zeros_like(p) for p in params]
            self.square = [np.zeros_like(p) for p in params]
        self.steps += 1
        fix1 = 1 - self.beta1**self.steps
        fix2 = 1 - self.beta2**self.steps
        for param, grad, m, s in zip(params, grads, self.mean, self.square):
            m *= self.beta1
            m += (1 - self.beta1) * grad
            s *= self.beta2
            s += (1 - self.beta2) * grad**2
            param -= self.learning_rate * (m / fix1) / (np.sqrt(s / fix2) + self.eps)


OPTIMISERS = {"sgd": SGD, "momentum": Momentum, "rmsprop": RMSProp, "adam": Adam}


def make_optimiser(name, learning_rate):
    if name not in OPTIMISERS:
        raise ValueError(f"optimiser must be one of {sorted(OPTIMISERS)}")
    return OPTIMISERS[name](learning_rate=learning_rate)
