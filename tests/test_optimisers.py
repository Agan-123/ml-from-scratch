import numpy as np
import pytest
from sklearn.datasets import make_moons

from mlscratch.neural_network import MLPClassifier
from mlscratch.optimisers import SGD, Adam, Momentum, RMSProp, make_optimiser

# A long narrow valley: f = (x ** 2 + 100 * y ** 2) / 2, lowest at (0, 0).
STEEPNESS = np.array([1.0, 100.0])


def walk(optimiser, steps):
    point = np.array([10.0, 1.0])
    for _ in range(steps):
        optimiser.step([point], [STEEPNESS * point])
    return float((STEEPNESS * point**2).sum() / 2)


def test_sgd_takes_one_plain_step():
    point = np.array([1.0, 2.0])
    SGD(0.1).step([point], [np.array([10.0, -10.0])])
    np.testing.assert_allclose(point, [0.0, 3.0])


def test_first_adam_step_is_the_learning_rate_whatever_the_gradient():
    # Thanks to the start-up correction, the first step is learning_rate * sign(grad).
    point = np.zeros(3)
    Adam(0.01).step([point], [np.array([1e-4, 5.0, -300.0])])
    # eps, added to stop a division by zero, shrinks the step a tiny bit when
    # the gradient itself is tiny.
    np.testing.assert_allclose(point, [-0.01, -0.01, 0.01], rtol=1e-3)


def test_momentum_beats_sgd_in_a_narrow_valley():
    # SGD can't go faster: a learning rate above 0.02 makes it blow up on y.
    assert walk(Momentum(0.01, beta=0.9), 100) < walk(SGD(0.01), 100) / 100


@pytest.mark.parametrize("optimiser", [Momentum(0.01), Adam(0.1)])
def test_momentum_and_adam_reach_the_bottom(optimiser):
    assert walk(optimiser, 2000) < 1e-10


def test_rmsprop_keeps_hopping_around_the_bottom():
    # Its steps stay about learning_rate long however small the gradient gets,
    # so it never settles. 5 times smaller steps leave 25 times less loss.
    big, small = walk(RMSProp(0.05), 5000), walk(RMSProp(0.01), 5000)
    assert big > 0.01
    assert big / small == pytest.approx(25, rel=0.1)


def test_unknown_name_is_refused():
    with pytest.raises(ValueError):
        make_optimiser("magic", 0.1)


@pytest.mark.parametrize("name, rate", [("momentum", 0.05), ("rmsprop", 0.005), ("adam", 0.005)])
def test_network_trains_with_each_optimiser(name, rate):
    X, y = make_moons(300, noise=0.1, random_state=0)
    model = MLPClassifier(hidden=(16, 16), epochs=50, optimiser=name, learning_rate=rate)
    assert np.mean(model.fit(X, y).predict(X) == y) > 0.97
