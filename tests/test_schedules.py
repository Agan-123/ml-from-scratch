import numpy as np
import pytest
from sklearn.datasets import make_moons

from mlscratch.neural_network import MLPClassifier
from mlscratch.optimisers import SGD
from mlscratch.schedules import SCHEDULES, make_schedule


def factors(name, total, warm_up=0.0):
    schedule = make_schedule(name, total, warm_up)
    return np.array([schedule(step) for step in range(total)])


def test_values_by_hand():
    np.testing.assert_allclose(factors("constant", 3), [1, 1, 1])
    np.testing.assert_allclose(factors("linear", 4), [1, 0.75, 0.5, 0.25])
    np.testing.assert_allclose(factors("steps", 8), [1, 1, 1, 1, 0.1, 0.1, 0.01, 0.01])
    np.testing.assert_allclose(factors("cosine", 4), [1, 0.5 + 0.5**1.5, 0.5, 0.5 - 0.5**1.5])


@pytest.mark.parametrize("name", SCHEDULES)
def test_warm_up_grows_and_then_the_schedule_begins(name):
    warm = factors(name, 100, warm_up=0.2)
    np.testing.assert_allclose(warm[:20], np.arange(1, 21) / 21)
    np.testing.assert_allclose(warm[20:], factors(name, 80))


@pytest.mark.parametrize("name", ["steps", "linear", "cosine"])
def test_smaller_steps_settle_where_equal_ones_keep_jumping(name):
    """Walk to the bottom of x ** 2 / 2, when every slope is off by some luck."""

    def mean_loss(name):
        optimiser, schedule = SGD(), make_schedule(name, 400)
        point = np.full(500, 10.0)  # 500 walks at once
        rng = np.random.default_rng(0)
        for step in range(400):
            optimiser.learning_rate = 0.5 * schedule(step)
            optimiser.step([point], [point + rng.normal(size=500)])
        return np.mean(point**2) / 2

    # With a constant rate r the loss stays at r / (2 * (2 - r)) = 0.167.
    assert mean_loss("constant") == pytest.approx(0.5 / 3, rel=0.2)
    assert mean_loss(name) < 0.02


def test_network_follows_the_schedule():
    X, y = make_moons(200, noise=0.1, random_state=0)
    options = dict(hidden=(16,), epochs=5, batch_size=20)
    plain = MLPClassifier(**options).fit(X, y)
    np.testing.assert_array_equal(plain.predict_proba(X),
                                  MLPClassifier(schedule="constant", **options).fit(X, y).predict_proba(X))
    # Plain gradient descent moves by rate * slope, so in the last pass (steps 40 to 49
    # of 50) the factor 0.01 leaves almost nothing.
    before = MLPClassifier(schedule="steps", **options).fit(X, y)
    assert abs(before.losses_[-1] - before.losses_[-2]) < 0.05 * abs(plain.losses_[-1] - plain.losses_[-2])
    assert MLPClassifier(schedule="cosine", warm_up=0.1, **options).fit(X, y).losses_[-1] < plain.losses_[0]


def test_bad_options_are_refused():
    with pytest.raises(ValueError):
        make_schedule("magic", 10)
    with pytest.raises(ValueError):
        make_schedule("cosine", 10, warm_up=1)
