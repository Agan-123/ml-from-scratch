import numpy as np
import pytest

from mlscratch.kalman import KalmanFilter
from mlscratch.particle_filter import ParticleFilter, draw_evenly


def bell(error, spread):
    """The logarithm of a bell curve."""
    return -(error**2) / (2 * spread**2) - np.log(spread * np.sqrt(2 * np.pi))


def straight_model(n=20000):
    """The world of a Kalman filter: a random walk with noisy readings."""
    return ParticleFilter(
        start=lambda n, rng: rng.normal(0, 2, (n, 1)),
        move=lambda x, t, rng: 0.9 * x + rng.normal(0, 1, x.shape),
        fit=lambda reading, x, t: bell(reading - x[:, 0], 1.5),
        n=n,
    )


@pytest.fixture(scope="module")
def readings():
    values = np.random.default_rng(0).normal(0, 2, 30)
    values[10:13] = np.nan
    return values


def test_gives_the_kalman_answer_in_a_straight_world(readings):
    kalman = KalmanFilter(0.9, 1, 1, 1.5**2, 0, 4)
    means, covs = kalman.filter(readings)
    ours, spreads = straight_model().filter(readings)
    np.testing.assert_allclose(ours, means, atol=0.06)
    np.testing.assert_allclose(spreads[:, 0], np.sqrt(covs[:, 0, 0]), rtol=0.05)


def test_likelihood_matches_the_kalman_filter(readings):
    kalman = KalmanFilter(0.9, 1, 1, 1.5**2, 0, 4)
    model = straight_model()
    model.filter(readings)
    assert model.log_likelihood_ == pytest.approx(kalman.log_likelihood(readings), abs=0.15)


def test_finds_a_place_from_distances_alone():
    # A walker goes along a road at speed 1. A post stands 3 beside the road at 20, and we
    # only hear how far away it is. At first the walker could be on either side of it.
    rng = np.random.default_rng(0)
    place = np.arange(30.0)

    def distance(x):
        return np.sqrt((x - 20) ** 2 + 3**2)

    model = ParticleFilter(
        start=lambda n, rng: rng.uniform(-50, 90, (n, 1)),
        move=lambda x, t, rng: x + 1 + rng.normal(0, 0.1, x.shape),
        fit=lambda reading, x, t: bell(reading - distance(x[:, 0]), 0.5),
        n=5000,
    )
    means, spreads = model.filter(distance(place) + rng.normal(0, 0.5, 30))
    assert spreads[0, 0] > 15  # two places fit, 40 apart
    assert np.abs(means[5:, 0] - place[5:]).max() < 1
    assert spreads[5:].max() < 1


def test_draw_evenly_takes_each_as_often_as_its_weight_says():
    rng = np.random.default_rng(0)
    weights = np.array([0.5, 0.25, 0.0, 0.25])
    np.testing.assert_array_equal(np.bincount(draw_evenly(weights, rng), minlength=4), [2, 1, 0, 1])
    uneven = np.array([0.4, 0.35, 0.25])
    counts = np.mean([np.bincount(draw_evenly(uneven, rng), minlength=3) for _ in range(5000)], axis=0)
    np.testing.assert_allclose(counts, 3 * uneven, atol=0.03)


def test_same_seed_same_answer(readings):
    a, b = (straight_model(100).filter(readings)[0] for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_an_impossible_reading_is_reported():
    model = ParticleFilter(lambda n, rng: np.zeros((n, 1)), lambda x, t, rng: x,
                           lambda reading, x, t: np.full(len(x), -np.inf), n=10)
    with pytest.raises(ValueError, match="no particle"):
        model.filter([1.0])


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        ParticleFilter(None, None, None, n=0)
