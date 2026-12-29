import numpy as np
import pytest

from mlscratch.kalman import KalmanFilter, constant_speed


def bell_curve(model, steps):
    """Mean and covariance of all states of all times together, written as one long list."""
    d = len(model.start_mean)
    means, blocks = [model.start_mean], [[model.start_cov]]
    for t in range(1, steps):
        means.append(model.move @ means[-1])
        row = [model.move @ block for block in blocks[-1]]
        row.append(row[-1] @ model.move.T + model.move_noise)
        blocks.append(row)
    cov = np.zeros((steps * d, steps * d))
    for i in range(steps):
        for j in range(i + 1):
            cov[i * d : i * d + d, j * d : j * d + d] = blocks[i][j]
            cov[j * d : j * d + d, i * d : i * d + d] = blocks[i][j].T
    return np.concatenate(means), cov


def by_hand(model, readings, used):
    """The belief about all states from some of the readings, in one large calculation."""
    steps = len(readings)
    mean, cov = bell_curve(model, steps)
    see = np.kron(np.eye(steps)[used], model.see)
    noisy = see @ cov @ see.T + np.kron(np.eye(len(used)), model.see_noise)
    gain = cov @ see.T @ np.linalg.inv(noisy)
    surprise = readings[used].ravel() - see @ mean
    log_likelihood = -(surprise @ np.linalg.inv(noisy) @ surprise + np.linalg.slogdet(2 * np.pi * noisy)[1]) / 2
    return (mean + gain @ surprise).reshape(steps, -1), cov - gain @ see @ cov, log_likelihood


@pytest.fixture(scope="module")
def example():
    rng = np.random.default_rng(0)

    def covariance(n):
        a = rng.normal(size=(n, n))
        return a @ a.T + 0.1 * np.eye(n)

    model = KalmanFilter(rng.normal(size=(3, 3)) / 2, rng.normal(size=(2, 3)), covariance(3), covariance(2),
                         rng.normal(size=3), covariance(3))
    readings = rng.normal(size=(6, 2))
    readings[3] = np.nan
    return model, readings


def test_smoothing_matches_one_large_calculation(example):
    model, readings = example
    means, cov, log_likelihood = by_hand(model, readings, [0, 1, 2, 4, 5])
    ours, covs = model.smooth(readings)
    np.testing.assert_allclose(ours, means)
    for t in range(6):
        np.testing.assert_allclose(covs[t], cov[3 * t : 3 * t + 3, 3 * t : 3 * t + 3], atol=1e-10)
    assert model.log_likelihood(readings) == pytest.approx(log_likelihood)


def test_filtering_uses_only_the_past(example):
    model, readings = example
    ours, covs = model.filter(readings)
    for t in range(6):
        means, cov, _ = by_hand(model, readings, [s for s in range(t + 1) if s != 3])
        np.testing.assert_allclose(ours[t], means[t])
        np.testing.assert_allclose(covs[t], cov[3 * t : 3 * t + 3, 3 * t : 3 * t + 3], atol=1e-10)


def test_for_something_that_stands_still_it_takes_the_mean():
    readings = np.array([4.0, 6.0, 5.0, 9.0])
    model = KalmanFilter(1, 1, 0, 1, 0, 1e9)
    means, covs = model.filter(readings)
    np.testing.assert_allclose(means[:, 0], [4, 5, 5, 6], atol=1e-6)
    np.testing.assert_allclose(covs[:, 0, 0], [1, 1 / 2, 1 / 3, 1 / 4], atol=1e-6)


@pytest.fixture(scope="module")
def walk():
    rng = np.random.default_rng(1)
    pushes = rng.normal(0, 0.1, 2000)
    speed = np.cumsum(pushes)
    place = np.cumsum(speed - pushes / 2)
    return place, speed, place + rng.normal(0, 5, 2000)


def test_follows_a_moving_thing_and_its_speed(walk):
    place, speed, readings = walk
    model = constant_speed(push=0.1, see_noise=5)
    filtered, covs = model.filter(readings)
    smoothed, _ = model.smooth(readings)

    def error(guess, truth):
        return np.sqrt(np.mean((guess - truth) ** 2))

    assert error(filtered[:, 0], place) < 0.5 * error(readings, place)
    assert error(smoothed[:, 0], place) < 0.75 * error(filtered[:, 0], place)
    assert error(filtered[20:, 1], speed[20:]) < 0.1 * error(np.diff(readings), speed[1:])
    # It also knows how good it is: 95 % of the errors are within 1.96 spreads.
    inside = np.abs(filtered[:, 0] - place) < 1.96 * np.sqrt(covs[:, 0, 0])
    assert inside.mean() == pytest.approx(0.95, abs=0.03)


def test_gets_less_sure_while_readings_are_missing(walk):
    readings = walk[2][:100].copy()
    readings[50:60] = np.nan
    unsure = constant_speed(0.1, 5).filter(readings)[1][:, 0, 0]
    assert (np.diff(unsure[49:60]) > 0).all()
    assert unsure[60] < unsure[59]


def test_the_likelihood_finds_the_right_noise(walk):
    fits = {noise: constant_speed(0.1, noise).log_likelihood(walk[2]) for noise in (2, 3.5, 5, 7, 10)}
    assert max(fits, key=fits.get) == 5


def test_sizes_that_do_not_fit_are_refused():
    with pytest.raises(ValueError):
        KalmanFilter(np.eye(2), [[1, 0, 0]], np.eye(2), 1, [0, 0], np.eye(2))
