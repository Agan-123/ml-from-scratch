import numpy as np
import pytest

from mlscratch.change_detection import CUSUM


def waiting_times(shift, runs, longest, seed=0):
    values = np.random.default_rng(seed).normal(shift, 1, size=(runs, longest))
    alarms = [CUSUM(0, 1).first_alarm(row) for row in values]
    assert all(alarms), "longest is too short"
    return np.array([alarm.at + 1 for alarm in alarms])


def test_waits_as_long_as_the_tables_in_books_say():
    # For slack 0.5 and limit 5: 465 values without a change, and 10.4 after a change of 1 spread.
    assert waiting_times(0, 400, 6000).mean() == pytest.approx(465, rel=0.15)
    assert waiting_times(1, 2000, 200).mean() == pytest.approx(10.4, rel=0.03)


def test_is_much_faster_than_looking_at_single_values():
    values = np.random.default_rng(1).normal(1, 1, size=(1000, 1000))
    single = np.argmax(np.abs(values) > 3, axis=1) + 1
    assert single.mean() > 3.5 * waiting_times(1, 1000, 200).mean()


def test_a_sum_by_hand():
    model = CUSUM(mean=10, spread=2, slack=0.5, limit=2)
    assert model.update(13) is None  # surprise 1.5
    assert (model.up, model.down) == (1.0, 0.0)
    assert model.update(9) is None  # surprise -0.5
    assert (model.up, model.down) == (0.0, 0.0)
    assert model.update(14) is None
    alarm = model.update(14)
    assert (alarm.at, alarm.since, alarm.direction) == (3, 2, 1)


def test_says_when_the_change_came_and_in_which_direction():
    rng = np.random.default_rng(0)
    for change in (1.5, -1.5):
        misses = []
        for _ in range(200):
            values = rng.normal(size=300)
            values[30:] += change
            alarm = CUSUM(0, 1).first_alarm(values)
            if alarm.at >= 30:  # not a false alarm
                assert alarm.direction == np.sign(change)
                misses.append(alarm.since - 30)
        assert len(misses) > 170
        assert abs(np.median(misses)) <= 1


def test_no_alarm_gives_none_and_reset_forgets():
    model = CUSUM(0, 1)
    assert model.first_alarm(np.zeros(100)) is None
    model.update(4)
    assert model.up > 0
    assert model.reset().up == 0


def test_bad_settings_are_refused():
    for bad in ({"spread": 0}, {"limit": 0}, {"slack": -1}):
        with pytest.raises(ValueError):
            CUSUM(**({"mean": 0, "spread": 1} | bad))
