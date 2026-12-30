import numpy as np
import pytest

from mlscratch.survival import KaplanMeier, log_rank

# Weeks until leukaemia came back, from Freireich and others (1963). This is the standard
# textbook example, so the right answers are well known. A 0 means: not back when last seen.
DRUG = np.array([6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35])
DRUG_ENDED = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
PLACEBO = np.array([1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23])


def test_matches_the_textbook_curve():
    curve = KaplanMeier().fit(DRUG, DRUG_ENDED)
    np.testing.assert_array_equal(curve.times_, [6, 7, 10, 13, 16, 22, 23])
    np.testing.assert_allclose(curve.survival_, [0.857, 0.807, 0.753, 0.690, 0.627, 0.538, 0.448], atol=5e-4)
    np.testing.assert_allclose(curve.spread_, [0.076, 0.087, 0.096, 0.107, 0.114, 0.128, 0.135], atol=1e-3)


def test_reads_the_curve_at_any_time():
    curve = KaplanMeier().fit(DRUG, DRUG_ENDED)
    np.testing.assert_allclose(curve.predict([0, 5.9, 6, 6.5, 100]), [1, 1, 18 / 21, 18 / 21, curve.survival_[-1]])


def test_with_no_early_leavers_it_is_plain_counting():
    curve = KaplanMeier().fit(PLACEBO)
    for t in (0, 1, 7, 8, 23):
        assert curve.predict([t])[0] == pytest.approx(np.mean(PLACEBO > t))


def test_median():
    assert KaplanMeier().fit(DRUG, DRUG_ENDED).median() == 23
    assert KaplanMeier().fit(PLACEBO).median() == 8
    assert KaplanMeier().fit([1, 2, 3], [1, 0, 0]).median() == np.inf  # never falls to a half


def test_ranges_hold_the_truth_and_stay_between_zero_and_one():
    rng = np.random.default_rng(0)
    inside = 0
    for _ in range(500):
        ends, leaves = rng.exponential(10, 60), rng.exponential(15, 60)
        low, high = KaplanMeier().fit(np.minimum(ends, leaves), ends <= leaves).range_at([5.0])
        assert 0 <= low[0] <= high[0] <= 1
        inside += low[0] < np.exp(-0.5) < high[0]
    assert inside / 500 == pytest.approx(0.95, abs=0.03)


def test_dropping_early_leavers_would_be_too_pessimistic():
    rng = np.random.default_rng(0)
    ends, leaves = rng.exponential(10, 5000), rng.exponential(10, 5000)
    seen, ended = np.minimum(ends, leaves), ends <= leaves
    truth = np.exp(-1)
    assert KaplanMeier().fit(seen, ended).predict([10])[0] == pytest.approx(truth, abs=0.02)
    assert KaplanMeier().fit(seen[ended]).predict([10])[0] < truth - 0.1


def test_log_rank_matches_the_textbook():
    score, chance = log_rank(DRUG, DRUG_ENDED, PLACEBO, np.ones(21), shuffles=500)
    assert score == pytest.approx(16.79, abs=0.01)
    assert chance < 0.01


def test_log_rank_seldom_raises_the_alarm_for_equal_groups():
    rng = np.random.default_rng(1)
    chances = [log_rank(rng.exponential(1, 20), np.ones(20), rng.exponential(1, 20), np.ones(20), 100, seed)[1]
               for seed in range(200)]
    assert np.mean(np.array(chances) <= 0.1) == pytest.approx(0.1, abs=0.06)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        KaplanMeier().fit([])
    with pytest.raises(ValueError):
        KaplanMeier().fit([1, -2])
    with pytest.raises(ValueError):
        KaplanMeier().fit([1, 2], [1])
    with pytest.raises(ValueError):
        KaplanMeier().fit([1, 2], [1, 3])
