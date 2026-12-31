import numpy as np
import pytest

from mlscratch.cox_regression import CoxRegression, concordance

# Weeks until leukaemia came back, from Freireich and others (1963), as in test_survival.py.
DRUG = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35]
DRUG_ENDED = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
PLACEBO = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]


def made_up(n, seed=0, weights=(1.0, -0.5, 0.0)):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(weights)))
    ends = rng.exponential(1, n) / np.exp(X @ weights)
    leaves = rng.exponential(2, n)
    return X, np.minimum(ends, leaves), ends <= leaves


def test_matches_the_textbook():
    X = np.repeat([[0.0], [1.0]], 21, axis=0)
    model = CoxRegression().fit(X, DRUG + PLACEBO, DRUG_ENDED + [1] * 21)
    # The published answer with Breslow's way to treat equal times.
    assert model.coef_[0] == pytest.approx(1.509, abs=0.001)
    assert model.spread_[0] == pytest.approx(0.410, abs=0.001)


def test_finds_the_weights_that_made_the_data():
    model = CoxRegression().fit(*made_up(4000))
    np.testing.assert_allclose(model.coef_, [1, -0.5, 0], atol=0.08)


def test_no_other_weights_are_better():
    X, times, ended = made_up(40)

    def plain(weights):  # the formula from the text, one end at a time
        risk = np.exp(X @ weights)
        return sum(np.log(risk[i] / risk[times >= times[i]].sum()) for i in np.flatnonzero(ended))

    model = CoxRegression().fit(X, times, ended)
    assert model.log_likelihood_ == pytest.approx(plain(model.coef_))
    for change in np.vstack([np.eye(3), -np.eye(3)]) * 0.01:
        assert plain(model.coef_ + change) < model.log_likelihood_


def test_the_spread_is_how_much_the_weights_really_move():
    fits = [CoxRegression().fit(*made_up(200, seed)) for seed in range(200)]
    moved = np.std([fit.coef_ for fit in fits], axis=0)
    np.testing.assert_allclose(np.mean([fit.spread_ for fit in fits], axis=0), moved, rtol=0.15)


def test_only_the_order_of_the_times_matters():
    X, times, ended = made_up(100)
    np.testing.assert_allclose(CoxRegression().fit(X, times, ended).coef_,
                               CoxRegression().fit(X, times**3, ended).coef_)


def test_leaving_out_what_has_not_ended_shrinks_the_weights():
    X, times, ended = made_up(4000)
    assert CoxRegression().fit(X[ended], times[ended]).coef_[0] < 0.9


def test_predict_gives_the_risk_against_a_mean_row():
    X, times, ended = made_up(300)
    model = CoxRegression().fit(X, times, ended)
    assert model.predict([X.mean(axis=0)])[0] == pytest.approx(1)
    one_more = model.predict([X[0] + [1, 0, 0]])[0] / model.predict([X[0]])[0]
    assert one_more == pytest.approx(np.exp(model.coef_[0]))


def test_a_column_that_tells_the_whole_order_needs_a_penalty():
    X, times = np.arange(10.0)[:, None], np.arange(10.0, 0, -1)
    with pytest.raises(ValueError, match="l2"):
        CoxRegression().fit(X, times)
    assert 0 < CoxRegression(l2=1.0).fit(X, times).coef_[0] < 10


def test_concordance_by_hand():
    # Pairs whose order is known: (1, 2), (1, 3), (1, 4) and (3, 4). Nobody knows how long
    # the second one, last seen at time 2, would have lasted.
    times, ended = [1, 2, 3, 4], [1, 0, 1, 1]
    assert concordance([4, 3, 2, 1], times, ended) == 1
    assert concordance([1, 2, 3, 4], times, ended) == 0
    assert concordance([1, 1, 1, 1], times, ended) == 0.5
    assert concordance([3, 4, 2, 1], times, ended) == 0.75


def test_concordance_counts_someone_last_seen_when_another_ended_as_lasting_longer():
    assert concordance([2, 1], [5, 5], [1, 0]) == 1


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        CoxRegression(l2=-1)
    with pytest.raises(ValueError):
        CoxRegression().fit([[1.0], [2.0]], [1, 2], [0, 0])  # nothing ended
    with pytest.raises(ValueError):
        CoxRegression().fit([[1.0], [2.0]], [1, 2, 3])
    with pytest.raises(ValueError):
        concordance([1, 2], [1, 2], [0, 0])
