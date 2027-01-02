import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from mlscratch.bradley_terry import BradleyTerry


def play(strengths, n_games, seed=0):
    """Made-up games between random pairs."""
    rng = np.random.default_rng(seed)
    pairs = np.array([rng.choice(len(strengths), 2, replace=False) for _ in range(n_games)])
    first_wins = rng.random(n_games) < 1 / (1 + np.exp(strengths[pairs[:, 1]] - strengths[pairs[:, 0]]))
    return np.where(first_wins, pairs[:, 0], pairs[:, 1]), np.where(first_wins, pairs[:, 1], pairs[:, 0])


def sklearn_strengths(winners, losers, n):
    """The same model as a logistic regression: +1 for the winner, -1 for the loser."""
    X = np.zeros((len(winners), n))
    X[np.arange(len(winners)), winners] = 1
    X[np.arange(len(winners)), losers] = -1
    X, y = np.vstack([X, -X]), np.repeat([1, 0], len(winners))
    weights = LogisticRegression(alpha=1e-10, fit_intercept=False, tol=1e-10, max_iter=10_000).fit(X, y).coef_[0]
    return weights - weights.mean()


def test_matches_logistic_regression():
    winners, losers = play(np.array([-1.0, -0.5, 0.0, 0.5, 1.0]), 200)
    model = BradleyTerry().fit(winners, losers)
    np.testing.assert_allclose(model.strengths_, sklearn_strengths(winners, losers, 5), atol=1e-4)


def test_prior_is_one_win_and_one_loss_against_an_average_player():
    winners, losers = np.array([0, 0, 1]), np.array([1, 2, 2])  # player 0 never lost
    model = BradleyTerry(prior=1).fit(winners, losers)
    everybody, invisible = np.arange(3), np.full(3, 3)
    right = sklearn_strengths(np.concatenate([winners, everybody, invisible]),
                              np.concatenate([losers, invisible, everybody]), 4)[:3]
    np.testing.assert_allclose(model.strengths_, right - right.mean(), atol=1e-4)


def test_two_players_get_the_share_of_their_wins():
    model = BradleyTerry().fit([0, 0, 0, 1], [1, 1, 1, 0])
    assert model.predict_proba(0, 1) == pytest.approx(0.75)


def test_finds_the_true_strengths():
    true = np.linspace(-1.5, 1.5, 8)
    model = BradleyTerry().fit(*play(true, 20_000))
    np.testing.assert_allclose(model.strengths_, true, atol=0.12)


def test_wins_against_strong_players_count_for_more():
    # Players 0 and 1 both won 2 of 4 games: 0 against the strong player 2, 1 against the weak 3.
    games = [(0, 2)] * 2 + [(2, 0)] * 2 + [(1, 3)] * 2 + [(3, 1)] * 2 + [(2, 3)] * 9 + [(3, 2)]
    model = BradleyTerry().fit(*np.array(games).T)
    assert model.strengths_[0] > model.strengths_[1] + 1


def test_rock_paper_scissors_come_out_equal():
    model = BradleyTerry().fit([0, 1, 2], [1, 2, 0])
    np.testing.assert_allclose(model.strengths_, 0, atol=1e-9)


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="prior"):
        BradleyTerry().fit([0, 0], [1, 2])
    with pytest.raises(ValueError, match="prior"):
        BradleyTerry().fit([0, 1, 2, 3], [1, 0, 3, 2])  # two groups that never met
    with pytest.raises(ValueError):
        BradleyTerry().fit([0], [0])
    with pytest.raises(ValueError):
        BradleyTerry().fit([0, 1], [1])
    with pytest.raises(ValueError):
        BradleyTerry(prior=-1)
