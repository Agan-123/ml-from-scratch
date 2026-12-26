import numpy as np
import pytest
from sklearn.datasets import load_digits, make_moons

from mlscratch.metrics import accuracy
from mlscratch.neural_network import MLPClassifier
from mlscratch.preprocessing import StandardScaler, train_test_split


@pytest.mark.parametrize("hidden", [(), (5,), (4, 3)])
def test_backpropagation_matches_numerical_gradients(hidden):
    """Nudge every parameter a little and compare the change in loss."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 3))
    onehot = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    model = MLPClassifier(hidden=hidden, l2=0.1)
    model._start(3, 3, rng)
    # Biases start at 0, so a unit could sit exactly on ReLU's corner, where
    # nudging up and down measure different slopes. Random biases avoid that.
    for bias in model.params_[1::2]:
        bias[:] = rng.normal(0, 0.5, bias.shape)
    _, grads = model.loss_and_gradients(X, onehot)
    for param, grad in zip(model.params_, grads):
        numerical = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + 1e-6
            up = model.loss_and_gradients(X, onehot)[0]
            param[i] = old - 1e-6
            down = model.loss_and_gradients(X, onehot)[0]
            param[i] = old
            numerical[i] = (up - down) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-7)


def test_learns_xor_which_needs_a_hidden_layer():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 10, dtype=float)
    y = np.array([0, 1, 1, 0] * 10)
    model = MLPClassifier(hidden=(8,), learning_rate=0.2, epochs=300, batch_size=8).fit(X, y)
    assert accuracy(y, model.predict(X)) == 1
    assert accuracy(y, MLPClassifier(hidden=()).fit(X, y).predict(X)) <= 0.75


def test_separates_two_moons():
    X, y = make_moons(400, noise=0.1, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    model = MLPClassifier(hidden=(16, 16), epochs=200).fit(X_train, y_train)
    assert accuracy(y_test, model.predict(X_test)) > 0.97


def test_reads_digits_and_loss_falls():
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    scaler = StandardScaler().fit(X_train)
    model = MLPClassifier(hidden=(64,), epochs=30).fit(scaler.transform(X_train), y_train)
    assert model.losses_[-1] < model.losses_[0] / 5
    assert accuracy(y_test, model.predict(scaler.transform(X_test))) > 0.95


def test_same_seed_gives_the_same_network():
    X, y = make_moons(50, random_state=0)
    a = MLPClassifier(epochs=5).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, MLPClassifier(epochs=5).fit(X, y).predict_proba(X))


def test_early_stopping_stops_and_keeps_the_best_weights():
    X, y = make_moons(200, noise=0.3, random_state=0)
    model = MLPClassifier(hidden=(64, 64), learning_rate=0.05, epochs=500,
                          validation_fraction=0.25, patience=15).fit(X, y)
    stopped = len(model.val_losses_)
    assert stopped < 500
    assert stopped == model.best_epoch_ + 1 + 15  # waited 15 passes after the best
    # The weights are those of the best pass, not the last one.
    rows = np.random.default_rng(0).permutation(200)[:50]
    onehot = np.eye(2)[y[rows]]
    loss = model.loss_and_gradients(X[rows], onehot)[0]
    assert loss == pytest.approx(min(model.val_losses_))


def test_early_stopping_off_by_default():
    X, y = make_moons(50, random_state=0)
    model = MLPClassifier(epochs=7).fit(X, y)
    assert len(model.losses_) == 7 and model.val_losses_ == []


def test_dropout_gradients_match_numerical_ones_for_the_same_dropped_units():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 3))
    onehot = np.eye(2)[[0, 1] * 4]
    model = MLPClassifier(hidden=(6, 5), dropout=0.5)
    model._start(3, 2, rng)
    for bias in model.params_[1::2]:  # keep units off ReLU's corner, as above
        bias[:] = rng.normal(0, 0.5, bias.shape)

    def loss(seed=7):  # the same seed drops the same units every time
        return model.loss_and_gradients(X, onehot, np.random.default_rng(seed))

    _, grads = loss()
    assert not np.allclose(grads[0], model.loss_and_gradients(X, onehot)[1][0])
    for param, grad in zip(model.params_, grads):
        numerical = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + 1e-6
            up = loss()[0]
            param[i] = old - 1e-6
            down = loss()[0]
            param[i] = old
            numerical[i] = (up - down) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-7)


def test_dropout_keeps_the_average_signal_and_is_off_when_predicting():
    X, y = make_moons(100, random_state=0)
    model = MLPClassifier(hidden=(200,), dropout=0.4, epochs=5).fit(X, y)
    inputs, _, scales = model._forward(X, np.random.default_rng(0))
    assert np.mean(scales[0] == 0) == pytest.approx(0.4, abs=0.01)
    assert np.mean(scales[0]) == pytest.approx(1, abs=0.02)
    np.testing.assert_array_equal(model.predict_proba(X), model.predict_proba(X))


@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_gradients_match_numerical_ones(training):
    """In training the mean and spread come from the batch, so they move too
    when a weight is nudged. When predicting they are fixed numbers."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 3))
    onehot = np.eye(2)[[0, 1] * 4]
    model = MLPClassifier(hidden=(6, 5), batch_norm=True, l2=0.1, dropout=0.3)
    model._start(3, 2, rng)
    for param in model.params_:
        param += rng.normal(0, 0.3, param.shape)

    def loss():
        return model.loss_and_gradients(X, onehot, np.random.default_rng(7) if training else None)

    _, grads = loss()
    assert len(grads) == len(model.params_) == 8  # 3 weights, 3 biases, 2 scales
    for param, grad in zip(model.params_, grads):
        numerical = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + 1e-6
            up = loss()[0]
            param[i] = old - 1e-6
            down = loss()[0]
            param[i] = old
            numerical[i] = (up - down) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-7)


def test_batch_norm_trains_a_deep_network_from_a_poor_start():
    """Large numbers far from 0: without normalising, plain SGD cannot learn."""
    X, y = make_moons(400, noise=0.1, random_state=0)
    X = X * 100 + 500
    settings = dict(hidden=(16,) * 4, epochs=40, learning_rate=0.05)
    with np.errstate(all="ignore"):
        plain = MLPClassifier(**settings).fit(X, y)
    normed = MLPClassifier(batch_norm=True, **settings).fit(X, y)
    assert accuracy(y, plain.predict(X)) < 0.9
    assert accuracy(y, normed.predict(X)) > 0.97


def test_batch_norm_predicts_each_row_on_its_own():
    X, y = make_moons(200, noise=0.1, random_state=0)
    model = MLPClassifier(batch_norm=True, epochs=20).fit(X, y)
    alone = np.vstack([model.predict_proba(row[None]) for row in X[:10]])
    np.testing.assert_allclose(alone, model.predict_proba(X)[:10])


def test_batch_norm_puts_back_its_averages_after_early_stopping():
    X, y = make_moons(200, noise=0.3, random_state=0)
    model = MLPClassifier(hidden=(32, 32), batch_norm=True, epochs=300,
                          validation_fraction=0.25, patience=5).fit(X, y)
    assert len(model.val_losses_) < 300
    rows = np.random.default_rng(0).permutation(200)[:50]
    loss = model.loss_and_gradients(X[rows], np.eye(2)[y[rows]])[0]
    assert loss == pytest.approx(min(model.val_losses_))


def test_batch_norm_needs_more_than_one_row_per_batch():
    with pytest.raises(ValueError):
        MLPClassifier(batch_norm=True, batch_size=1)
    # 33 rows in batches of 32 leave one row over. Its spread is 0, which would
    # upset the averages, so the network must not train on it alone. Few rows
    # are almost as bad, so less than half a batch joins the batch before it.
    sizes = []

    class Watched(MLPClassifier):
        def loss_and_gradients(self, X, onehot, rng=None):
            if rng is not None:
                sizes.append(len(X))
            return super().loss_and_gradients(X, onehot, rng)

    X, y = make_moons(33, noise=0.1, random_state=0)
    Watched(batch_norm=True, epochs=2).fit(X, y)
    assert sizes == [33, 33]
    sizes.clear()
    Watched(epochs=1).fit(X, y)  # without batch normalisation nothing changes
    assert sizes == [32, 1]
    for rows, expected in [(20, [20]), (70, [32, 38]), (80, [32, 32, 16]), (64, [32, 32])]:
        sizes.clear()
        Watched(batch_norm=True, epochs=1).fit(np.resize(X, (rows, 2)), np.resize(y, rows))
        assert sizes == expected


def test_batch_norm_predicts_well_when_a_few_rows_are_left_over():
    """1347 digits in batches of 32 leave 3 over. As a batch of their own, at the
    end of each pass, they spoiled the averages that are used to predict."""
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    X_train, y_train = X_train[:1347], y_train[:1347]
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    scores = []
    for seed in range(5):
        model = MLPClassifier(hidden=(32, 32, 32), batch_norm=True, learning_rate=0.2, epochs=5, seed=seed)
        scores.append(accuracy(y_test, model.fit(X_train, y_train).predict(X_test)))
    assert min(scores) > 0.9


def test_bad_dropout_is_refused():
    with pytest.raises(ValueError):
        MLPClassifier(dropout=1.0)
