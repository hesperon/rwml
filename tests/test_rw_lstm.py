import numpy as np
import pytest
import torch
from torch import nn

from rwml import RWLSTM, DataWriter, LSTMForecaster, make_windows


def series(n=160, seed=0):
    return np.sin(2 * np.pi * np.arange(n) / 24) + 0.05 * np.random.default_rng(seed).standard_normal(n)


@pytest.fixture
def xy():
    return make_windows(series(), 8)


def test_make_windows():
    X, y = make_windows(np.arange(10.0), 3, 2)
    assert X.shape == (6, 3) and y.shape == (6, 2)
    assert X[0].tolist() == [0, 1, 2] and y[0].tolist() == [3, 4] and y[-1].tolist() == [8, 9]


@pytest.mark.parametrize("input_size,horizon", [(1, 1), (1, 4), (3, 2)])
def test_shapes(input_size, horizon):
    r = np.random.default_rng(0)
    X = r.standard_normal((40, 8, input_size)) if input_size > 1 else r.standard_normal((40, 8))
    y = r.standard_normal((40, horizon))
    m = RWLSTM(read="gradient", settings="benchmark", input_size=input_size, horizon=horizon, write_after=1).fit(X, y, epochs=3)
    assert m.predict(X).shape == y.shape
    assert m.written_data_.shape == X.shape
    assert len(m.loss_history_) == 3


def test_one_dimensional_target(xy):
    X, y = xy
    assert RWLSTM(read="gradient", settings="benchmark", write_after=1).fit(X, y[:, 0], epochs=2).predict(X).shape == (len(X),)


def test_callers_arrays_unchanged(xy):
    X, y = xy
    X0, y0 = X.copy(), y.copy()
    m = RWLSTM(read="gradient", settings="benchmark", write_after=1, data_lr=0.05).fit(X, y, epochs=4)
    assert np.array_equal(X, X0) and np.array_equal(y, y0)
    assert not np.allclose(m.written_data_, X)  # the copy was written


def test_no_writes_before_write_after(xy):
    X, y = xy
    m = RWLSTM(read="gradient", settings="benchmark", write_after=5, data_lr=0.05).fit(X, y, epochs=5)
    assert np.array_equal(m.written_data_, X.astype(np.float32))


def test_same_seed_same_result(xy):
    X, y = xy
    a = RWLSTM(read="gradient", settings="benchmark", write_after=2, seed=3).fit(X, y, epochs=5)
    b = RWLSTM(read="gradient", settings="benchmark", write_after=2, seed=3).fit(X, y, epochs=5)
    assert np.array_equal(a.predict(X), b.predict(X)) and np.array_equal(a.written_data_, b.written_data_)


def test_zero_write_strength_equals_plain_lstm(xy):
    """With correction rate 0 the write path runs but changes nothing: same weights as an independent plain loop."""
    X, y = xy
    m = RWLSTM(read="gradient", settings="benchmark", write_after=0, data_lr=0.0, seed=1).fit(X, y, epochs=4)
    torch.manual_seed(1)
    Xt, yt = torch.tensor(X, dtype=torch.float32)[:, :, None], torch.tensor(y, dtype=torch.float32)
    plain = LSTMForecaster()
    opt = torch.optim.RMSprop(plain.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=40, gamma=0.1)
    plain.train()
    for _ in range(4):
        for idx in torch.arange(len(Xt)).split(32):
            opt.zero_grad()
            nn.functional.mse_loss(plain(Xt[idx]), yt[idx]).backward()
            opt.step()
        sched.step()
    for p, q in zip(m.model.parameters(), plain.parameters()):
        assert torch.equal(p, q)
    assert np.array_equal(m.written_data_, X.astype(np.float32))


def test_writer_follows_algorithm_1():
    w = DataWriter((3, 2), rate=0.1, beta=0.9, eps=0.0)
    idx = torch.tensor([0, 2])
    g1 = torch.tensor([[2.0, -4.0], [0.5, 1.0]])
    # first step: m_hat = g^2, so the change is -rate * sign(g)
    assert torch.allclose(w.step(idx, g1), -0.1 * torch.sign(g1))
    g2 = torch.tensor([[1.0, -4.0], [0.5, -1.0]])
    m_hat = (0.9 * 0.1 * g1 ** 2 + 0.1 * g2 ** 2) / (1 - 0.9 ** 2)
    assert torch.allclose(w.step(idx, g2), -0.1 * g2 / m_hat.sqrt())
    assert w.t.tolist() == [2, 0, 2] and w.m[1].abs().sum() == 0  # sample 1 was never visited


@pytest.mark.parametrize("scaling,expected", [("relu", [0.0, -0.1]), ("sigmoid", [-0.1, -0.1])])
def test_scaling_functions(scaling, expected):
    w = DataWriter((1, 2), rate=0.1, scaling=scaling)
    assert torch.allclose(w.step(torch.tensor([0]), torch.tensor([[-3.0, 3.0]])), torch.tensor([expected]), atol=1e-6)


def test_reference_code_settings():
    m = RWLSTM.reference_code(scaling="sigmoid")
    assert (m.data_lr, m.write_after, m.epochs, m.scaling, m.lr, m.batch_size) == (1e-3, 46, 50, "sigmoid", 1e-2, 32)
    b = RWLSTM(read="gradient", settings="benchmark")
    assert (b.data_lr, b.write_after, b.epochs) == (0.03, 10, 60)


def test_clear_errors(xy):
    X, y = xy
    with pytest.raises(ValueError, match="scaling"):
        RWLSTM(read="gradient", settings="benchmark", scaling="tanh")
    with pytest.raises(RuntimeError, match="not fitted"):
        RWLSTM(read="gradient", settings="benchmark").predict(X)
    bad = X.copy()
    bad[3, 2] = np.nan
    with pytest.raises(ValueError, match="X contains NaN"):
        RWLSTM(read="gradient", settings="benchmark").fit(bad, y)
    with pytest.raises(ValueError, match="y contains NaN"):
        RWLSTM(read="gradient", settings="benchmark").fit(X, np.where(np.arange(len(y))[:, None] == 0, np.inf, y))
    with pytest.raises(ValueError, match="y must have shape"):
        RWLSTM(read="gradient", settings="benchmark").fit(X, y[:-3])
    with pytest.raises(ValueError, match="X must have shape"):
        RWLSTM(read="gradient", settings="benchmark").fit(X[:, 0], y)
    m = RWLSTM(read="gradient", settings="benchmark", epochs=2).fit(X, y)
    with pytest.raises(ValueError, match="X contains NaN"):
        m.predict(bad)


def test_data_helpers_errors():
    from rwml import standardize
    with pytest.raises(ValueError, match="fewer than"):
        make_windows(np.arange(3.0), 8)
    with pytest.raises(ValueError, match="1-D"):
        make_windows(np.zeros((20, 2)), 4)
    with pytest.raises(ValueError, match="constant"):
        standardize(np.ones(5))
