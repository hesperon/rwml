import numpy as np
import pytest
import torch
from torch import nn

from rwml import LSTMForecaster, PastPropLSTM

SMALL = dict(window=5, hidden_size=4, epochs=3, batch_size=1)


def series(n=80, seed=0):
    r = np.random.default_rng(seed)
    s = np.sin(2 * np.pi * np.arange(n) / 12) + 0.05 * r.standard_normal(n)
    s[n // 2] += 3
    return s


@pytest.mark.parametrize("variant", ["epoch", "instance", "selective"])
def test_fit_forecast_shapes_and_callers_array(variant):
    s = series()
    s0 = s.copy()
    m = PastPropLSTM(variant, wait=1, **SMALL).fit(s)
    assert np.array_equal(s, s0)
    assert m.corrected_series_.shape == s.shape
    assert m.forecast(s).shape == (len(s) - 5,)
    assert not np.array_equal(m.corrected_series_, s.astype(np.float32).astype(float))


def test_zero_rate_is_plain_lstm():
    """data_lr = 0: the series is untouched and the weights equal those of an independent plain loop."""
    s = series().astype(np.float32)
    m = PastPropLSTM("instance", data_lr=0.0, seed=1, **SMALL).fit(s)
    assert np.array_equal(m.corrected_series_, s)
    torch.manual_seed(1)
    plain = LSTMForecaster(1, 4, 1, 1, 0.0)
    opt = torch.optim.Adam(plain.parameters(), lr=1e-3)
    st = torch.tensor(s)
    for _ in range(3):
        for i in range(len(s) - 5):
            opt.zero_grad()
            nn.functional.mse_loss(plain(st[i:i + 5].view(1, 5, 1)), st[i + 5].view(1, 1)).backward()
            opt.step()
    for p, q in zip(m.model.parameters(), plain.parameters()):
        assert torch.allclose(p, q)


def test_epoch_variant_first_epoch_is_plain():
    """Epoch-wise: deltas are added only after an epoch, so one epoch gives the weights of plain training."""
    s = series()
    a = PastPropLSTM("epoch", **{**SMALL, "epochs": 1}).fit(s)
    b = PastPropLSTM("epoch", data_lr=0.0, **{**SMALL, "epochs": 1}).fit(s)
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(p, q)
    assert not np.array_equal(a.corrected_series_, b.corrected_series_)


def test_epoch_delta_is_average_gradient():
    """One epoch, Epoch-wise, batch 1: the change of a time point is -data_lr times the mean, over the windows it is
    in, of the gradient of that window's loss, taken with the weights at that step."""
    s = series(n=20).astype(np.float32)
    m = PastPropLSTM("epoch", window=5, hidden_size=3, epochs=1, data_lr=0.5, seed=0).fit(s)
    torch.manual_seed(0)
    net = LSTMForecaster(1, 3, 1, 1, 0.0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    st = torch.tensor(s)
    acc, cnt = np.zeros(20), np.zeros(20)
    for i in range(15):
        x = st[i:i + 5].clone().requires_grad_(True)
        loss = nn.functional.mse_loss(net(x.view(1, 5, 1)), st[i + 5].view(1, 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc[i:i + 5] += -0.5 * x.grad.numpy()
        cnt[i:i + 5] += 1
    expect = s + acc / np.maximum(cnt, 1)
    assert np.allclose(m.corrected_series_, expect, atol=1e-6)


def test_selective_keeps_top_share_and_waits():
    s = series()
    m = PastPropLSTM("selective", wait=2, keep=0.1, neighbours=0, **{**SMALL, "epochs": 2}).fit(s)
    assert np.array_equal(m.corrected_series_, s.astype(np.float32).astype(float))  # waiting epochs: no change
    m = PastPropLSTM("selective", wait=0, keep=0.1, neighbours=0, **{**SMALL, "epochs": 1}).fit(s)
    changed = (m.corrected_series_ != s.astype(np.float32).astype(float)).sum()
    assert 0 < changed <= int(np.ceil(0.1 * len(s)))


def test_bad_variant():
    with pytest.raises(ValueError):
        PastPropLSTM("weekly")
