import numpy as np
import pytest
import torch

from rwml.experimental import PatienceWrite, RollbackWrite, TrimWrite, WindowLSTM

SMALL = dict(window=6, hidden_size=4, epochs=4, batch_size=8)


def series(n=240, seed=0, glitches=(60, 61, 150)):
    r = np.random.default_rng(seed)
    s = np.sin(2 * np.pi * np.arange(n) / 12) + 0.05 * r.standard_normal(n)
    s[list(glitches)] += 4
    return s


def test_window_lstm_shapes_and_callers_array():
    s = series()
    s0 = s.copy()
    m = WindowLSTM(**SMALL).fit(s[:200])
    assert np.array_equal(s, s0)
    assert m.forecast(s).shape == (len(s) - 6,)
    assert m.forecast(s, 200).shape == (40,)
    with pytest.raises(ValueError):
        m.forecast(s, 3)


def test_window_lstm_forecast_is_level_free():
    """The window minus its median goes in and the median is added back: a constant shift moves the forecast by it."""
    s = series()
    m = WindowLSTM(**SMALL).fit(s)
    assert np.allclose(m.forecast(s + 5.0), m.forecast(s) + 5.0, atol=1e-4)


def test_same_seed_same_result():
    a, b = (WindowLSTM(seed=3, **SMALL).fit(series()) for _ in range(2))
    assert np.array_equal(a.forecast(series()), b.forecast(series()))


def test_trim_write_weights_only():
    s = series()
    m = TrimWrite(k=3.5, at=5, **{**SMALL, "epochs": 12}).fit(s)
    assert m.trimmed_.shape == s.shape and not m.trimmed_[:6].any()
    assert m.trimmed_[[60, 150]].all()  # the large glitches are trimmed
    assert m.trimmed_.mean() < 0.2


def test_trim_write_without_hits_equals_plain():
    s = series()
    a = TrimWrite(k=1e9, at=2, **SMALL).fit(s)
    b = WindowLSTM(**SMALL).fit(s)
    assert not a.trimmed_.any()
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(p, q)


def test_rollback_write_is_causal_and_rolls_back():
    s = series(glitches=(60, 210, 211, 212, 213, 214))  # a long departure in the forecast part: a level change
    m = RollbackWrite(k=3.5, rollback=2, gate=False, **SMALL).fit(s[:200], n_val=50)
    f = m.forecast(s)
    assert f.shape == (len(s) - 150,)
    # causal: changing a later value changes no earlier forecast
    s2 = s.copy()
    s2[230] += 10
    assert np.array_equal(m.forecast(s2)[:230 - 150], f[:230 - 150])
    w = m.written_series_
    assert np.array_equal(w[:150], s[:150])  # nothing before the end of training is written
    assert np.array_equal(w[210:215], s[210:215])  # rolled back after 2 writes: the values are accepted


def test_rollback_gate_closed_means_plain():
    s = series()
    m = RollbackWrite(gate=True, **SMALL).fit(s[:200], n_val=50)
    if not m.gate_open_:
        assert np.array_equal(m.forecast(s), WindowLSTM(**SMALL).fit(s[:150]).forecast(s, 150))


def test_a_writer_that_does_not_write_reports_no_episodes():
    s = series()
    m = RollbackWrite(gate=False, **SMALL).fit(s[:200], n_val=50)
    m.L_ = 0  # what a closed gate or a learned patience of 0 sets
    f = m.forecast(s)
    assert m.episodes_ == [] and np.array_equal(m.written_series_, s) and len(f) == 90


def test_patience_write_learns_patience():
    r = np.random.default_rng(1)
    s = np.sin(2 * np.pi * np.arange(400) / 12) + 0.05 * r.standard_normal(400)
    for t0 in (40, 90, 140, 190, 240, 290, 340):
        s[t0:t0 + 3] += 4  # departures of 3 steps that come back
    m = PatienceWrite(k=3.5, **{**SMALL, "epochs": 8}).fit(s[:360], n_val=100)
    assert m.patience_ >= 1 and len(m.return_times_) >= 1
    f = m.forecast(s)
    assert f.shape == (len(s) - 260,) and np.isfinite(f).all()
    assert np.array_equal(m.written_series_[:260], s[:260])


def square(n=600):
    """Noise-free square wave, period 100: the only far residuals are at the 2% of steps where it jumps."""
    s = np.where(np.arange(n) % 100 < 50, 1.0, -1.0)
    return (s - s.mean()) / s.std()


def test_trim_write_on_a_noise_free_series_trims_only_the_jumps():
    """Without a floor the robust spread of the residuals is near zero and many exact fits look far; with the
    default floor (5% of the standard deviation of the series) only targets near the jumps are trimmed: within one
    input window of a jump (the window still holds the jump), and less than half as many as without the floor.
    (The share itself depends on the torch build: 1.8% with torch 2.6 on Windows, 5.7% with torch 2.15 on Linux; the
    trimmed targets lie within 0 and 5 steps of a jump respectively.)"""
    s, kw = square(), dict(window=12, hidden_size=16, epochs=8, batch_size=1)
    bare = TrimWrite(k=3.5, at=5, min_spread=0.0, **kw).fit(s)
    floored = TrimWrite(k=3.5, at=5, **kw).fit(s)
    jumps = np.flatnonzero(np.abs(np.diff(s)) > 1e-9) + 1
    pos = np.flatnonzero(np.asarray(floored.trimmed_, bool))
    assert all(np.min(np.abs(jumps - p)) <= kw["window"] for p in pos)
    assert floored.trimmed_.mean() < 0.5 * bare.trimmed_.mean()


def test_rollback_write_on_a_flat_series_with_spikes_opens_episodes_only_at_the_spikes():
    s = np.zeros(900)
    s[np.arange(900) % 97 == 40] = 6.0
    s = (s - s.mean()) / s.std()
    kw = dict(window=12, hidden_size=16, epochs=8, batch_size=1, rollback=2, gate=False)
    episodes = []
    for floor in (0.0, 0.05):
        m = RollbackWrite(k=3.5, min_spread=floor, **kw).fit(s[:800], n_val=200)
        m.forecast(s)
        episodes.append(len(m.episodes_))
    spikes_after = int(np.sum(np.arange(600, 900) % 97 == 40))
    # with the floor: one write episode per spike; without it the threshold is the median residual and every
    # spike opens further episodes while it is inside the window
    assert episodes[1] == spikes_after and episodes[0] > 2 * spikes_after


def test_fit_needs_validation_part():
    with pytest.raises(ValueError):
        RollbackWrite(**SMALL).fit(series(), n_val=0)
