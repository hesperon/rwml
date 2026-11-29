import functools

import numpy as np
import pytest
import torch

pytest.importorskip("statsmodels")
from rwml import CorrectorLSTM  # noqa: E402

# The published NCA 2024 Corrector LSTM as its paper describes it (settings "nca2024"; PaperCorrectorLSTM before 0.3).
NCA = functools.partial(CorrectorLSTM, estimator="sarima", settings="nca2024")
# the published Kernel Corrector LSTM code with any estimator (its options): the legacy variant= path, which does not
# require the paper's estimator; the public form of the paper itself is CorrectorLSTM(estimator="kernel", settings="ida2024")
IDA = functools.partial(CorrectorLSTM, variant="package")
pytestmark = pytest.mark.filterwarnings("ignore:variant= is deprecated:DeprecationWarning")

SMALL = dict(hidden_size=4, epochs=6, correction_epoch=3, auto_order=False)


def series(n=60, seed=0):
    r = np.random.default_rng(seed)
    s = np.sin(2 * np.pi * np.arange(n) / 12) + 0.05 * r.standard_normal(n)
    s[[20, 41]] += 3
    return s


def test_window_one_without_writing_is_the_corrector_twin():
    """With writing off and windows of one value, the paper variant trains exactly like CorrectorLSTM's plain twin
    (the benchmark shares that twin between them)."""
    s = series()
    a = NCA(window=1, delta_detect=float("inf"), seed=1, **SMALL).fit(s)
    b = IDA(hidden_size=4, epochs=6, delta_detect=float("inf"), seed=1, estimator="sarima").fit(s)
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(p, q)
    assert np.array_equal(a.predict(s), b.predict(s))


@pytest.mark.parametrize("window", [1, 4])
def test_fit_predict_shapes_and_callers_array(window):
    s = series()
    keep = s.copy()
    m = NCA(window=window, delta_detect=0.3, seed=0, **SMALL).fit(s)
    assert np.array_equal(s, keep)
    assert m.corrected_series_.shape == s.shape and m.detected_.shape == s.shape
    assert m.predict(s).shape == s.shape and np.isfinite(m.predict(s)).all()
    changed = np.flatnonzero(np.abs(m.corrected_series_ - s.astype(np.float32)) > 1e-6)
    assert set(changed) <= set(np.flatnonzero(m.detected_))  # only flagged values are written


def test_the_compared_state_is_the_cell_state():
    from rwml import LSTMForecaster
    m = NCA(window=3, hidden_size=4)
    torch.manual_seed(0)
    m.model = LSTMForecaster(1, 4, 1, 1, 0.0)
    w = torch.tensor([[0.1, -0.4, 0.7]])
    _, (h, c) = m.model.lstm(torch.relu(m.model.linear_in(w.view(1, 3, 1))))
    assert torch.equal(m._cell(w), c[0]) and not torch.allclose(m._cell(w), h[0])


def search_model(window=1):
    """A model whose cell state is the last input in every unit, so the distance to a target is 2|x - target|."""
    m = NCA(window=window, hidden_size=4, delta_detect=0.6, delta_correct=0.2)
    m.n_max_iter_, m._range = 0, (-1.0, 1.0)
    m._cell = lambda w: w[:, -1:].repeat(1, 4)
    return m


@pytest.mark.parametrize("x0", [1.0, -1.0])
def test_search_reaches_the_expected_state(x0):
    m, s = search_model(), torch.tensor([0.0, x0, 0.0])
    flagged, d0 = m._search(s, 2, torch.zeros(4))
    assert flagged and d0 == pytest.approx(2 * abs(x0)) and abs(float(s[1])) <= 0.1 + 1e-6


def test_search_keeps_the_closest_value_when_it_stops_early():
    """Steps of 0.1 from 1.0 never land closer than 0.05 to the target 0.05, so the correction threshold (distance
    0.01) is out of reach: the search stops after ``patience`` steps without a new minimum and writes the value with
    the smallest distance (0.0 or 0.1)."""
    m, s = search_model(), torch.tensor([0.0, 1.0, 0.0])
    m.delta_correct = 0.01
    m._search(s, 2, torch.full((4,), 0.05))
    assert abs(float(s[1]) - 0.05) <= 0.05 + 1e-6


def test_search_leaves_values_below_delta_detect():
    m, s = search_model(), torch.tensor([0.0, 0.2, 0.0])
    flagged, _ = m._search(s, 2, torch.zeros(4))  # distance 0.4 < 0.6
    assert not flagged and float(s[1]) == pytest.approx(0.2)


def test_bad_correct_epoch():
    with pytest.raises(ValueError):
        NCA(epochs=10, correction_epoch=10)


def test_written_values_stay_in_the_range_of_the_series():
    """The expected state asks for 3.0, outside the range (-1, 1): the search stops at the bound and writes 1.0."""
    m, s = search_model(), torch.tensor([0.0, 0.5, 0.0])
    m._search(s, 2, torch.full((4,), 3.0))
    assert float(s[1]) == pytest.approx(1.0)


def counting(monkeypatch, shift=1.0):
    """Replaces the sarima estimator and auto_arima by counters (expected states = recorded states + shift)."""
    import rwml.corrector_lstm as cl
    import rwml.estimators as est
    calls = {"estimate": 0, "auto": 0, "params": []}

    def estimate(H, **params):
        calls["estimate"] += 1
        calls["params"].append(dict(params))
        return H + shift

    def auto(H, period=None):
        calls["auto"] += 1
        return {"order": (1, 0, 0), "seasonal_order": (0, 1, 1)}
    monkeypatch.setitem(cl.ESTIMATORS, "sarima", estimate)
    monkeypatch.setattr(est, "auto_sarima_order", auto)
    return calls


def test_auto_order_once_per_series_and_reusable(monkeypatch):
    calls = counting(monkeypatch)
    kw = dict(hidden_size=4, epochs=6, correction_epoch=3, delta_detect=0.3)
    m = NCA(correct_every=True, **kw).fit(series())
    assert m.auto_order and calls["auto"] == 1 and calls["estimate"] == 3  # records in epochs 2, 3, 4
    assert all(p == {"order": (1, 0, 0), "seasonal_order": (0, 1, 1)} for p in calls["params"])
    assert m.estimator_params_ == {"order": (1, 0, 0), "seasonal_order": (0, 1, 1)}
    m2 = NCA(estimator_params=m.estimator_params_, **kw).fit(series())
    assert not m2.auto_order and calls["auto"] == 1  # the cached orders are reused, auto_arima is not run again


def test_correction_once_by_default_every_epoch_on_request(monkeypatch):
    s = series()
    calls = counting(monkeypatch, shift=5.0)  # every state far from its expected state: everything is flagged
    once = NCA(delta_detect=0.3, **SMALL).fit(s)
    assert calls["estimate"] == 1
    every = NCA(delta_detect=0.3, correct_every=True, **SMALL).fit(s)
    assert calls["estimate"] == 1 + 3
    assert once.detected_[:-1].all() and every.detected_[:-1].all()
    assert not np.array_equal(once.corrected_series_, every.corrected_series_)


def test_auto_sarima_order_runs_auto_arima():
    pytest.importorskip("pmdarima")
    from rwml.estimators import auto_sarima_order
    r = np.random.default_rng(0)
    H = np.sin(2 * np.pi * np.arange(240) / 4).reshape(60, 4) + 0.05 * r.standard_normal((60, 4))
    o = auto_sarima_order(H)
    assert len(o["order"]) == 3 and len(o["seasonal_order"]) == 3 and o["order"][1] == 0 and o["seasonal_order"][1] == 1
