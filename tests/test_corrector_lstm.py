import functools

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("statsmodels")
from rwml import CorrectorLSTM, LSTMForecaster  # noqa: E402
from rwml.corrector_lstm import dtw  # noqa: E402


# These tests cover the published Kernel Corrector LSTM (settings "ida2024"), the package's CorrectorLSTM before 0.3.
# the published Kernel Corrector LSTM code with any estimator (its options): the legacy variant= path, which does not
# require the paper's estimator; the public form of the paper itself is CorrectorLSTM(estimator="kernel", settings="ida2024")
IDA = functools.partial(CorrectorLSTM, variant="package")
pytestmark = pytest.mark.filterwarnings("ignore:variant= is deprecated:DeprecationWarning")

SMALL = dict(hidden_size=4, epochs=6, detect_epoch=2, estimator="sarima")


def series(n=60, seed=0):
    r = np.random.default_rng(seed)
    s = np.sin(2 * np.pi * np.arange(n) / 12) + 0.05 * r.standard_normal(n)
    s[[20, 41]] += 3
    return s


def test_dtw():
    assert dtw([0.3, -1.0, 2.0], [0.3, -1.0, 2.0]) == 0
    assert dtw([0.0, 0.0], [1.0, 1.0]) == pytest.approx(2.0)  # the diagonal path, two point distances of 1
    assert dtw([0.0, 0.0, 5.0], [0.0, 5.0, 5.0]) == pytest.approx(2.0)  # warping: two unit steps in time


def test_fit_predict_and_callers_array():
    s = series()
    s0 = s.copy()
    m = IDA(**SMALL).fit(s)
    assert np.array_equal(s, s0)
    assert m.corrected_series_.shape == m.detected_.shape == m.distances_.shape == s.shape
    assert m.predict(s).shape == s.shape
    assert not m.detected_[:3].any() and not m.detected_[-1]
    changed = m.corrected_series_ != s.astype(np.float32)
    assert not changed[~m.detected_].any()  # only flagged time steps are ever changed


def test_same_seed_same_result():
    a, b = (IDA(seed=2, **SMALL).fit(series()) for _ in range(2))
    assert np.array_equal(a.corrected_series_, b.corrected_series_) and np.array_equal(a.predict(series()), b.predict(series()))


def test_no_detection_equals_plain_lstm():
    """Infinite threshold (no detection) and a threshold nothing reaches (SARIMA runs, nothing flagged) both give
    the weights of an independent plain training loop."""
    s = series().astype(np.float32)
    torch.manual_seed(1)
    x, y = torch.tensor(s[:-1]), torch.tensor(s[1:])
    plain = LSTMForecaster(1, 4, 1, 1, 0.2)
    opt = torch.optim.Adam(plain.parameters(), lr=0.01, betas=(0.9, 0.98), eps=1e-9)
    plain.train()
    for _ in range(6):
        for t in range(len(x)):
            opt.zero_grad()
            nn.functional.mse_loss(plain(x[t].view(1, 1, 1)), y[t].view(1, 1)).backward()
            opt.step()
    for thr in (float("inf"), 1e9):
        m = IDA(delta_detect=thr, seed=1, **SMALL).fit(s)
        assert np.array_equal(m.corrected_series_, s)
        for p, q in zip(m.model.parameters(), plain.parameters()):
            assert torch.equal(p, q)


def searcher(state):
    m = IDA(hidden_size=4, estimator="sarima")
    m._state = lambda v: state(float(v)).view(1, 4)
    return m


@pytest.mark.parametrize("x0", [1.0, -1.0])
def test_search_reaches_the_forecast(x0):
    """State = the input in every unit, forecast 0: distance 4|x|, below the correction threshold 0.2 for |x| <= 0.05."""
    m = searcher(lambda v: torch.full((4,), v))
    assert abs(m._correct(x0, np.zeros(4))) <= 0.05 + 1e-6


def test_search_that_cannot_reach_the_threshold_stops_near_the_closest_point():
    m, forecast = searcher(lambda v: torch.full((4,), v)), np.array([2.0, -1.0, 2.0, -1.0])
    dist = lambda v: dtw(forecast, np.full(4, v))  # noqa: E731  no input brings it below 0.2
    x = m._correct(3.0, forecast)
    best = min(dist(v) for v in np.arange(-3, 3, 0.01))
    assert dist(x) < dist(3.0) and dist(x) <= best + 0.5


def test_search_leaves_inputs_below_the_delta_detect():
    m = searcher(lambda v: torch.full((4,), v))
    assert m._correct(0.1, np.zeros(4)) == 0.1  # distance 0.4 < 0.6
