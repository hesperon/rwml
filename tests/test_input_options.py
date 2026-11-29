"""The input option of CorrectorLSTM ("raw", "diff", "revin"; protocol addendum 8) and its agreement with the batched
trainer of the Stage D tuning (scripts/stageD.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from rwml import CorrectorLSTM

ROOT = Path(__file__).resolve().parent.parent


def series(n=120, seed=0, trend=0.02):
    r = np.random.default_rng(seed)
    t = np.arange(n)
    s = np.sin(2 * np.pi * t / 12) + trend * t + 0.1 * r.standard_normal(n)
    s[40] += 3.0  # one glitch, so the corrector has something to read
    return ((s - s[:84].mean()) / s[:84].std()).astype(np.float32)


def small(**kw):
    return CorrectorLSTM(**dict(dict(epochs=4, correction_epoch=2, hidden_size=8, lr=0.003, dropout=0.0), **kw))


def test_diff_is_the_default():
    s = series()
    a, b = small().fit(s[:84]), small(input="diff").fit(s[:84])
    assert np.array_equal(a.predict(s), b.predict(s))
    assert np.array_equal(a.written_, b.written_)


@pytest.mark.parametrize("inp", ["diff", "revin"])
def test_shift_moves_the_forecast(inp):
    """with diff and revin the forecast follows the level: shifting the inputs by c shifts the forecasts by c"""
    s = series()
    m = small(input=inp, threshold=float("inf")).fit(s[:84])
    assert np.allclose(m.predict(s + 5.0), m.predict(s) + 5.0, atol=1e-4)


def test_diff_span_and_length_check():
    m = small(input="diff", window=6)
    assert m._span == 7
    with pytest.raises(ValueError):
        m.fit(series()[:8])
    with pytest.raises(ValueError):
        CorrectorLSTM(input="log")


@pytest.mark.parametrize("inp", ["diff", "revin"])
def test_writes_and_forecasts_are_finite(inp):
    s = series()
    m = small(input=inp).fit(s[:84])
    assert np.all(np.isfinite(m.predict(s)))
    assert np.all(np.isfinite(m.corrected_series_))
    assert m.corrections_ and len(m.corrections_[0]["dist"]) == 84 - m._span


@pytest.mark.parametrize("inp", ["raw", "diff", "revin"])
@pytest.mark.parametrize("arm", ["lstm", "E1"])
def test_package_equals_the_stage_d_trainer(inp, arm):
    """the package and scripts/stageD.fit_batch: same written positions, forecasts within float32 noise"""
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    D = pytest.importorskip("stageD")
    s = series(seed=3)
    tr = s[:84]
    cfg = dict(hidden=8, lr=0.003, dropout=0.0, ce=2, inp=inp, w="4")
    P, _, wr = D.fit_batch([tr], arm, cfg, 4, 0, epochs=4, dev="cpu")
    d = dict(z=s, Tt=84, n=len(s))
    F = D.forecasts(P, [d], 4, inp)[0]
    m = small(input=inp, threshold=3.0 if arm == "E1" else float("inf")).fit(tr)
    f = m.predict(s)[83:-1]
    assert list(m.written_) == wr[0]
    assert np.max(np.abs(f - F[:len(f)])) < 1e-3
