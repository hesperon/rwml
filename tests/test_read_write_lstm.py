"""The shared read-write base (rwml.read_write_lstm.ReadWriteLSTM), its two confirmed configurations and the errors for
the others; RWLSTM() (read="residual") against the batched trainer of the confirmation (scripts/rw_styles.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from rwml import RWLSTM, CorrectorLSTM, ReadWriteLSTM

ROOT = Path(__file__).resolve().parent.parent
SMALL = dict(epochs=6, write_epoch=3, hidden_size=8, lr=0.003, dropout=0.0)


def series(n=120, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n)
    s = np.sin(2 * np.pi * t / 12) + 0.02 * t + 0.1 * r.standard_normal(n)
    s[40] += 4.0  # one far value
    return ((s - s[:84].mean()) / s[:84].std()).astype(np.float32)


@pytest.mark.parametrize("read,write", [("state", "weight"), ("residual", "value"), ("gradient", "target"),
                                        ("state", "target")])
def test_combinations_never_validated_raise(read, write):
    with pytest.raises(ValueError, match="has not been validated") as e:
        ReadWriteLSTM(read, write)
    assert 'RWLSTM()' in str(e.value) and "CorrectorLSTM()" in str(e.value)


def test_state_settings_are_refused_with_the_residual_read():
    with pytest.raises(ValueError, match='settings of read="state"'):
        ReadWriteLSTM("residual", "weight", bound=2.0)
    with pytest.raises(ValueError, match='settings of read="state"'):
        RWLSTM(read="residual", correct_every=5)


def test_read_write_combinations_are_validated():
    """RWLSTM: write follows read (residual -> weight, gradient -> input); other combinations raise and name them"""
    assert (RWLSTM().read, RWLSTM().write) == ("residual", "weight")
    assert (RWLSTM(read="gradient").read, RWLSTM(read="gradient").write) == ("gradient", "input")
    assert RWLSTM(read="residual", write="weight").read == "residual"
    for read, write in (("residual", "input"), ("gradient", "weight"), ("state", None), ("state", "value"),
                        ("residual", "value")):
        with pytest.raises(ValueError, match='allowed: read="residual", write="weight", read="gradient", write="input"'):
            RWLSTM(read=read, write=write)
    with pytest.raises(ValueError, match=r'RWLSTM\(read="gradient", settings='):
        RWLSTM(settings="icdm2025")  # settings are the gradient method's published values
    with pytest.raises(TypeError, match="style"):
        RWLSTM(style="trim")  # removed from the public API in 1.0
    with pytest.raises(TypeError, match="preset"):
        RWLSTM(preset="icdm2025")


def test_gradient_method_warns_once_at_fit():
    import warnings

    import rwml.rw_lstm as M
    from rwml import make_windows
    X, y = make_windows(np.sin(np.arange(40) / 3), 3)
    M._WARNED["gradient"] = False
    with pytest.warns(UserWarning, match="ICDM 2025 method"):
        RWLSTM(read="gradient", epochs=1, write_after=0).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RWLSTM(read="gradient", epochs=1, write_after=0).fit(X, y)  # once per process


def test_confirmed_defaults():
    m = RWLSTM()
    assert (m.read, m.write, m.write_epoch, m.threshold) == ("residual", "weight", 25, 2.5)
    assert (m.hidden_size, m.lr, m.dropout, m.input, m.epochs, m.lr_step) == (24, 0.002982753918930202, 0.2, "diff",
                                                                             100, 40)
    c = CorrectorLSTM()
    assert (c.read, c.write, c.correction_epoch, c.write_epoch, c.threshold) == ("state", "value", 75, 75, 3.0)
    assert repr(RWLSTM(read="residual", epochs=30)) == "RWLSTM(epochs=30)"


def test_entry_points_equal_the_base():
    s = series()
    kw = {k: v for k, v in SMALL.items() if k != "write_epoch"}
    a = CorrectorLSTM(correction_epoch=SMALL["write_epoch"], **kw).fit(s[:84])
    b = ReadWriteLSTM("state", "value", **SMALL).fit(s[:84])
    assert np.array_equal(a.predict(s), b.predict(s)) and np.array_equal(a.written_, b.written_)
    c = RWLSTM(read="residual", **SMALL).fit(s[:84])
    d = ReadWriteLSTM("residual", "weight", **SMALL).fit(s[:84])
    assert np.array_equal(c.predict(s), d.predict(s)) and np.array_equal(c.written_, d.written_)


def test_trim_writes_loss_weights_not_values():
    s = series()
    tr = s[:84].copy()
    m = RWLSTM(read="residual", **SMALL).fit(tr)
    assert np.array_equal(tr, s[:84])  # the array given is not modified
    assert np.array_equal(m.corrected_series_, s[:84])  # no value written
    assert 40 in m.written_  # the far value is trimmed
    K = m._span
    assert np.array_equal(np.flatnonzero(m.loss_weights_ == 0) + K, m.written_)
    assert m.detected_[m.written_].all() and m.detected_.sum() == len(m.written_)
    assert np.all(np.isfinite(m.predict(s)))


@pytest.mark.parametrize("inp", ["diff", "raw"])
def test_trim_equals_the_confirmation_trainer(inp):
    """RWLSTM() and scripts/rw_styles.fit_style(style "Trim"), the trainer of the confirmed runs, on one
    series (dropout 0: the two draw their random numbers in a different order): the same targets trimmed, forecasts
    within float32 noise"""
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    R = pytest.importorskip("rw_styles")
    D = pytest.importorskip("stageD")
    s = series(seed=3)
    tr = s[:84]
    cfg = dict(hidden=8, lr=0.003, dropout=0.0, inp=inp, kt=2.5, rw_epoch=3)
    P, _, W, _ = R.fit_style([tr], cfg, 4, 0, "Trim", epochs=6)
    m = RWLSTM(read="residual", input=inp, window=4, **SMALL).fit(tr)
    K = m._span
    trimmed = (np.flatnonzero(W[0].numpy()[:84 - K] == 0) + K).tolist()
    assert trimmed and list(m.written_) == trimmed
    F = D.forecasts(P, [dict(z=s, Tt=84, n=len(s))], 4, inp)[0]
    f = m.predict(s)[83:-1]
    assert np.max(np.abs(f - F[:len(f)])) < 1e-3
