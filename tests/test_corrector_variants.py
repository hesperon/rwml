"""Gate 1 of docs/protocol/corrector_lstm.md: the "reference" and "paper" variants of CorrectorLSTM."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("statsmodels")
from rwml import CorrectorLSTM, LSTMForecaster  # noqa: E402
from rwml.corrector_lstm import dtw, dtw_reference  # noqa: E402

SMALL = dict(hidden_size=4, epochs=6, detect_epoch=2, estimator_params={"period": 4})
VARIANTS = [dict(estimator="sarima", settings="reference", delta_detect=0.3),
            dict(estimator="sarima", settings="nca2024", window=3, delta_detect=0.3, auto_order=False)]


def series(n=60, seed=0):
    r = np.random.default_rng(seed)
    s = np.sin(2 * np.pi * np.arange(n) / 12) + 0.05 * r.standard_normal(n)
    s[[20, 41]] += 3
    return s


@pytest.mark.parametrize("kw", VARIANTS)
def test_only_flagged_training_values_are_written(kw):
    s = series()
    keep = s.copy()
    m = CorrectorLSTM(seed=0, **SMALL, **kw).fit(s[:48])
    assert np.array_equal(s, keep)
    assert m.corrected_series_.shape == m.detected_.shape == (48,)
    changed = m.corrected_series_ != s[:48].astype(np.float32)
    assert changed.any() and not changed[~m.detected_].any()
    assert not changed[-1]  # the last value is only a target, never an input


@pytest.mark.parametrize("kw", VARIANTS)
def test_test_values_are_never_read(kw):
    """fit sees the training part only; forecasts are causal: a change at j changes no forecast before j."""
    a, b = series(), series()
    b[48:] = np.random.default_rng(5).standard_normal(12)
    ma, mb = (CorrectorLSTM(seed=0, **SMALL, **kw).fit(s[:48]) for s in (a, b))
    for p, q in zip(ma.model.parameters(), mb.model.parameters()):
        assert torch.equal(p, q)
    assert np.array_equal(ma.corrected_series_, mb.corrected_series_)
    f, g = ma.predict(a), ma.predict(b)
    assert np.array_equal(f[:48], g[:48]) and not np.array_equal(f[48:], g[48:])


@pytest.mark.parametrize("kw", VARIANTS)
def test_same_seed_same_result(kw):
    a, b = (CorrectorLSTM(seed=3, **SMALL, **kw).fit(series()) for _ in range(2))
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(p, q)
    assert np.array_equal(a.corrected_series_, b.corrected_series_)
    assert np.array_equal(a.predict(series()), b.predict(series()))


@pytest.mark.parametrize("validation_pass", [False, True])
def test_reference_without_writing_is_the_notebooks_plain_loop(validation_pass):
    """The notebook's loops, with real torch DataLoaders (each pass over one takes a random number): seed, model,
    then each epoch a pass over the training loader (zero_grad, forward with dropout, MSE, step) and, for its plain
    LSTM, a pass over the validation loader in eval mode."""
    from torch.utils.data import DataLoader, TensorDataset
    s = series().astype(np.float32)
    torch.manual_seed(1)
    plain = LSTMForecaster(1, 4, 1, 1, 0.2)
    opt = torch.optim.Adam(plain.parameters(), lr=0.01, betas=(0.9, 0.98), eps=1e-9)
    train = DataLoader(TensorDataset(torch.tensor(s[:-1]).view(-1, 1, 1), torch.tensor(s[1:]).view(-1, 1)),
                       batch_size=1, shuffle=False)
    val = DataLoader(TensorDataset(torch.zeros(5, 1, 1)), batch_size=1, shuffle=False)
    for _ in range(6):
        plain.train()
        for x, y in train:
            opt.zero_grad()
            nn.functional.mse_loss(plain(x), y).backward()
            opt.step()
        if validation_pass:
            plain.eval()
            with torch.no_grad():
                for (x,) in val:
                    plain(x)
    m = CorrectorLSTM(estimator="sarima", settings="reference", delta_detect=float("inf"), seed=1, **SMALL)
    m._validation_pass = validation_pass
    m.fit(s)
    for p, q in zip(m.model.parameters(), plain.parameters()):
        assert torch.equal(p, q)


def test_reference_dtw_matches_the_package_dtw():
    r = np.random.default_rng(0)
    for _ in range(20):
        a, b = r.standard_normal(12), r.standard_normal(12)
        assert dtw_reference(a, b) == pytest.approx(dtw(a, b), rel=1e-12)


def test_variant_defaults_and_checks():
    ref, pap = CorrectorLSTM(estimator="sarima", settings="reference"), CorrectorLSTM(estimator="sarima", settings="nca2024")
    assert (ref.estimator, ref.detect_epoch, ref.delta_detect, ref.delta_correct) == ("sarima", 48, 0.6, 0.2)
    assert ref.estimator_params == {"period": 12}
    assert (pap.estimator, pap.detect_epoch, pap.delta_detect, pap.window) == ("sarima", 49, 1.2, 1)
    assert (pap.auto_order, pap.correct_every, pap.patience) == (True, False, 5)
    assert not CorrectorLSTM(estimator="sarima", settings="nca2024", estimator_params={"order": (1, 0, 1)}).auto_order
    with pytest.raises(ValueError):
        CorrectorLSTM(estimator="sarima", settings="reference", correct_every=True)
    with pytest.raises(ValueError):
        CorrectorLSTM(estimator="kernel", settings="nca2024", auto_order=True)  # not the paper's estimator
    assert CorrectorLSTM().estimator == "kernel" and CorrectorLSTM().settings is None  # the method
    with pytest.raises(ValueError):
        CorrectorLSTM(estimator="sarima", settings="reference", window=4)
    with pytest.raises(ValueError):
        CorrectorLSTM(settings="other")


# The notebook itself, on 3 fixed NAB series. Needs the user's local copies (never committed):
#   RWML_REF_NOTEBOOK=/path/corrector_LSTM_main.ipynb  RWML_NAB_DATA=/path/NAB/data
NOTEBOOK, NAB = os.environ.get("RWML_REF_NOTEBOOK"), os.environ.get("RWML_NAB_DATA")
ORACLE_SERIES = ["realTweets/Twitter_volume_IBM.csv", "artificialWithAnomaly/art_daily_jumpsup.csv",
                 "realKnownCause/nyc_taxi.csv"]


@pytest.mark.skipif(not (NOTEBOOK and NAB), reason="needs RWML_REF_NOTEBOOK and RWML_NAB_DATA")
@pytest.mark.parametrize("name", ORACLE_SERIES)
def test_reference_variant_reproduces_the_notebook(name, tmp_path):
    pytest.importorskip("similaritymeasures")
    out = tmp_path / "nb.npz"
    run = subprocess.run([sys.executable, str(Path(__file__).with_name("notebook_oracle.py")), NOTEBOOK,
                          os.path.join(NAB, name), str(out)], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    nb = np.load(out)
    s, k = nb["cLSTM_series"], int(nb["cLSTM_split_index"])  # k = 439 training pairs of the first 500 values
    train, test = slice(0, k), slice(k, len(s) - 1)
    plain = CorrectorLSTM(estimator="sarima", settings="reference", delta_detect=float("inf"), seed=0)
    plain._validation_pass = True  # LSTMModel's loop also runs over the validation loader every epoch
    plain.fit(s[:k + 1])
    np.testing.assert_allclose(plain.predict(s)[train], nb["LSTM_predicted_train"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(plain.predict(s)[test], nb["LSTM_predicted_val"], atol=1e-4, rtol=0)
    m = CorrectorLSTM(estimator="sarima", settings="reference", seed=0)
    m._init_draws = 2  # the notebook builds its cLSTM after the plain LSTM's two forecast loops (seed 0, 2 draws)
    m.fit(s[:k + 1])
    written = np.flatnonzero(m.corrected_series_ != s[:k + 1].astype(np.float32))
    nb_written = np.flatnonzero(nb["cLSTM_corrected"][:k + 1] != s[:k + 1].astype(np.float32))
    assert np.array_equal(written, nb_written)
    np.testing.assert_allclose(m.corrected_series_, nb["cLSTM_corrected"][:k + 1], atol=1e-6, rtol=0)
    np.testing.assert_allclose(m.predict(m.corrected_series_)[train], nb["cLSTM_predicted_train"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(m.predict(s)[test], nb["cLSTM_predicted_val"], atol=1e-4, rtol=0)
