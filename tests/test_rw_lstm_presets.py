"""RWLSTM settings of the gradient method (docs/protocol/rw_lstm.md, Gate 1d)."""
import numpy as np
import pytest

from rwml import RWLSTM, make_windows
from rwml.rw_lstm import DEFAULTS, SETTINGS


def data(n=80, seed=0):
    r = np.random.default_rng(seed)
    s = np.sin(np.arange(n) / 3) + 0.1 * r.standard_normal(n)
    return make_windows(s, 3)


def test_icdm2025_settings():
    m = RWLSTM(read="gradient", settings="icdm2025")
    assert (m.lr, m.batch_size, m.data_lr, m.write_after, m.epochs, m.average_start) == (1e-3, 1, 1e-3, 46, 50, "zero")
    assert (m.hidden_size, m.dropout, m.lr_step, m.beta, m.scaling) == (20, 0.2, 40, 0.9, None)


def test_given_values_override_the_settings():
    m = RWLSTM(read="gradient", settings="icdm2025", scaling="relu", dropout=0.0, seed=4)
    assert (m.scaling, m.dropout, m.seed, m.lr) == ("relu", 0.0, 4, 1e-3)


def test_reference_settings_are_reference_code_with_first_average():
    X, y = data()
    a = RWLSTM(read="gradient", settings="reference", epochs=6, write_after=3).fit(X, y)
    b = RWLSTM.reference_code(average_start="first", epochs=6, write_after=3).fit(X, y)
    assert np.array_equal(a.written_data_, b.written_data_)
    assert np.array_equal(a.predict(X), b.predict(X))


def test_default_reads_residuals_and_benchmark_keeps_the_old_defaults():
    assert RWLSTM().read == "residual" and RWLSTM().settings is None
    m = RWLSTM(read="gradient", settings="benchmark")
    assert all(getattr(m, k) == v for k, v in DEFAULTS.items())
    with pytest.raises(TypeError, match='read="gradient"'):
        RWLSTM(data_lr=0.1)  # a keyword of the gradient method needs read="gradient"
    m = RWLSTM(epochs=40, lr_step=16, hidden_size=12, lr=0.001, dropout=0.0, seed=1)  # shared keywords: read="residual"
    assert m.read == "residual" and (m.epochs, m.lr_step, m.hidden_size, m.lr, m.dropout) == (40, 16, 12, 0.001, 0.0)


def test_bad_arguments():
    with pytest.raises(ValueError):
        RWLSTM(read="gradient", settings="icdm2024")
    with pytest.raises(TypeError):
        RWLSTM(read="gradient", settings="benchmark", rate=0.1)
    assert set(SETTINGS) == {"icdm2025", "reference", "benchmark"}
