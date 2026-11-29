import functools
import pathlib

import numpy as np
import pytest

from rwml import CorrectorLSTM
from rwml.estimators import DEFAULT_ON_MAX_ITER, DEFAULT_THRESHOLDS, ESTIMATORS, kernel, median

SMALL = dict(hidden_size=4, epochs=6, detect_epoch=2)

# These tests cover the published Kernel Corrector LSTM (settings "ida2024"), the package's CorrectorLSTM before 0.3.
# the published Kernel Corrector LSTM code with any estimator (its options): the legacy variant= path, which does not
# require the paper's estimator; the public form of the paper itself is CorrectorLSTM(estimator="kernel", settings="ida2024")
IDA = functools.partial(CorrectorLSTM, variant="package")
pytestmark = pytest.mark.filterwarnings("ignore:variant= is deprecated:DeprecationWarning")
KCLSTM = functools.partial(CorrectorLSTM, estimator="kernel", settings="ida2024")  # was KernelCorrectorLSTM


def series(n=60, seed=0):
    r = np.random.default_rng(seed)
    s = np.sin(2 * np.pi * np.arange(n) / 12) + 0.05 * r.standard_normal(n)
    s[[20, 41]] += 3
    return s


# ---- kernel, eq. (2) of the Kernel Corrector LSTM paper

def test_kernel_by_hand():
    """H = 0, 1, 3 (one unit), window 2 (one neighbour on each side), sigma 1.
    i=0 and i=2 have the single neighbour 1. i=1: neighbours 0 and 3 with weights exp(-1/2) and exp(-4/2)."""
    out = kernel(np.array([[0.0], [1.0], [3.0]]), window=2, sigma=1.0)
    middle = (0 * np.exp(-0.5) + 3 * np.exp(-2.0)) / (np.exp(-0.5) + np.exp(-2.0))
    assert np.allclose(out[:, 0], [1.0, middle, 1.0])


def test_kernel_weights_fall_with_distance():
    """The negative exponent: the closer neighbour dominates (the PDF prints eq. (3) without the minus sign)."""
    out = kernel(np.array([[0.0], [1.0], [3.0]]), window=2, sigma=0.5)
    assert out[1, 0] < 0.1


def test_kernel_window_excludes_i_and_is_bounded():
    H = np.arange(7.0)[:, None]
    wide = dict(window=2, sigma=1e6)  # equal weights: the plain mean of the window
    assert np.allclose(kernel(H, **wide)[3], 3.0)  # mean of 2 and 4, not of 2, 3, 4
    spike = H.copy()
    spike[3] = 100.0
    assert np.allclose(kernel(spike, **wide)[3], 3.0)  # h_i itself is not in its own estimate
    far = H.copy()
    far[0] = 100.0
    assert np.allclose(kernel(far, **wide)[3], 3.0)  # time steps outside the window do not count
    assert np.allclose(kernel(H, window=4, sigma=1e6)[3], 3.0) and np.allclose(kernel(H, window=4, sigma=1e6)[0], 1.5)


def test_kernel_identical_states_give_zero_correction():
    H = np.full((6, 3), 0.25)
    assert np.array_equal(kernel(H), H)
    m = IDA(estimator=lambda S: kernel(np.full_like(S, 0.25)) + (S - 0.25), **SMALL).fit(series())
    assert not m.detected_.any()


def test_median_by_hand():
    H = np.array([[0.0], [10.0], [2.0], [4.0], [100.0]])
    assert np.allclose(median(H, window=2)[:, 0], [10.0, 1.0, 7.0, 51.0, 4.0])  # neighbours only


def test_builtins():
    assert sorted(ESTIMATORS) == ["kernel", "median", "sarima"]
    with pytest.raises(ValueError, match="estimator must be one of"):
        IDA(estimator="ets")


def test_kernel_corrector_lstm_is_a_published_setting():
    """KernelCorrectorLSTM is now CorrectorLSTM(estimator="kernel", settings="ida2024"); the old name still works,
    with a warning."""
    import rwml
    k = KCLSTM(hidden_size=4)
    assert isinstance(k, CorrectorLSTM) and k.settings == "ida2024" and k.estimator == "kernel"
    with pytest.warns(DeprecationWarning):
        old = rwml.KernelCorrectorLSTM(hidden_size=4)
    assert isinstance(old, CorrectorLSTM) and old.settings == "ida2024" and old.estimator == "kernel"
    assert KCLSTM(estimator_params=dict(window=8)).estimator_params == dict(window=8)


def test_clear_errors():
    s = series()
    with pytest.raises(ValueError, match="delta_correct"):
        IDA(delta_detect=0.2, delta_correct=0.9)
    assert IDA(delta_detect=float("inf")).delta_correct == 0.5  # the plain LSTM switch stays valid
    with pytest.raises(RuntimeError, match="not fitted"):
        IDA().predict(s)
    with pytest.raises(ValueError, match="1-D"):
        IDA().fit(np.zeros((20, 2)))
    with pytest.raises(ValueError, match="at least 5"):
        IDA().fit(s[:3])
    with pytest.raises(ValueError, match="NaN"):
        IDA().fit(np.where(np.arange(len(s)) == 5, np.nan, s))


# ---- the estimator hyperparameter of CorrectorLSTM

def test_default_thresholds():
    d, c = IDA(), IDA(estimator="sarima")
    assert (d.estimator, d.delta_detect, d.delta_correct) == ("kernel", 0.6, 0.5)  # kernel is the default
    assert (c.delta_detect, c.delta_correct) == (0.6, 0.2)
    k = KCLSTM()
    assert (k.estimator, k.delta_detect, k.delta_correct) == ("kernel", 0.6, 0.5)
    assert DEFAULT_THRESHOLDS["median"] == (0.6, 0.2)
    c = IDA(estimator=lambda H: H, delta_correct=0.3)
    assert (c.delta_detect, c.delta_correct) == (0.6, 0.3)


def test_identity_estimator_flags_nothing():
    s = series()
    m = IDA(estimator=lambda H: H, **SMALL).fit(s)
    assert not m.detected_.any() and (m.distances_ == 0).all()
    assert np.array_equal(m.corrected_series_, s.astype(np.float32))


def test_estimator_params_reach_the_estimator():
    seen = {}

    def est(H, shift=0.0):
        seen["shape"], seen["shift"] = H.shape, shift
        return H + shift

    m = IDA(estimator=est, estimator_params=dict(shift=1.0), **SMALL).fit(series())
    assert seen == dict(shape=(59, 4), shift=1.0)
    assert m.detected_[3:-1].all()  # every state is 1 away from its estimate in all 4 units


@pytest.mark.parametrize("name", sorted(ESTIMATORS))
def test_builtin_shape_and_fit(name):
    if name == "sarima":
        pytest.importorskip("statsmodels")
    H = np.random.default_rng(0).standard_normal((40, 4)) * 0.3
    out = ESTIMATORS[name](H)
    assert out.shape == H.shape and np.isfinite(out).all()
    s = series()
    m = IDA(estimator=name, **SMALL).fit(s)
    assert m.corrected_series_.shape == s.shape and np.isfinite(m.predict(s)).all()
    assert not (m.corrected_series_ != s.astype(np.float32))[~m.detected_].any()


# ---- on_max_iter

def searcher(on_max_iter=None, estimator="sarima", **kw):
    """State = the input in every unit, so the distance to a forecast of zeros is 4|x|."""
    import torch
    m = IDA(hidden_size=4, estimator=estimator, on_max_iter=on_max_iter, **kw)
    m._state = lambda v: torch.full((1, 4), float(v))
    m.n_max_iter_ = 0
    return m


def test_on_max_iter_defaults_follow_the_papers():
    assert DEFAULT_ON_MAX_ITER == dict(sarima="keep_last", kernel="restore", median="keep_last")
    assert IDA(estimator="sarima").on_max_iter == "keep_last"
    assert IDA().on_max_iter == "restore" and KCLSTM().on_max_iter == "restore"
    assert IDA(estimator="kernel", on_max_iter="keep_last").on_max_iter == "keep_last"
    assert IDA(estimator=lambda H: H).on_max_iter == "keep_last"
    with pytest.raises(ValueError):
        IDA(on_max_iter="drop")


def test_on_max_iter_restore_and_keep_last():
    """From 1.0 the forecast needs 10 steps of 0.1; with max_steps=5 the search runs out half way."""
    keep, restore = searcher("keep_last", max_steps=5), searcher("restore", max_steps=5)
    assert keep._correct(1.0, np.zeros(4)) == pytest.approx(0.5) and keep.n_max_iter_ == 1
    assert restore._correct(1.0, np.zeros(4)) == 1.0 and restore.n_max_iter_ == 1
    assert searcher(estimator="kernel", max_steps=5)._correct(1.0, np.zeros(4)) == 1.0  # the kernel default


def test_on_max_iter_does_not_touch_searches_that_finish():
    for mode in ("keep_last", "restore"):
        m = searcher(mode)
        assert abs(m._correct(1.0, np.zeros(4))) <= 0.05 + 1e-6 and m.n_max_iter_ == 0  # reached the threshold
        early = m._correct(3.0, np.array([2.0, -1.0, 2.0, -1.0]))  # cannot reach it: stops early, keeps its last value
        assert early != 3.0 and m.n_max_iter_ == 0
    m = searcher("restore", delta_correct=0.4 + 1e-6, max_steps=9)
    assert m._correct(1.0, np.zeros(4)) == pytest.approx(0.1) and m.n_max_iter_ == 0  # threshold reached on the last step


# ---- regression: "sarima" is the implementation from before the estimator hyperparameter

def test_sarima_equals_the_previous_computation():
    """The estimator used to be computed inline as below; "sarima" gives exactly the same corrections."""
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    def previous(H):
        signal = H.ravel()
        fit = SARIMAX(signal, order=(1, 0, 1), seasonal_order=(2, 1, 2, H.shape[1]), enforce_stationarity=True,
                      initialization="approximate_diffuse", enforce_invertibility=False).fit(disp=False)
        return np.asarray(fit.predict(start=0, end=len(signal) - 1)).reshape(H.shape)

    a = IDA(estimator="sarima", seed=2, **SMALL).fit(series())
    b = IDA(estimator=previous, seed=2, **SMALL).fit(series())
    assert np.array_equal(a.corrected_series_, b.corrected_series_) and np.array_equal(a.detected_, b.detected_)
    assert (a.corrected_series_ != series().astype(np.float32)).any()


@pytest.mark.bitexact  # floating point differs across CPUs: exact only on the machine that stored it
def test_sarima_matches_the_stored_result():
    """Output of the commit before the estimator hyperparameter (seed 2, small model), stored in tests/data.
    Compared only on the platform and library versions that produced it: on others the LSTM weights and the SARIMA
    fit differ in the last digits and other time steps cross the threshold (seen on Linux with newer versions).
    test_sarima_equals_the_previous_computation is the check that runs everywhere."""
    statsmodels = pytest.importorskip("statsmodels")
    import sys

    import torch
    f = np.load(pathlib.Path(__file__).parent / "data" / "corrector_sarima_before_estimators.npz")
    here = [sys.platform, torch.__version__, statsmodels.__version__]
    if here != list(f["made_with"]):
        pytest.skip(f"stored result was made with {list(f['made_with'])}, this is {here}")
    m = IDA(estimator="sarima", seed=2, **SMALL).fit(series())
    assert np.array_equal(m.detected_, f["detected"])
    assert np.array_equal(m.corrected_series_, f["corrected"])
