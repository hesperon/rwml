"""CorrectorLSTM, the method (read and write frozen in Stage C, base LSTM confirmed in Stage D of
docs/protocol/corrector_lstm.md), every option, and the three presets of the published versions."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rwml import CorrectorLSTM, LSTMForecaster
from rwml.corrector_lstm import SETTINGS_ESTIMATOR
from rwml.corrector_lstm import DEFAULTS

FAST = dict(hidden_size=4, epochs=6, correction_epoch=3)
STAGE_C = dict(input="raw", window=4, lr=0.0010405841387027184, dropout=0.0)  # the Stage C base
DATA = Path(__file__).with_name("data") / "presets_before_oneclass.npz"
# presets_before_oneclass.npz was made on the laptop (rwml 0.3.0); this is the full environment that reproduces it bit
# for bit (checked 2026-11-29): Python, platform, torch, numpy, scipy, statsmodels
PRESETS_MADE_WITH = ["3.10", "win32", "2.6.0+cu124", "1.26.4", "1.13.1", "0.13.5"]


def env_fingerprint():
    """the environment that determines the presets' results: Python major.minor, platform, torch, numpy, scipy and
    statsmodels versions (the SARIMA fit and the LSTM weights differ in the last digits across them)"""
    import sys

    import numpy
    import scipy
    import statsmodels
    import torch
    return [f"{sys.version_info[0]}.{sys.version_info[1]}", sys.platform, torch.__version__, numpy.__version__,
            scipy.__version__, statsmodels.__version__]


# the same presets, inputs and settings, made in the release environment (scripts/make_preset_reference.py)
PRESETS_RELEASE_ENV = Path(__file__).with_name("data") / "presets_release_env.npz"


def series(n=120, seed=0):
    r = np.random.default_rng(seed)
    s = np.sin(2 * np.pi * np.arange(n) / 12) + 0.05 * r.standard_normal(n)
    s[[30, 70]] += 3
    return s


def check_log(m, s):
    """the logged outcomes agree with the series: written positions changed, nothing else changed"""
    changed = np.flatnonzero(m.corrected_series_ != np.asarray(s, np.float32))
    assert np.array_equal(changed, m.written_)
    logged = sorted({t for c in m.corrections_ for t, o in zip(c["flagged"], c["outcome"]) if o == "written"})
    assert logged == m.written_.tolist()
    assert set(m.written_) <= set(np.flatnonzero(m.detected_))


# ------------------------------------------------------------------------------------------------- the defaults
def test_defaults_are_the_confirmed_stage_d_configuration():
    m = CorrectorLSTM()
    assert m.settings is None
    assert (m.hidden_size, m.dropout, m.window, m.season, m.input, m.epochs, m.lr_step, m.correction_epoch) == (
        24, 0.2, 4, None, "diff", 100, 40, 75)
    assert m.lr == 0.002982753918930202
    assert (m.distance, m.estimator, m.state, m.threshold, m.correction, m.bound) == (
        "euclidean", "kernel", "cell", 3.0, "gradient", 3.0)
    assert m.accept_if_loss_decreases is True and m.correct_every is None and m.estimator_params == {}
    assert repr(m) == "CorrectorLSTM()"


@pytest.mark.parametrize("season, window", [(None, 4), (1, 4), (4, 4), (7, 7), (12, 12), (24, 24)])
def test_window_is_one_seasonal_period(season, window):
    """window None: max(season, 4), the rule of Stage D (P = max(m, 4)); an integer window overrides it"""
    m = CorrectorLSTM(season=season)
    assert m.window == window and m._span == window + 1
    assert CorrectorLSTM(season=12, window=6).window == 6
    assert repr(CorrectorLSTM(season=12)) == "CorrectorLSTM(season=12)"
    with pytest.raises(ValueError):
        CorrectorLSTM(season=0)
    with pytest.raises(ValueError):
        CorrectorLSTM(estimator="sarima", settings="nca2024", season=12)


def test_defaults_match_the_stage_d_decision_file():
    root = Path(__file__).resolve().parent.parent
    f = root / "docs/protocol/corrector_lstm_default/stageD/step2/decision.json"
    if not f.exists():
        pytest.skip("the Stage D decision file is in the research repository only")
    dec = json.loads(f.read_text())
    cfg = dec["lstm"]["cfg"]
    assert dec["E1"]["cfg"] == cfg and dec["write_space"] == "level"
    assert (cfg["hidden"], cfg["lr"], cfg["dropout"], cfg["ce"], cfg["inp"], cfg["w"]) == (
        DEFAULTS["hidden_size"], DEFAULTS["lr"], DEFAULTS["dropout"], DEFAULTS["correction_epoch"], DEFAULTS["input"],
        "P")
    assert DEFAULTS["window"] is None  # "P": one seasonal period
    scripts = root / "scripts"
    sys.path.insert(0, str(scripts))
    B = pytest.importorskip("stageB")
    assert B.CANDIDATES["E1"] == dict(z=DEFAULTS["threshold"], estimator="kernel_x", correction="grad")


def test_same_computation_as_the_stage_c_code():
    """The default reads and writes like the batched Stage C code (scripts/stageB.py, arm E1) on one series: same
    positions written, values and forecasts equal up to float32 summation order."""
    scripts = Path(__file__).resolve().parent.parent / "scripts"
    sys.path.insert(0, str(scripts))
    B = pytest.importorskip("stageB")
    r = np.random.default_rng(3)
    s = np.cumsum(r.standard_normal(150))
    s = ((s - s.mean()) / s.std()).astype(np.float32)
    s[[20, 60, 100]] += 3
    cfg = dict(B.stagec_configs()["E1"][3], hidden=6, ce=10)
    P, S, w = B.fit_batch([s], "E1", cfg, 3, epochs=20, dev="cpu")
    m = CorrectorLSTM(hidden_size=6, epochs=20, correction_epoch=10, seed=3, **STAGE_C).fit(s)
    assert len(w[0]) > 0 and w[0] == m.written_.tolist()
    np.testing.assert_allclose(m.corrected_series_, S[0], atol=1e-3)
    fb = B.forward(P, torch.tensor(np.lib.stride_tricks.sliding_window_view(s, 4)[None].copy()))[0][0].numpy()
    np.testing.assert_allclose(m.predict(s)[3:], fb, atol=1e-3)


# -------------------------------------------------------------------------------------------------- behaviour
def test_fit_predict_and_callers_array():
    s = series()
    keep = s.copy()
    m = CorrectorLSTM(**FAST).fit(s)
    assert np.array_equal(s, keep)
    assert m.corrected_series_.shape == m.detected_.shape == m.distances_.shape == s.shape
    assert m.predict(s).shape == s.shape
    assert len(m.written_) > 0
    check_log(m, s)
    assert not m.detected_[:3].any() and not m.detected_[-1]  # no window ends before window - 1 or at the last value


def test_same_seed_same_result():
    a, b = (CorrectorLSTM(seed=2, **FAST).fit(series()) for _ in range(2))
    assert np.array_equal(a.corrected_series_, b.corrected_series_)
    assert np.array_equal(a.predict(series()), b.predict(series()))


def test_no_flags_is_the_plain_lstm():
    """threshold = inf flags nothing: the weights are those of an independent plain loop over windows of 4"""
    s = series().astype(np.float32)
    torch.manual_seed(1)
    plain = LSTMForecaster(1, 4, 1, 1, 0.0)
    opt = torch.optim.Adam(plain.parameters(), lr=STAGE_C["lr"], betas=(0.9, 0.98), eps=1e-9)
    X = torch.tensor(np.lib.stride_tricks.sliding_window_view(s[:-1], 4).copy())
    Y = torch.tensor(s[4:])
    for _ in range(6):
        for i in range(len(X)):
            opt.zero_grad()
            nn.functional.mse_loss(plain(X[i].view(1, 4, 1)), Y[i].view(1, 1)).backward()
            opt.step()
    m = CorrectorLSTM(threshold=float("inf"), seed=1, **FAST, **STAGE_C).fit(s)
    assert len(m.written_) == 0 and not m.detected_.any()
    for p, q in zip(m.model.parameters(), plain.parameters()):
        assert torch.equal(p, q)


def test_test_values_are_never_read():
    a, b = series(), series()
    b[100:] = np.random.default_rng(5).standard_normal(20)
    ma, mb = (CorrectorLSTM(seed=0, **FAST).fit(x[:100]) for x in (a, b))
    assert np.array_equal(ma.corrected_series_, mb.corrected_series_)
    f, g = ma.predict(a), ma.predict(b)
    assert np.array_equal(f[:100], g[:100]) and not np.array_equal(f[100:], g[100:])


# ---------------------------------------------------------------------------------------------- every option
OPTIONS = [dict(distance="dtw"), dict(state="hidden"), dict(correction="search"), dict(bound=None), dict(bound=1.0),
           dict(accept_if_loss_decreases=False), dict(correct_every=1), dict(threshold=1.0), dict(estimator="median"),
           dict(estimator=lambda H: np.roll(H, 1, 0)), dict(estimator_params=dict(window=6, sigma=0.5)),
           dict(window=1), dict(window=7), dict(dropout=0.2), dict(lr=0.01)]


@pytest.mark.parametrize("kw", OPTIONS, ids=lambda kw: ",".join(f"{k}={v if not callable(v) else 'callable'}"
                                                                 for k, v in kw.items()))
def test_every_option_fits_and_logs_consistently(kw):
    s = series()
    m = CorrectorLSTM(seed=0, **{**FAST, **kw}).fit(s)
    check_log(m, s)
    assert np.isfinite(m.predict(s)).all()
    for k, v in kw.items():
        if not callable(v):
            assert getattr(m, k) == (dict(v) if isinstance(v, dict) else v)


def test_options_change_the_result():
    s = series()
    base = CorrectorLSTM(seed=0, **FAST).fit(s)
    for kw in (dict(distance="dtw"), dict(state="hidden"), dict(correction="search"), dict(threshold=1.0)):
        other = CorrectorLSTM(seed=0, **{**FAST, **kw}).fit(s)
        assert not np.array_equal(other.corrected_series_, base.corrected_series_) or \
            not np.array_equal(other.distances_, base.distances_), kw


def test_sarima_estimator():
    pytest.importorskip("statsmodels")
    s = series()
    m = CorrectorLSTM(seed=0, estimator="sarima", **FAST).fit(s)
    check_log(m, s)


def test_written_values_stay_within_the_bound():
    s = series()
    for bound in (3.0, 1.0):
        m = CorrectorLSTM(seed=0, bound=bound, accept_if_loss_decreases=False, **FAST).fit(s)
        for c in m.corrections_:
            for v, old, lo, hi, out in zip(c["new"], c["old"], c["lo"], c["hi"], c["outcome"]):
                # the search starts at the old value; when nothing beats it, it stays (outcome "unchanged")
                assert lo - 1e-6 <= v <= hi + 1e-6 or (v == old and out == "unchanged")
                assert s.min() - 1e-6 <= lo and hi <= s.max() + 1e-6
    m = CorrectorLSTM(seed=0, bound=None, **FAST).fit(s)
    assert all(lo == -np.inf and hi == np.inf for c in m.corrections_ for lo, hi in zip(c["lo"], c["hi"]))


def test_accept_if_loss_decreases():
    s = series()
    m = CorrectorLSTM(seed=0, threshold=0.5, **FAST).fit(s)
    out = [(o, ln, lo) for c in m.corrections_ for o, ln, lo in zip(c["outcome"], c["loss_new"], c["loss_old"])]
    assert all(ln < lo for o, ln, lo in out if o == "written")
    assert all(not ln < lo for o, ln, lo in out if o == "rejected")
    assert any(o == "rejected" for o, *_ in out)
    off = CorrectorLSTM(seed=0, threshold=0.5, accept_if_loss_decreases=False, **FAST).fit(s)
    assert not any(o == "rejected" for c in off.corrections_ for o in c["outcome"])
    assert len(off.written_) >= len(m.written_)


@pytest.mark.parametrize("every,expected", [(None, [3]), (1, [3, 4, 5]), (2, [3, 5])])
def test_correct_every(every, expected):
    m = CorrectorLSTM(seed=0, correct_every=every, **FAST).fit(series())
    assert [c["epoch"] for c in m.corrections_] == expected


def test_threshold_is_robust_z_of_the_distances():
    m = CorrectorLSTM(seed=0, **FAST).fit(series())
    d = np.asarray(m.corrections_[-1]["dist"])
    med = np.median(d)
    assert m.threshold_ == pytest.approx(med + 3.0 * 1.4826 * np.median(np.abs(d - med)))
    assert np.array_equal(np.flatnonzero(m.distances_ > m.threshold_), np.flatnonzero(m.detected_))


def test_on_epoch_is_called_every_epoch():
    seen = []
    CorrectorLSTM(seed=0, **FAST).fit(series(), on_epoch=seen.append)
    assert seen == list(range(1, 7))


@pytest.mark.parametrize("kw", [dict(distance="cosine"), dict(state="gate"), dict(correction="newton"),
                                dict(estimator="ets"), dict(estimator=3), dict(bound=0), dict(bound=-1.0),
                                dict(threshold=-1.0), dict(window=0), dict(window=2.5), dict(correction_epoch=6),
                                dict(correction_epoch=-1), dict(correct_every=0), dict(correct_every=1.5)])
def test_bad_settings(kw):
    with pytest.raises(ValueError):
        CorrectorLSTM(**{**FAST, **kw})


def test_clear_errors():
    with pytest.raises(RuntimeError):
        CorrectorLSTM().predict(series())
    with pytest.raises(ValueError):
        CorrectorLSTM().fit(np.zeros((20, 2)))
    with pytest.raises(ValueError):
        CorrectorLSTM().fit(np.zeros(5))  # fewer than window + 2 values
    with pytest.raises(ValueError):
        CorrectorLSTM().fit(np.where(np.arange(50) == 5, np.nan, 0.0))
    with pytest.raises(TypeError):
        CorrectorLSTM(delta_detect=0.6)  # a setting of the published versions needs settings=
    with pytest.raises(ValueError):
        CorrectorLSTM(settings="ida2024", threshold=2.0)  # a setting of the method does not apply to settings=
    with pytest.raises(ValueError):
        CorrectorLSTM(settings="nca2025")
    with pytest.raises(ValueError):
        CorrectorLSTM(settings="ida2024", variant="package")


# -------------------------------------------------------------------------------------------------------- presets
PRESET_CASES = {"ida2024": dict(hidden_size=4, epochs=6, correction_epoch=3, delta_detect=0.3, delta_correct=0.2),
                "nca2024": dict(hidden_size=4, epochs=6, correction_epoch=3, window=3, delta_detect=0.3,
                                auto_order=False, estimator_params={"period": 4}),
                "reference": dict(hidden_size=4, epochs=6, correction_epoch=3, delta_detect=0.3,
                                  estimator_params={"period": 4})}


@pytest.mark.bitexact  # floating point differs across CPUs: exact only on the machine that made the reference
@pytest.mark.parametrize("preset", list(PRESET_CASES))
def test_presets_are_the_published_versions_bit_for_bit(preset):
    """Two references, each compared only in the exact environment that made it (``env_fingerprint``: Python,
    platform, torch, numpy, scipy, statsmodels; the LSTM weights and the SARIMA fit differ in the last digits across
    them): presets_before_oneclass.npz, stored from the code before presets existed
    (variants "package", "paper", "reference") on the laptop; presets_release_env.npz, the same presets, inputs and
    settings in the release environment (torch 2.15 CPU on Linux). Skipped only where neither matches;
    test_preset_defaults_are_the_published_settings is the check that runs everywhere."""
    pytest.importorskip("statsmodels")
    here = env_fingerprint()
    rel = np.load(PRESETS_RELEASE_ENV)
    if here == PRESETS_MADE_WITH:
        ref = np.load(DATA)
    elif here == [str(x) for x in rel["made_with"]]:
        ref = rel
    else:
        pytest.skip(f"stored results were made with {PRESETS_MADE_WITH} and {list(rel['made_with'])}, this is {here}")
    s = ref["series"]
    m = CorrectorLSTM(estimator=SETTINGS_ESTIMATOR[preset], settings=preset, seed=0, **PRESET_CASES[preset]).fit(s[:48])
    assert np.array_equal(m.corrected_series_, ref[f"{preset}_corrected"])
    assert np.array_equal(m.detected_, ref[f"{preset}_detected"])
    assert np.array_equal(m.predict(s), ref[f"{preset}_predict"])
    assert (m.corrected_series_ != s[:48].astype(np.float32)).any()


def test_preset_defaults_are_the_published_settings():
    ida, nca, ref = (CorrectorLSTM(estimator=SETTINGS_ESTIMATOR[p], settings=p) for p in ("ida2024", "nca2024", "reference"))
    for m in (ida, nca, ref):
        assert (m.hidden_size, m.lr, m.dropout, m.epochs, m.lr_step) == (12, 0.01, 0.2, 100, 40)
    assert (ida.estimator, ida.delta_detect, ida.delta_correct, ida.detect_epoch, ida.window) == (
        "kernel", 0.6, 0.5, 48, 1)
    assert (nca.estimator, nca.delta_detect, nca.delta_correct, nca.detect_epoch, nca.auto_order) == (
        "sarima", 1.2, 0.2, 49, True)
    assert (ref.estimator, ref.estimator_params, ref.delta_detect, ref.detect_epoch) == (
        "sarima", {"period": 12}, 0.6, 48)
    assert repr(nca) == "CorrectorLSTM(estimator='sarima', settings='nca2024')"
    assert CorrectorLSTM(estimator="sarima", settings="nca2024", correction_epoch=30).detect_epoch == 29


def test_preset_attributes_and_private_settings_reach_the_published_version():
    m = CorrectorLSTM(estimator="sarima", settings="reference")
    m._validation_pass = True
    assert m._impl._validation_pass is True and m._validation_pass is True


def test_settings_must_not_change_the_method():
    """settings= selects published values only: the estimator must be the paper's, read/write must be state/value"""
    for st, est in SETTINGS_ESTIMATOR.items():
        assert CorrectorLSTM(estimator=est, settings=st).settings == st
        other = "kernel" if est == "sarima" else "sarima"
        with pytest.raises(ValueError, match=f"estimator={est!r}"):
            CorrectorLSTM(estimator=other, settings=st)
    with pytest.raises(ValueError, match="estimator='sarima'"):
        CorrectorLSTM(settings="nca2024")  # the method's default estimator is "kernel"
    assert CorrectorLSTM(settings="ida2024").settings == "ida2024"  # the kernel default matches ida2024
    for read, write in (("residual", "weight"), ("state", "weight"), ("gradient", "input")):
        with pytest.raises(ValueError, match='read="state", write="value"'):
            CorrectorLSTM(read=read, write=write)
    assert CorrectorLSTM(read="state", write="value").settings is None


def test_variant_is_a_deprecated_alias():
    with pytest.warns(DeprecationWarning):
        m = CorrectorLSTM(variant="paper")
    assert m.settings == "nca2024"
    with pytest.warns(DeprecationWarning):
        assert CorrectorLSTM(variant="package").settings == "ida2024"
    with pytest.raises(ValueError):
        CorrectorLSTM(variant="other")


def test_old_class_names_still_work():
    import rwml
    with pytest.warns(DeprecationWarning):
        p = rwml.PaperCorrectorLSTM(correct_epoch=30)
    assert p.settings == "nca2024" and p.detect_epoch == 29
    with pytest.warns(DeprecationWarning):
        assert rwml.KernelCorrectorLSTM().settings == "ida2024"
    assert "PaperCorrectorLSTM" not in rwml.__all__ and "KernelCorrectorLSTM" not in rwml.__all__
