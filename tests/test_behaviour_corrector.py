"""Corrector LSTM on a synthetic example: a noisy sine whose training part carries extra Gaussian noise (sd 0.5); the
test part is clean. Default settings of every estimator; the plain LSTM is the same model with detection switched off.

Corrections do NOT help on spikes in this example (see README, "What to expect")."""
import functools
import time

import numpy as np
import pytest

pytest.importorskip("statsmodels")
from rwml import CorrectorLSTM  # noqa: E402


# These tests cover the published Kernel Corrector LSTM (settings "ida2024"), the package's CorrectorLSTM before 0.3.
# the published Kernel Corrector LSTM code with any estimator (its options): the legacy variant= path, which does not
# require the paper's estimator; the public form of the paper itself is CorrectorLSTM(estimator="kernel", settings="ida2024")
IDA = functools.partial(CorrectorLSTM, variant="package")
pytestmark = pytest.mark.filterwarnings("ignore:variant= is deprecated:DeprecationWarning")

N, SPLIT = 300, 240
ESTIMATORS = ("sarima", "kernel", "median")


def run(seed, estimators):
    """-> {name: (test MSE, distance of the training series to clean, seconds)}; "plain" is the LSTM without correction"""
    r = np.random.default_rng(seed)
    clean = np.sin(2 * np.pi * np.arange(N) / 24) + 0.05 * r.standard_normal(N)
    noisy = clean[:SPLIT] + 0.5 * r.standard_normal(SPLIT)
    out = {}
    for name in ("plain", *estimators):
        t0 = time.time()
        kw = dict(delta_detect=float("inf")) if name == "plain" else dict(estimator=name)
        m = IDA(seed=seed, **kw).fit(noisy)
        out[name] = (np.mean((m.predict(clean[SPLIT:-1]) - clean[SPLIT + 1:]) ** 2),
                     np.abs(m.corrected_series_ - clean[:SPLIT]).mean(), time.time() - t0)
    return out


@pytest.mark.parametrize("estimator", ["sarima", "kernel"])
def test_smoke(estimator):
    """One seed, loose bar: the corrected series is closer to clean and the forecast is not clearly worse."""
    r = run(0, [estimator])
    assert r[estimator][1] < r["plain"][1]
    assert r[estimator][0] < 1.1 * r["plain"][0]


@pytest.mark.slow
def test_noisy_series_20_seeds():
    """Seeds 10 to 29, every estimator against the plain LSTM. The bar applies to sarima and kernel; median
    (beta) is reported only. Bars were set before the 20-seed results of the estimators were seen."""
    R = [run(s, ESTIMATORS) for s in range(10, 30)]
    A = {name: np.array([r[name] for r in R]) for name in ("plain", *ESTIMATORS)}
    p = A["plain"]
    print(f"\n{'estimator':10s} {'MSE':>7s} {'vs plain':>9s} {'better':>7s} {'closer':>7s} {'seconds':>8s}")
    print(f"{'plain':10s} {p[:, 0].mean():7.4f} {'':>9s} {'':>7s} {'':>7s} {p[:, 2].mean():8.1f}")
    stats = {}
    for name in ESTIMATORS:
        a = A[name]
        stats[name] = (int((a[:, 0] < p[:, 0]).sum()), int((a[:, 1] < p[:, 1]).sum()), a[:, 0].mean() / p[:, 0].mean())
        print(f"{name:10s} {a[:, 0].mean():7.4f} {100 * (stats[name][2] - 1):+8.0f}% {stats[name][0]:4d}/20 "
              f"{stats[name][1]:4d}/20 {a[:, 2].mean():8.1f}")
    wins, closer, ratio = stats["sarima"]
    assert wins >= 15 and closer >= 14 and ratio < 0.85
    wins, closer, ratio = stats["kernel"]
    assert wins >= 12 and ratio < 1.0
