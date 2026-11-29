"""Behaviour on a synthetic example: a noisy sine. The training inputs carry extra Gaussian noise (sd 0.5), the
training targets and the test data are clean. RW-LSTM runs with the package defaults (correction rate 0.03, writing
from epoch 10 of 60), the plain LSTM is the same model with correction rate 0.

Seeds: the defaults were chosen on seeds 0 to 49 of this example. The slow test runs on seeds 200 to 219, which were
never used for any choice, and its bar was fixed before those seeds were run.

Writes do NOT help on spikes or level shifts in this example (see README, "When it does not help")."""
import numpy as np
import pytest

from rwml import RWLSTM, make_windows

N, SPLIT, WINDOW = 600, 480, 8


def run(seed):
    """-> test MSE plain, test MSE RW, distance of the training inputs to clean before and after writing"""
    r = np.random.default_rng(seed)
    clean = np.sin(2 * np.pi * np.arange(N) / 24) + 0.05 * r.standard_normal(N)
    noisy = clean.copy()
    noisy[:SPLIT] += 0.5 * r.standard_normal(SPLIT)
    Xc, yc = make_windows(clean, WINDOW)
    Xn, _ = make_windows(noisy, WINDOW)
    n = SPLIT - WINDOW
    plain, rw = (RWLSTM(read="gradient", settings="benchmark", seed=seed, **kw).fit(Xn[:n], yc[:n]) for kw in (dict(data_lr=0.0), {}))
    mse = lambda m: np.mean((m.predict(Xc[n:]) - yc[n:]) ** 2)  # noqa: E731
    return mse(plain), mse(rw), np.abs(Xn[:n] - Xc[:n]).mean(), np.abs(rw.written_data_ - Xc[:n]).mean()


def test_smoke():
    """Quick check with a loose bar: the written inputs are closer to clean and the forecast is not clearly worse."""
    mse_plain, mse_rw, before, after = np.mean([run(s) for s in range(3)], 0)
    assert after < before
    assert mse_rw < 1.1 * mse_plain


@pytest.mark.slow
def test_noisy_inputs_20_fresh_seeds():
    """Out of sample: seeds 200 to 219. Bar: forecast better on at least 12 of 20 seeds, mean error below the plain
    LSTM, written inputs closer to clean on at least 18 of 20."""
    R = np.array([run(s) for s in range(200, 220)])
    wins, closer = int((R[:, 1] < R[:, 0]).sum()), int((R[:, 3] < R[:, 2]).sum())
    print(f"\nforecast better on {wins}/20, MSE plain {R[:, 0].mean():.4f} RW {R[:, 1].mean():.4f} "
          f"({100 * (R[:, 1].mean() / R[:, 0].mean() - 1):+.0f}%), median ratio {np.median(R[:, 1] / R[:, 0]):.2f}, "
          f"worst ratio {(R[:, 1] / R[:, 0]).max():.2f}, closer on {closer}/20, distance {R[:, 2].mean():.3f} -> {R[:, 3].mean():.3f}")
    assert wins >= 12 and closer >= 18
    assert R[:, 1].mean() < R[:, 0].mean()
