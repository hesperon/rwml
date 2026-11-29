"""Corrector LSTM as the reference code runs it (settings="reference") and as the NCA 2024 paper describes it
(settings="nca2024": cell state, Euclidean distance, windows of k values), both with the paper's estimator "sarima", on a sine whose training part has a few far values. Prints the
test error of each and how many training values each model wrote. Takes a few minutes on CPU."""
import numpy as np

from rwml import CorrectorLSTM

r = np.random.default_rng(0)
n, split = 300, 240
series = np.sin(2 * np.pi * np.arange(n) / 24) + 0.05 * r.standard_normal(n)
train = series[:split].copy()
train[r.choice(np.arange(24, split), 8, replace=False)] += 2.5

REF = dict(estimator="sarima", settings="reference", epochs=40, correction_epoch=20)
NCA = dict(estimator="sarima", settings="nca2024", epochs=40, correction_epoch=20)
models = (("plain LSTM", CorrectorLSTM(delta_detect=float("inf"), **REF)),
          ("reference code", CorrectorLSTM(**REF)),
          ("paper, k = 1", CorrectorLSTM(window=1, **NCA)),
          ("paper, k = 4", CorrectorLSTM(window=4, **NCA)))
for name, m in models:
    m.fit(train)
    f = m.predict(series[:-1])[split - 1:]
    print(f"{name:15s} test MSE {np.mean((f - series[split:]) ** 2):.4f}   "
          f"wrote {int((np.abs(m.corrected_series_ - train.astype(np.float32)) > 1e-6).sum()):3d} of {split} values")
