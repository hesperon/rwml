"""Corrector LSTM in setup A of docs/benchmarks.md. Prints plain LSTM against Corrector LSTM.
Takes a few minutes on CPU."""
import numpy as np

from rwml import CorrectorLSTM

r = np.random.default_rng(0)
n, split = 300, 240
series = np.sin(2 * np.pi * np.arange(n) / 24) + 0.05 * r.standard_normal(n)
train = series[:split] + 0.5 * r.standard_normal(split)

for name, kw in (("plain LSTM", dict(threshold=float("inf"))), ("Corrector LSTM", {})):  # threshold inf: no writing
    m = CorrectorLSTM(**kw).fit(train)
    print(f"{name:14s} test MSE {np.mean((m.predict(series[split:-1]) - series[split + 1:]) ** 2):.4f}   "
          f"changed {int((m.corrected_series_ != train.astype(np.float32)).sum()):3d} of {split} values   "
          f"distance of the training series to the untouched series {np.abs(m.corrected_series_ - series[:split]).mean():.3f}")
