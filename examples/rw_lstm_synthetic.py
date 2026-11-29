"""The RW-LSTM of the ICDM 2025 paper, RWLSTM(read="gradient", write="input") (experimental), in setup A of
docs/benchmarks.md. Prints plain LSTM against RW-LSTM."""
import numpy as np

from rwml import RWLSTM, make_windows

r = np.random.default_rng(0)
n, split, window = 600, 480, 8
series = np.sin(2 * np.pi * np.arange(n) / 24) + 0.05 * r.standard_normal(n)
train = series.copy()
train[:split] += 0.5 * r.standard_normal(split)
Xs, ys = make_windows(series, window)
Xt, _ = make_windows(train, window)
k = split - window

for name, kw in (("plain LSTM", dict(data_lr=0.0)), ("RW-LSTM", {})):
    m = RWLSTM(read="gradient", **kw).fit(Xt[:k], ys[:k])
    print(f"{name:10s} test MSE {np.mean((m.predict(Xs[k:]) - ys[k:]) ** 2):.4f}   "
          f"distance of the training inputs to the untouched series {np.abs(m.written_data_ - Xs[:k]).mean():.3f}")
