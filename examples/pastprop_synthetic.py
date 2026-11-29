"""PastProp-RNN on a noisy sine. Prints the plain LSTM against the three PastProp variants, and how far each
model moved its training series."""
import numpy as np

from rwml import PastPropLSTM

r = np.random.default_rng(0)
n, split = 600, 480
clean = np.sin(2 * np.pi * np.arange(n) / 24)
series = clean + 0.05 * r.standard_normal(n)
train = series[:split] + 0.3 * r.standard_normal(split)  # the training values are noisier than the test values

settings = dict(window=12, hidden_size=32, lr=3e-3, epochs=40, batch_size=8, data_lr=0.05, wait=10, keep=0.2)
for name, kw in (("plain LSTM", dict(variant="epoch", data_lr=0.0)), ("Epoch-wise", dict(variant="epoch")),
                 ("Instance-wise", dict(variant="instance")), ("Selective", dict(variant="selective"))):
    m = PastPropLSTM(**{**settings, **kw}).fit(train)
    history = np.r_[train, series[split:]]
    f = m.forecast(history, split)
    print(f"{name:14s} test MSE {np.mean((f - series[split:]) ** 2):.4f}   "
          f"mean change of the training series {np.abs(m.corrected_series_ - train).mean():.4f}")
