"""The window LSTM and its three read-write variants on a sine whose recordings drop out for one to three steps,
in the training part and in the part to be forecast. Prints the error of each against the clean values."""
import numpy as np

from rwml.experimental import PatienceWrite, RollbackWrite, TrimWrite, WindowLSTM

r = np.random.default_rng(0)
n, n_train, n_val = 1000, 600, 200
clean = np.sin(2 * np.pi * np.arange(n) / 12) + 0.1 * r.standard_normal(n)
series = clean.copy()
for t0 in r.choice(np.arange(24, n - 4), 40, replace=False):
    series[t0:t0 + r.integers(1, 4)] -= 3.0  # short dropouts
fit_part, test = series[:n_train + n_val], slice(n_train + n_val, n)

settings = dict(window=12, hidden_size=32, lr=3e-3, epochs=20)
plain = WindowLSTM(**settings).fit(series[:n_train])
trim = TrimWrite(k=3.5, at=10, **settings).fit(series[:n_train])
roll = RollbackWrite(k=3.5, rollback=2, **settings).fit(fit_part, n_val=n_val)
pat = PatienceWrite(k=3.5, **settings).fit(fit_part, n_val=n_val)

for name, f in (("plain", plain.forecast(series, n_train + n_val)), ("TrimWrite", trim.forecast(series, n_train + n_val)),
                ("RollbackWrite", roll.forecast(series, n_train + n_val)), ("PatienceWrite", pat.forecast(series, n_train + n_val))):
    print(f"{name:14s} test MSE against the clean values {np.mean((f - clean[test]) ** 2):.4f}")
print(f"TrimWrite gave zero weight to {trim.trimmed_.mean():.1%} of the targets; "
      f"RollbackWrite gate open: {roll.gate_open_}; PatienceWrite learned a patience of {pat.patience_} steps")
