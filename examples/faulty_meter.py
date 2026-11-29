"""Getting started with rwml 1.0: forecasting a meter whose training data has faults (docs/tutorial.md).

    python examples/faulty_meter.py            # the confirmed settings: about 6 minutes on a laptop CPU
    python examples/faulty_meter.py --quick    # a fast first look (under 2 minutes): 30 epochs and a
                                               # fixed-order seasonal ARIMA; NOT the confirmed settings

A synthetic hourly electricity meter (a daily cycle, quiet weekends, noise) with the faults real meters have: a
two-day outage that reads zero, and a few spikes. RWLSTM() (read="residual", write="weight") gives the training targets it
cannot explain loss weight 0; its twin is the same model with nothing trimmed. Then the average of its forecasts and
ARIMA's, the recipe of the BDG2 confirmation.
"""
import sys
import time

import numpy as np

from rwml import RWLSTM, combine, standardize

QUICK = "--quick" in sys.argv
# --quick: 30 epochs with the schedule scaled (lr step 12, trim at epoch 8); the confirmed settings are the defaults
FAST = dict(epochs=30, lr_step=12, write_epoch=8) if QUICK else {}
t0 = time.time()
# ---------------------------------------------------------------------------------------------- 1. the meter
rng = np.random.default_rng(1)
hours = np.arange(500)
day = (hours // 24) % 7
load = 40 + 25 * np.clip(np.sin(2 * np.pi * (hours % 24 - 6) / 24), 0, None)  # daytime peak
load = np.where(day >= 5, 0.5 * load, load) + rng.normal(0, 2, hours.size)      # quiet weekends, noise
meter = load.copy()
meter[150:198] = 0.0                    # a two-day outage: the meter reads zero
meter[[60, 230, 300]] += [60, -35, 55]  # spikes
n_train = 400                           # train on the first 400 hours, forecast the last 100 one step ahead

series, mu, sd = standardize(meter, n_fit=n_train)  # z-score with the training part only

# ---------------------------------------------------------------------------------------------- 2. fit
trim = RWLSTM(season=24, seed=0, **FAST).fit(series[:n_train])                         # = RWLSTM(read="residual")
twin = RWLSTM(season=24, seed=0, threshold=float("inf"), **FAST).fit(series[:n_train])  # nothing trimmed


def forecast(model):
    # element t of predict(x) is the forecast of the value after x[t]
    return model.predict(series[n_train - 1:-1]) * sd + mu


def mae(f):
    return float(np.mean(np.abs(f - meter[n_train:])))


f_trim, f_twin = forecast(trim), forecast(twin)
print(f"targets trimmed: {len(trim.written_)} of {n_train - 24}")
print(f"test MAE, twin (nothing trimmed): {mae(f_twin):.2f} kWh")
print(f"test MAE, RWLSTM():               {mae(f_trim):.2f} kWh  ({100 * (1 - mae(f_trim) / mae(f_twin)):.1f}% lower)")

# ---------------------------------------------------------------------------------------------- 3. average with ARIMA
try:
    if QUICK:  # a fixed-order seasonal ARIMA (seconds)
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        res = SARIMAX(meter[:n_train], order=(1, 0, 1), seasonal_order=(1, 1, 0, 24)).fit(disp=False)
    else:  # auto-ARIMA, as in the confirmations (about a minute)
        import pmdarima as pm
        res = pm.auto_arima(meter[:n_train], seasonal=True, m=24, max_p=2, max_q=2, max_P=1, max_Q=1, stepwise=True,
                            suppress_warnings=True, error_action="ignore").arima_res_
    f_arima = np.asarray(res.apply(meter).fittedvalues)[n_train:]  # one-step forecasts with the training parameters
    f_avg = combine(f_trim, f_arima)  # the average with ARIMA (rwml.combine)
    print(f"test MAE, ARIMA:                  {mae(f_arima):.2f} kWh")
    print(f"test MAE, RWLSTM() + ARIMA (avg): {mae(f_avg):.2f} kWh")
except ImportError:
    f_arima = f_avg = None
    print("for the ARIMA average: pip install statsmodels pmdarima")

# ---------------------------------------------------------------------------------------------- 4. plot
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6))
    a.plot(hours[:n_train], meter[:n_train], color="#444", lw=0.8, label="training data (with faults)")
    a.scatter(trim.written_, meter[trim.written_], color="#d62728", s=14, zorder=3,
              label="targets RWLSTM() gave loss weight 0")
    a.set_ylabel("kWh")
    a.legend(fontsize=8, loc="upper right")
    x = hours[n_train:]
    b.plot(x, meter[n_train:], color="#444", lw=1, label="actual")
    b.plot(x, f_twin, color="#999", lw=1, label=f"twin, MAE {mae(f_twin):.2f}")
    b.plot(x, f_trim, color="#2a6fdb", lw=1.2, label=f"RWLSTM(), MAE {mae(f_trim):.2f}")
    if f_avg is not None:
        b.plot(x, f_avg, color="#e08a1e", lw=1, ls="--", label=f"average of RWLSTM() and ARIMA, MAE {mae(f_avg):.2f}")
    b.set_ylabel("kWh")
    b.set_xlabel("hour")
    b.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig("faulty_meter.png", dpi=110)
    print("plot: faulty_meter.png")
except ImportError:
    pass
print(f"done in {time.time() - t0:.0f} s")
