"""The statistical baselines of the confirmations, copied verbatim (scripts/build_reproduce.py) from
scripts/baselines.py. ETS and Theta need statsmodels, ARIMA pmdarima."""
import numpy as np


def naive(z, Tt, m):
    return z[Tt - 1:-1].copy(), {}


def snaive(z, Tt, m):
    t = np.arange(Tt, len(z))
    return z[t - m].copy(), {"m": m}


def ets(z, Tt, m):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    y = z[:Tt]
    specs = [(tr, dp, se) for tr, dp in ((None, False), ("add", False), ("add", True))
             for se in ((None, "add") if m > 1 and Tt >= 2 * m else (None,))]
    best = None
    for tr, dp, se in specs:
        kw = dict(error="add", trend=tr, damped_trend=dp, seasonal=se, seasonal_periods=m if se else None)
        try:
            res = ETSModel(y, **kw).fit(disp=False, maxiter=2000)
        except Exception as e:  # a spec that does not fit is skipped and recorded
            print("ets spec failed", kw, repr(e)[:120], flush=True)
            continue
        if np.isfinite(res.aicc) and (best is None or res.aicc < best[0]):
            best = (res.aicc, kw, res)
    _, kw, res = best
    full = ETSModel(z, **kw).smooth(res.params)
    f = np.asarray(full.fittedvalues)[Tt:]
    check = float(np.max(np.abs(np.asarray(full.fittedvalues)[:Tt] - np.asarray(res.fittedvalues))))
    name = f"ETS(A,{'Ad' if kw['damped_trend'] else ('A' if kw['trend'] else 'N')},{'A' if kw['seasonal'] else 'N'})"
    return f, dict(model=name, aicc=float(res.aicc), params=[float(p) for p in res.params], train_fit_check=check)


def _seasonal_test(y, m):
    """lag-m autocorrelation significant at 90% (the test of the M4 Theta and Comb benchmarks)"""
    from statsmodels.tsa.stattools import acf
    r = acf(y, nlags=m, fft=False)
    lim = 1.645 * np.sqrt((1 + 2 * np.sum(r[1:m] ** 2)) / len(y))
    return abs(r[m]) > lim


def theta(z, Tt, m):
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing
    y, n = z[:Tt], len(z)
    seas = np.zeros(n)
    seasonal = bool(m > 1 and Tt >= 2 * m and _seasonal_test(y, m))
    if seasonal:
        from statsmodels.tsa.seasonal import seasonal_decompose
        idx = np.asarray(seasonal_decompose(y, model="additive", period=m).seasonal)[:m]
        seas = idx[np.arange(n) % m]
    x = z - seas
    b0 = float(np.polyfit(np.arange(Tt), x[:Tt], 1)[0])
    fit = SimpleExpSmoothing(x[:Tt], initialization_method="estimated").fit()
    a, level = float(fit.params["smoothing_level"]), float(fit.params["initial_level"])
    a = min(max(a, 1e-6), 1.0)
    f = np.empty(n)
    for t in range(n):  # f[t]: forecast of x[t] from x[:t]; level after t observations
        T = t
        drift = b0 / 2 * (1 - (1 - a) ** T) / a if T > 0 else 0.0
        f[t] = level + drift
        level = a * x[t] + (1 - a) * level
    f = f + seas
    return f[Tt:], dict(alpha=a, initial_level=float(fit.params["initial_level"]), b0=b0, seasonal=seasonal)


def arima(z, Tt, m):
    import pmdarima as pm
    y = z[:Tt]
    mod = pm.auto_arima(y, seasonal=m > 1, m=m if m > 1 else 1, stepwise=True, suppress_warnings=True,
                        error_action="ignore", information_criterion="aic")
    res = mod.arima_res_
    full = res.apply(z)
    f = np.asarray(full.fittedvalues)[Tt:]
    return f, dict(order=list(mod.order), seasonal_order=list(mod.seasonal_order), with_intercept=bool(mod.with_intercept),
                   aic=float(mod.aic()))


FIT = dict(naive=naive, snaive=snaive, ets=ets, theta=theta, arima=arima)
