"""State estimators for Corrector LSTM.

A state estimator is any callable that takes the LSTM states recorded in the detection epoch, H with shape
(n time steps, d units), and returns the states the model was expected to produce, H' with the same shape.
Corrector LSTM flags the time steps where H and H' are far apart, and moves their inputs until the states agree.

Built-in estimators: "kernel" (Kernel Corrector LSTM, the default), "sarima" (Corrector LSTM) and "median" (beta).
Anything else, for example an ARIMA or exponential smoothing of the states, can be passed as a callable.
"""
import numpy as np


def sarima(H, order=(1, 0, 1), seasonal_order=(2, 1, 2), period=None):
    """Corrector LSTM (Baghoussi et al. 2024): the states are joined into one signal (time step after time step) and a
    seasonal ARIMA with period ``period`` (None: d, the number of units, as the paper says) is fitted to it; H' are its
    in-sample one-step predictions. The reference code uses period 12 whatever d is. Needs statsmodels."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    signal = np.asarray(H).ravel()
    m = H.shape[1] if period is None else period
    fit = SARIMAX(signal, order=order, seasonal_order=(*seasonal_order, m), enforce_stationarity=True,
                  initialization="approximate_diffuse", enforce_invertibility=False).fit(disp=False)
    return np.asarray(fit.predict(start=0, end=len(signal) - 1)).reshape(H.shape)


def auto_sarima_order(H, period=None):
    """Orders for ``sarima`` chosen by pmdarima's auto_arima on the joined states, with the search settings of the
    reference notebook (its use_auto_arima path): max_p=3, max_q=3, start_P=0, d=0, D=1, seasonal period ``period``
    (None: d, the number of units, as the paper says). Returns dict(order=..., seasonal_order=...). Needs pmdarima."""
    import pmdarima as pm
    m = H.shape[1] if period is None else period
    fit = pm.auto_arima(np.asarray(H, dtype=float).ravel(), max_p=3, max_q=3, m=m, start_P=0, d=0, D=1,
                        seasonal=True, suppress_warnings=True, error_action="ignore")
    return {"order": tuple(int(v) for v in fit.order), "seasonal_order": tuple(int(v) for v in fit.seasonal_order[:3])}


def _window(i, n, window):
    """Indices j in [i - window/2, i + window/2] inside the series, without i."""
    j = np.arange(max(0, i - window // 2), min(n, i + window // 2 + 1))
    return j[j != i]


def kernel(H, window=4, sigma=0.3):
    """Kernel Corrector LSTM (Tuna et al. 2024), eq. (2): h'_i is the weighted mean of the states h_j in a window of
    ``window`` time steps centred on i, without i itself, with Gaussian weights
        K(h_i, h_j) = exp(-||h_i - h_j||^2 / (2 sigma^2)).
    Eq. (3) of the paper prints the exponent without the minus sign; the negative exponent is used here (a Gaussian
    kernel; with a positive exponent the most distant states would get the largest weights)."""
    H = np.asarray(H, dtype=float)
    out = np.empty_like(H)
    for i in range(len(H)):
        j = _window(i, len(H), window)
        w = np.exp(-((H[j] - H[i]) ** 2).sum(1) / (2 * sigma ** 2))
        out[i] = w @ H[j] / w.sum() if w.sum() > 0 else H[j].mean(0)
    return out


def median(H, window=4):
    """Beta, not from a paper: rolling median of each unit over a window of ``window`` time steps centred
    on i, without i itself."""
    H = np.asarray(H, dtype=float)
    return np.stack([np.median(H[_window(i, len(H), window)], 0) for i in range(len(H))])


def kernel_excluding(H, flagged, half=2, sigma=0.3):
    """Kernel smoothing as in ``kernel``, but from the ``half`` nearest unflagged time steps on each side of i (never i
    itself, never a flagged step), so that a flagged state does not pull the expected states of its neighbours.
    Used by CorrectorLSTM's default estimator: kernel on all steps, flag, then this estimate and flag again."""
    H, ok = np.asarray(H, dtype=float), ~np.asarray(flagged, bool)
    n, out = len(H), np.empty_like(np.asarray(H, dtype=float))
    for i in range(n):
        left = [j for j in range(i - 1, -1, -1) if ok[j]][:half]
        right = [j for j in range(i + 1, n) if ok[j]][:half]
        j = np.array(left + right, int)
        w = np.exp(-((H[j] - H[i]) ** 2).sum(1) / (2 * sigma ** 2))
        out[i] = w @ H[j] / w.sum() if w.sum() > 1e-12 else H[j].mean(0)
    return out


ESTIMATORS = {"sarima": sarima, "kernel": kernel, "median": median}

# (delta_detect, delta_correct). sarima and kernel: from the papers. median: the sarima values, not tuned.
DEFAULT_THRESHOLDS = {"sarima": (0.6, 0.2), "kernel": (0.6, 0.5), "median": (0.6, 0.2)}

# What happens to an input whose correction search reaches the maximum number of iterations.
# sarima: the reference code of Corrector LSTM trains on the last value tried. kernel: the Kernel Corrector LSTM paper
# restores the original value.
DEFAULT_ON_MAX_ITER = {"sarima": "keep_last", "kernel": "restore", "median": "keep_last"}
