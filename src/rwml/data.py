"""Windowing, scaling and input checks for univariate series."""
import numpy as np


def check_finite(name, a):
    """Array of floats without NaN or infinite values, or a ValueError that names the argument."""
    a = np.asarray(a.detach().cpu() if hasattr(a, "detach") else a, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def make_windows(series, window, horizon=1):
    """1-D series -> X (n, window), y (n, horizon): each row of y holds the values that follow the row of X."""
    series = np.asarray(series, dtype=float)
    if series.ndim != 1:
        raise ValueError(f"series must be 1-D, got shape {series.shape}")
    if len(series) < window + horizon:
        raise ValueError(f"series has {len(series)} values, fewer than window + horizon = {window + horizon}")
    v = np.lib.stride_tricks.sliding_window_view(series, window + horizon)
    return v[:, :window].copy(), v[:, window:].copy()


def standardize(series, n_fit=None):
    """Z-score with mean and standard deviation of the first ``n_fit`` values (all values if None).
    Returns (scaled series, mean, standard deviation)."""
    series = np.asarray(series, dtype=float)
    mu, sd = series[:n_fit].mean(), series[:n_fit].std()
    if not sd > 0:
        raise ValueError("the values used for fitting are constant (standard deviation 0): cannot standardize")
    return (series - mu) / sd, mu, sd
