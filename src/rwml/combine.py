"""Averages of one-step forecasts: the recipe confirmed with RWLSTM() and ARIMA.

On 300 building electricity meters never used in design (Building Data Genome 2, raw readings with faults left in),
the equal-weight average of RWLSTM()'s and auto-ARIMA's one-step forecasts had 3.99% lower error than ARIMA (95% CI
[2.03%, 5.87%]; 3.18% without 4 meters whose error scale is 0), while the same average built with the LSTM without
writing did not beat ARIMA (docs/protocol/bdg2_confirm.md). On 709 largely clean M4 and FRED-MD series the average only
tied ARIMA. Use it on fault-rich data, and check it against ARIMA on data held out from training.
"""
import numpy as np


def combine(*forecasts, weights=None):
    """The (weighted) average of aligned forecasts of the same values, e.g. ``combine(rwlstm_forecast,
    arima_forecast)``.

    Each argument is an array of the same shape. ``weights``: one non-negative weight per forecast (default: equal);
    they are normalised to sum to 1. The inputs are not modified."""
    if len(forecasts) < 2:
        raise ValueError("give at least two forecasts to combine")
    F = [np.asarray(f, float) for f in forecasts]
    if any(f.shape != F[0].shape for f in F):
        raise ValueError(f"forecasts must have the same shape, got {[f.shape for f in F]}")
    if not all(np.isfinite(f).all() for f in F):
        raise ValueError("forecasts must be finite")
    w = np.ones(len(F)) if weights is None else np.asarray(weights, float)
    if w.shape != (len(F),) or (w < 0).any() or not w.sum() > 0:
        raise ValueError("weights: one non-negative weight per forecast, not all zero")
    w = w / w.sum()
    return sum(wi * f for wi, f in zip(w, F))
