"""PastProp-RNN: the LSTM corrects its past (its training series) with the gradient of its own error.

Baptista, Baghoussi, Soares, Mendes-Moreira, Arantes. "Pastprop-RNN: improved predictions of the future by
correcting the past". MiLeTS '20, 6th KDD Workshop on Mining and Learning from Time Series (2020); extended version
arXiv:2106.13881 (2021).

During training the gradient of the loss is taken with respect to the input samples as well as the weights. The
delta of an input value is ``-data_lr`` times that gradient; a time point that appears in several input windows gets
the average of its deltas. Three variants:

    "epoch"      (Epoch-wise, "Regular" in the workshop version) the deltas of an epoch are collected and added to
                 the series right before the next epoch, so the first epoch equals plain training.
    "instance"   (Instance-wise, "Progressive") the deltas are added as soon as they are computed, divided by the
                 window length (the number of windows a time point appears in), so every batch reads the series as
                 it has been written so far.
    "selective"  Epoch-wise, plus: no correction in the first ``wait`` epochs; the deltas are ranked by the mean
                 absolute delta of the time point and its ``neighbours`` previous and next points, and only the top
                 ``keep`` share is applied.

The series is corrected, so the targets (later values of the same series) follow the corrected values.
Not stated in the papers and chosen here: the optimiser (Adam), the overlap division of the Instance-wise variant,
and the Selective settings ``keep``, ``neighbours`` and ``wait`` (the papers name them without values).
"""
import numpy as np
import torch
from torch import nn

from rwml.data import check_finite
from rwml.rw_lstm import LSTMForecaster

VARIANTS = ("epoch", "instance", "selective")


class PastPropLSTM:
    """PastProp-RNN forecaster for a standardised (or [0, 1]-scaled) 1-D series.

    ``fit(series)`` trains on every (window -> next value) pair; after it, ``corrected_series_`` is the training
    series as the model wrote it. ``forecast(series, start)`` returns one-step forecasts of series[start:] from the
    observed values. ``data_lr=0`` gives a plain LSTM with the same training.
    """

    def __init__(self, variant="instance", window=5, hidden_size=200, lr=1e-3, epochs=50, batch_size=1, data_lr=1.0,
                 wait=10, keep=0.1, neighbours=2, dropout=0.0, seed=0):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant, self.window, self.hidden_size, self.lr, self.epochs = variant, window, hidden_size, lr, epochs
        self.batch_size, self.data_lr, self.wait, self.keep = batch_size, data_lr, wait, keep
        self.neighbours, self.dropout, self.seed = neighbours, dropout, seed

    def _select(self, delta):
        a = np.abs(delta)
        if self.neighbours:
            k = 2 * self.neighbours + 1
            a = np.convolve(np.pad(a, self.neighbours, mode="edge"), np.ones(k) / k, mode="valid")
        n_keep = int(np.ceil(self.keep * len(a)))
        out = np.zeros_like(delta)
        top = np.argsort(-a, kind="stable")[:n_keep]
        out[top] = delta[top]
        return out

    def fit(self, series):
        """Trains on a 1-D series longer than window + 1; returns self. The array is not modified."""
        torch.manual_seed(self.seed)
        series = check_finite("series", series)
        if series.ndim != 1 or len(series) <= self.window + 1:
            raise ValueError(f"series must be 1-D and longer than window + 1 = {self.window + 1}, got {series.shape}")
        s = torch.tensor(series, dtype=torch.float32)
        W, n = self.window, len(series)
        self.model = LSTMForecaster(1, self.hidden_size, 1, 1, self.dropout)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        starts = np.arange(n - W)                         # window i reads s[i:i+W], target s[i+W]
        cover = np.zeros(n)  # number of input windows each time point appears in
        np.add.at(cover, starts[:, None] + np.arange(W), 1)
        cover = torch.tensor(np.maximum(cover, 1), dtype=torch.float32)
        offs = torch.arange(W)[None]
        for epoch in range(self.epochs):
            acc = torch.zeros(n)
            write = self.data_lr > 0 and (self.variant != "selective" or epoch >= self.wait)
            self.model.train()
            for b in range(0, len(starts), self.batch_size):
                i = torch.tensor(starts[b:b + self.batch_size])  # in time order, as the papers describe
                pos = i[:, None] + offs
                x = s[pos].clone().requires_grad_(write)
                loss = nn.functional.mse_loss(self.model(x.unsqueeze(-1)), s[i + W].view(-1, 1))
                opt.zero_grad()
                loss.backward()
                opt.step()
                if write:
                    d = (-self.data_lr * x.grad * len(i)).detach()  # per-sample gradient of the sample's own loss
                    if self.variant == "instance":
                        s.index_put_((pos.reshape(-1),), (d / W).reshape(-1), accumulate=True)
                    else:
                        acc.index_put_((pos.reshape(-1),), d.reshape(-1), accumulate=True)
            if write and self.variant != "instance":
                delta = (acc / cover).numpy()
                if self.variant == "selective":
                    delta = self._select(delta)
                s += torch.tensor(delta, dtype=torch.float32)
        self.model.eval()
        self.corrected_series_ = s.numpy().astype(float)
        return self

    @torch.no_grad()
    def forecast(self, series, start=None):
        """One-step forecasts of series[start:] (start >= window, default window), each from the window before it."""
        if not hasattr(self, "model"):
            raise RuntimeError("this PastPropLSTM is not fitted yet: call fit(series) before forecast")
        series = check_finite("series", series)
        start = self.window if start is None else start
        if start < self.window:
            raise ValueError(f"start must be at least window = {self.window}")
        st = torch.tensor(series, dtype=torch.float32)
        idx = torch.arange(start, len(series))[:, None] + torch.arange(-self.window, 0)[None]
        self.model.eval()
        return self.model(st[idx].unsqueeze(-1)).numpy()[:, 0].astype(float)
