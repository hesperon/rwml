"""Window LSTM and three read-write methods built on it: TrimWrite, RollbackWrite and PatienceWrite.

The window LSTM reads the last ``window`` values of a standardised series, minus their median, and forecasts the next
value (plus the same median). The read-write methods let this model write its own data:

    TrimWrite      during training. At epoch ``at`` the model reads its own in-sample residuals; every target whose
                   robust z score is above ``k`` gets loss weight zero from then on (the model writes the weights of
                   its training data).
    RollbackWrite  at forecast time. When an incoming value is far from the model's forecast, the model writes its
                   forecast in place of the value it reads next; after ``rollback`` consecutive writes it rolls the
                   writes back and accepts the values. The model keeps the writes only if they lower its error on the
                   validation part (the gate).
    PatienceWrite  at forecast time, with a patience learned from the model's own history: how long its past
                   departures from the forecast lasted before the series came back. A new departure is overwritten for
                   that long; if the series comes back the writes are kept, if not they are rolled back.

All three read and write only data the model has seen: the forecast-time writers start at the end of the training
part, and every forecast is made from the series as written at that moment.
"""
import numpy as np
import torch
from torch import nn

from rwml.data import check_finite
from rwml.rw_lstm import LSTMForecaster


def _robust(s, floor=0.0):
    """Median and robust standard deviation (1.4826 MAD) of s, never below ``floor``. Without a floor, a model that
    fits most of a noise-free series exactly has a spread near zero, and almost every residual looks far."""
    med = float(np.median(s))
    return med, max(float(np.median(np.abs(s - med)) * 1.4826), float(floor)) + 1e-9


def trimmed_error(pred, obs, keep=0.9):
    """Mean of the ``keep`` share of smallest absolute errors."""
    e = np.sort(np.abs(np.asarray(pred) - np.asarray(obs)))
    return float(np.mean(e[: max(1, int(keep * len(e)))]))


class WindowLSTM:
    """Plain window LSTM: ``window`` values minus their median in, the next value out. Shuffled batches.

    ``fit(series)`` trains on every (window -> next value) pair of the series. ``forecast(series, start)`` returns
    the one-step forecasts of ``series[start:]``, each made from the ``window`` values before it.
    """

    def __init__(self, window=12, hidden_size=32, lr=3e-3, epochs=20, batch_size=1, loss="mse", dropout=0.2,
                 shuffle=True, seed=0):
        if loss not in ("mse", "huber"):
            raise ValueError(f"loss must be 'mse' or 'huber', got {loss!r}")
        self.window, self.hidden_size, self.lr, self.epochs = window, hidden_size, lr, epochs
        self.batch_size, self.loss, self.dropout, self.shuffle, self.seed = batch_size, loss, dropout, shuffle, seed

    # -- model
    def _fwd(self, w):
        m = w.median(dim=-1, keepdim=True).values
        return self.model((w - m).unsqueeze(-1))[:, 0] + m[:, 0]

    @torch.no_grad()
    def _forecasts(self, s, a, b):
        """Forecasts of s[a:b] from the windows of s (s: 1-D numpy array)."""
        self.model.eval()
        st = torch.tensor(np.asarray(s), dtype=torch.float32)
        idx = torch.arange(a, b)[:, None] + torch.arange(-self.window, 0)[None]
        return self._fwd(st[idx]).numpy().astype(float)

    def _one(self, win):
        return float(self._forecasts(np.r_[win, 0.0], self.window, self.window + 1)[0])

    def _hook(self, epoch, x, w):
        """Called before each epoch with the training series x (tensor) and the per-target loss weights w."""

    def _train(self, series):
        torch.manual_seed(self.seed)
        x = torch.tensor(series, dtype=torch.float32)
        n, W = len(x), self.window
        self.model = LSTMForecaster(1, self.hidden_size, 1, 1, self.dropout)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.98), eps=1e-9)
        lossf = nn.functional.huber_loss if self.loss == "huber" else nn.functional.mse_loss
        w = torch.ones(n)
        rng = np.random.default_rng(self.seed)
        targets = np.arange(W, n)
        idx_all = torch.arange(-W, 0)[None]
        for epoch in range(self.epochs):
            self._hook(epoch, x, w)
            self.model.train()
            order = rng.permutation(targets) if self.shuffle else targets
            order = order[w.numpy()[order] > 0]
            for b in range(0, len(order), self.batch_size):
                t = torch.tensor(order[b:b + self.batch_size])
                loss = (w[t] * lossf(self._fwd(x[t[:, None] + idx_all]), x[t], reduction="none")).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.model.eval()

    def fit(self, series):
        """Trains on a standardised 1-D series (longer than ``window``) and returns self. The array is not modified."""
        series = check_finite("series", series)
        if series.ndim != 1 or len(series) <= self.window + 1:
            raise ValueError(f"series must be 1-D and longer than window + 1 = {self.window + 1}, got {series.shape}")
        self.n_train_ = len(series)
        self._train(series)
        return self

    def forecast(self, series, start=None):
        """One-step forecasts of series[start:] (start >= window, default window), from the observed values."""
        if not hasattr(self, "model"):
            raise RuntimeError(f"this {type(self).__name__} is not fitted yet: call fit before forecast")
        series = check_finite("series", series)
        start = self.window if start is None else start
        if start < self.window:
            raise ValueError(f"start must be at least window = {self.window}")
        return self._forecasts(series, start, len(series))


class TrimWrite(WindowLSTM):
    """Window LSTM that writes the loss weights of its own training data.

    At epoch ``at`` the model forecasts its training series in-sample; targets whose residual has a robust z score
    (median and 1.4826 MAD of the residuals, at least ``min_spread`` times the standard deviation of the series) above
    ``k`` in absolute value get loss weight zero for the rest of training. The values themselves are not changed.
    After ``fit``: ``trimmed_`` (bool, one per value of the series).
    """

    def __init__(self, k=3.5, at=10, min_spread=0.05, **kwargs):
        super().__init__(**kwargs)
        if at >= self.epochs:
            raise ValueError(f"at ({at}) must be smaller than epochs ({self.epochs})")
        self.k, self.at, self.min_spread = k, at, min_spread

    def _hook(self, epoch, x, w):
        if epoch != self.at:
            return
        s = x.numpy().astype(float)
        res = s[self.window:] - self._forecasts(s, self.window, len(s))
        med, sd = _robust(res, self.min_spread * s.std())
        hit = np.flatnonzero(np.abs(res - med) > self.k * sd) + self.window
        w[torch.tensor(hit, dtype=torch.long)] = 0.0
        self.trimmed_[hit] = True

    def fit(self, series):
        self.trimmed_ = np.zeros(len(np.asarray(series)), bool)
        return super().fit(series)


class _LiveWriter(WindowLSTM):
    """Shared part of the forecast-time writers: train on series[:-n_val], learn the threshold on the last n_val
    values, then write live (each forecast from the series as written at that time)."""

    def __init__(self, k=3.5, min_spread=0.05, **kwargs):
        super().__init__(**kwargs)
        self.k, self.min_spread = k, min_spread

    def fit(self, series, n_val):
        """Trains on series[:-n_val]; the last ``n_val`` values (observed, never trained on) set the threshold:
        median + k robust standard deviations of the model's absolute residuals there (the robust standard deviation
        is at least ``min_spread`` times the standard deviation of the training part)."""
        series = check_finite("series", series)
        if not 0 < n_val < len(series) - self.window - 1:
            raise ValueError("n_val must leave more than window + 1 values for training")
        super().fit(series[:-n_val])
        self.series_ = series.copy()
        T0 = self.n_train_
        res = np.abs(series[T0:] - self._forecasts(series, T0, len(series)))
        med, sd = _robust(res, self.min_spread * series[:T0].std())
        self.threshold_ = med + self.k * sd
        self._calibrate(series)
        return self

    def _calibrate(self, series):
        pass

    def _live(self, series, L, retro):
        """Live writing from the end of the training part. A value whose residual exceeds the threshold opens an
        episode at t0; a shadow path replaces every value since t0 by its forecast. The first L values are written
        into the series; at t0 + L the writes are rolled back (the change is accepted). If the series returns
        (residual against the shadow forecast below the threshold) before that, the episode ends and, if retro, the
        values t0..t-1 keep the shadow path. Returns (written series, live forecasts from the end of training) and
        sets ``episodes_`` (the start time t0 of every episode; rolled-back writes leave no trace in the written series
        but the forecasts made during them read written values)."""
        W, T0, thr = self.window, self.n_train_, self.threshold_
        full = np.asarray(series, dtype=float).copy()
        obs = full.copy()
        live = np.empty(len(full) - T0)
        inside, t0, sh = False, 0, None
        self.episodes_ = []
        for t in range(T0, len(full)):
            f = self._one(full[t - W:t])
            live[t - T0] = f
            if not inside:
                if abs(obs[t] - f) <= thr:
                    continue
                inside, t0, sh = True, t, full.copy()
                self.episodes_.append(t)
            fs = f if t == t0 else self._one(sh[t - W:t])
            if t > t0 and abs(obs[t] - fs) <= thr:
                if retro:
                    full[t0:t] = sh[t0:t]
                inside = False
                continue
            sh[t] = fs
            if t - t0 < L:
                full[t] = fs
            elif t - t0 == L:
                full[t0:t] = obs[t0:t]
            if t - t0 >= L:
                inside = False
        return full, live

    def _run(self, series):
        if self.L_:
            return self._live(series, self.L_, self.retro_)
        self.episodes_ = []  # the model does not write (gate closed, or patience 0)
        return np.asarray(series, float).copy(), self._forecasts(series, self.n_train_, len(series))

    def forecast(self, series, start=None):
        """Live one-step forecasts of series[start:] (start >= the end of the training part, default that end).
        ``series`` must begin with the series passed to fit (it may run on beyond it). Writing starts at the end of
        the training part; ``written_series_`` holds the series as the model wrote it."""
        if not hasattr(self, "model"):
            raise RuntimeError(f"this {type(self).__name__} is not fitted yet: call fit before forecast")
        series = check_finite("series", series)
        start = self.n_train_ if start is None else start
        if start < self.n_train_:
            raise ValueError(f"start must be at least the end of the training part ({self.n_train_})")
        self.written_series_, live = self._run(series)
        return live[start - self.n_train_:]


class RollbackWrite(_LiveWriter):
    """Forecast-time writer with rollback and a validation gate.

    A value farther from the forecast than the threshold is replaced, in the series the model reads, by the
    forecast; after ``rollback`` consecutive writes they are rolled back and the values accepted. ``gate``: the
    writes are used only if, on the validation part, the live forecasts have a lower trimmed error (mean of the 90%
    smallest absolute errors) than the forecasts without writing. After ``fit``: ``threshold_``, ``gate_open_``.
    """

    def __init__(self, k=3.5, rollback=2, gate=True, **kwargs):
        super().__init__(k=k, **kwargs)
        self.rollback, self.gate = rollback, gate

    def _calibrate(self, series):
        self.L_, self.retro_ = self.rollback, False
        if self.gate:
            T0 = self.n_train_
            _, live = self._live(series, self.rollback, False)
            base = self._forecasts(series, T0, len(series))
            self.gate_open_ = trimmed_error(live, series[T0:]) < trimmed_error(base, series[T0:])
        else:
            self.gate_open_ = True
        if not self.gate_open_:
            self.L_ = 0


class PatienceWrite(_LiveWriter):
    """Forecast-time writer whose patience is learned from the model's own history.

    Over the training and validation parts the model replays every departure (residual above the threshold) along
    a shadow path of its own forecasts and records how many steps passed before the series came back (at most
    ``cap``). If at least ``min_returned`` of the departures came back, the patience is the ``q`` quantile of their
    return times (at most ``max_patience``); a new departure is then overwritten with the forecasts for up to that
    many steps, kept if the series comes back and rolled back if not. Otherwise the model does not write.
    After ``fit``: ``threshold_``, ``patience_`` (0 = no writing), ``return_times_``, ``n_not_returned_``.
    """

    def __init__(self, k=3.5, q=0.9, max_patience=16, min_returned=0.5, cap=24, **kwargs):
        super().__init__(k=k, **kwargs)
        self.q, self.max_patience, self.min_returned, self.cap = q, max_patience, min_returned, cap

    def _calibrate(self, series):
        W, thr, v = self.window, self.threshold_, np.asarray(series, float)
        f_all = self._forecasts(v, W, len(v))
        ret, cens, t = [], 0, W
        while t < len(v):
            if abs(v[t] - f_all[t - W]) <= thr:
                t += 1
                continue
            sh, t0 = v.copy(), t
            sh[t0] = f_all[t0 - W]
            u, end = t0 + 1, min(len(v), t0 + self.cap)
            while u < end:
                fs = self._one(sh[u - W:u])
                if abs(v[u] - fs) <= thr:
                    break
                sh[u] = fs
                u += 1
            if u < end:
                ret.append(u - t0)
            else:
                cens += 1
            t = u + 1
        self.return_times_, self.n_not_returned_ = ret, cens
        ok = ret and len(ret) >= self.min_returned * (len(ret) + cens)
        self.patience_ = int(min(self.max_patience, max(1, np.ceil(np.quantile(ret, self.q))))) if ok else 0
        self.L_, self.retro_ = self.patience_, True
