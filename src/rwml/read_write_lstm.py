"""ReadWriteLSTM: the shared base of the read-write LSTMs of this package.

One LSTM forecaster (the Stage D base of the Corrector LSTM protocol, docs/protocol/corrector_lstm.md addenda 8 to 10)
that reads its own training series while it learns and writes something back. Two options say how:

  ``read``  how the model reads its training data
                "state":    the model's state after each training input, against the state expected from its
                            neighbours (Corrector LSTM)
                "residual": the robust residual of each training target (target minus forecast, weights fixed)
  ``write``     what is written
                "value":    the series value, used from then on as input and target (Corrector LSTM)
                "weight":   the loss weight of the flagged targets, set to 0: their training steps are not taken from
                            then on; no value of the series changes (Trim)

Only the combinations that passed their confirmation protocol can be built (``CONFIRMED``); any other raises a
ValueError that names them. The named entry points are ``CorrectorLSTM()`` (state, value) and
``RWLSTM()`` (residual, weight). Both write once, at ``write_epoch``: no other schedule has passed.
"""
import numpy as np
import torch
from torch import nn

from rwml._published import dtw
from rwml.data import check_finite
from rwml.estimators import ESTIMATORS, kernel_excluding
from rwml.rw_lstm import LSTMForecaster

INPUTS = ("raw", "diff", "revin")
REVIN_EPS = 1e-5
FLOOR = 0.05  # residual detector: the robust sd is at least FLOOR x sd of the training series
BASE = dict(hidden_size=24, lr=0.002982753918930202, dropout=0.2, window=None, season=None, input="diff",
            epochs=100, lr_step=40, seed=0)
STATE = dict(distance="euclidean", estimator="kernel", estimator_params=None, state="cell", correction="gradient",
             bound=3.0, accept_if_loss_decreases=True, correct_every=None)  # settings of read "state" only
CONFIRMED = {
    ("state", "value"): dict(entry="CorrectorLSTM()", write_epoch=75, threshold=3.0,
                             protocol="docs/protocol/corrector_lstm.md, addendum 10"),
    ("residual", "weight"): dict(entry='RWLSTM()', write_epoch=25, threshold=2.5,
                                 protocol="docs/protocol/rw_lstm.md, addenda 6 and 8"),
}


def confirmed_text():
    return "; ".join(f'read="{d}", write="{w}" ({c["entry"]}, {c["protocol"]})' for (d, w), c in CONFIRMED.items())


class ReadWriteLSTM:
    """Read-write LSTM for a standardised 1-D series (see the module docstring).

    ``read`` and ``write``: a confirmed combination (``CONFIRMED``).
    LSTM: ``hidden_size`` (24), ``lr`` (0.002982753918930202, Adam with betas (0.9, 0.98), divided by 10 every
    ``lr_step`` = 40 epochs), ``dropout`` (0.2), ``epochs`` (100), ``seed`` (0), trained with batch 1 in time order;
    ``window`` (None = max(``season``, 4)), ``season`` (None = not seasonal) and ``input`` ("diff", "raw" or "revin")
    as in ``CorrectorLSTM``.
    ``write_epoch``: the read and write run before this epoch (counted from 0); default from the confirmed
    configuration (75 for state/value, 25 for residual/weight).
    ``threshold``: state: flagged when the distance is above median + threshold x 1.4826 x MAD of the distances
    (default 3.0); residual: flagged when |r - median r| > threshold x robust sd of r, the robust sd at least 0.05 x
    sd of the training series (default 2.5).
    The settings ``distance``, ``estimator``, ``estimator_params``, ``state``, ``correction``, ``bound``,
    ``accept_if_loss_decreases`` and ``correct_every`` belong to read "state" (see ``CorrectorLSTM``).

    After ``fit``: ``detected_`` (flagged positions, bool), ``written_`` (positions written: a value for write
    "value", a loss weight set to 0 for write "weight"), ``distances_`` (the distance of every position in the last
    read; for read "residual" |r - median r| at each target), ``threshold_``, ``corrections_`` (one log dict per
    read), ``corrected_series_`` (the training series as written; unchanged for write "weight"), ``loss_weights_``
    (one per training target, the target series[t] for t >= span), ``model`` (the LSTMForecaster).
    The array passed to ``fit`` is never modified.
    """

    def __init__(self, read, write, hidden_size=None, lr=None, dropout=None, window=None, season=None,
                 input=None, epochs=None, lr_step=None, write_epoch=None, threshold=None, distance=None,
                 estimator=None, estimator_params=None, state=None, correction=None, bound="default",
                 accept_if_loss_decreases=None, correct_every=None, seed=None):
        if (read, write) not in CONFIRMED:
            raise ValueError(f"read={read!r} with write={write!r} has not been validated. The confirmed "
                             f"configurations are: {confirmed_text()}")
        given = {k: v for k, v in dict(hidden_size=hidden_size, lr=lr, dropout=dropout, window=window, season=season,
                                       input=input, epochs=epochs, lr_step=lr_step, write_epoch=write_epoch,
                                       threshold=threshold, distance=distance, estimator=estimator,
                                       estimator_params=estimator_params, state=state, correction=correction,
                                       accept_if_loss_decreases=accept_if_loss_decreases,
                                       correct_every=correct_every, seed=seed).items() if v is not None}
        if bound != "default":
            given["bound"] = bound
        if read != "state":
            bad = sorted(k for k in STATE if k in given)
            if bad:
                raise ValueError(f'{bad} are settings of read="state", not of read={read!r}. The '
                                 f"confirmed configurations are: {confirmed_text()}")
        conf = CONFIRMED[read, write]
        self.read, self.write = read, write
        defaults = dict(BASE, **(STATE if read == "state" else {}), write_epoch=conf["write_epoch"],
                        threshold=conf["threshold"])
        for k, v in dict(defaults, **given).items():
            setattr(self, k, v)
        self._defaults = defaults
        if read == "state":
            if self.distance not in ("euclidean", "dtw"):
                raise ValueError(f'distance must be "euclidean" or "dtw", got {self.distance!r}')
            if self.state not in ("cell", "hidden"):
                raise ValueError(f'state must be "cell" or "hidden", got {self.state!r}')
            if self.correction not in ("gradient", "search"):
                raise ValueError(f'correction must be "gradient" or "search", got {self.correction!r}')
            if isinstance(self.estimator, str) and self.estimator not in ESTIMATORS:
                raise ValueError(f"estimator must be one of {sorted(ESTIMATORS)} or a callable, got "
                                 f"{self.estimator!r}")
            if not (callable(self.estimator) or isinstance(self.estimator, str)):
                raise ValueError("estimator must be a name or a callable")
            if self.bound is not None and not self.bound > 0:
                raise ValueError(f"bound must be positive or None, got {self.bound!r}")
            if self.correct_every is not None and (int(self.correct_every) != self.correct_every
                                                   or self.correct_every < 1):
                raise ValueError(f"correct_every must be None or a positive integer, got {self.correct_every!r}")
            self.estimator_params = dict(self.estimator_params or {})
        if not self.threshold >= 0:
            raise ValueError(f"threshold must be >= 0, got {self.threshold!r}")
        if self.input not in INPUTS:
            raise ValueError(f"input must be one of {INPUTS}, got {self.input!r}")
        if self.season is not None and (int(self.season) != self.season or self.season < 1):
            raise ValueError(f"season must be None or a positive integer, got {self.season!r}")
        self._auto_window = self.window is None
        if self._auto_window:
            self.window = max(int(self.season or 1), 4)
        if int(self.window) != self.window or self.window < 1:
            raise ValueError(f"window must be None or a positive integer, got {self.window!r}")
        if not 0 <= self.write_epoch < self.epochs:
            raise ValueError(f"{self._epoch_name} must be in [0, epochs), got {self.write_epoch}")
        self.window = int(self.window)

    _epoch_name = "write_epoch"

    def __repr__(self):
        default = dict(self._defaults, estimator_params={}) if self.read == "state" else self._defaults
        diff = {k: getattr(self, k) for k in default if getattr(self, k) != default[k]
                and not (k == "window" and self._auto_window)}
        return (f"{type(self).__name__}(read={self.read!r}, write={self.write!r}"
                + "".join(f", {k}={v!r}" for k, v in diff.items()) + ")")

    # ------------------------------------------------------------------------------------------------------ fit
    def fit(self, series, on_epoch=None):
        """Trains on a 1-D series (at least window + 2 values, + 3 with input "diff"), reads and writes it on the way,
        returns self.
        ``on_epoch``, if given, is called with the number of finished epochs after every epoch."""
        torch.manual_seed(self.seed)
        series = check_finite("series", series).astype(np.float32)
        k, K = self.window, self._span
        if series.ndim != 1 or len(series) < K + 2:
            raise ValueError(f"series must be 1-D with at least {K + 2} values, got shape {series.shape}")
        s = series.copy()
        n = len(s)
        self._range = (float(s.min()), float(s.max()))
        self.model = LSTMForecaster(1, self.hidden_size, 1, 1, self.dropout)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.98), eps=1e-9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=self.lr_step, gamma=0.1)
        self.detected_, self.distances_, self.corrections_ = np.zeros(n, bool), np.zeros(n), []
        self.threshold_, written = None, set()
        every = self.correct_every if self.read == "state" else None
        epochs = {e for e in range(self.write_epoch, self.epochs, every or self.epochs)}
        X, Y = self._pairs(s)
        keep = np.ones(len(X), bool)  # loss weight 1 or 0 per training target
        self.model.train()
        for epoch in range(self.epochs):
            if epoch in epochs:
                if self.read == "state":
                    self._read_write(s, epoch, written)
                    X, Y = self._pairs(s)
                else:
                    self._trim(s, X, Y, epoch, keep, written)
                self.model.train()
            for i in range(len(X)):
                x, loc, sc = _prep(X[i], self.input, torch)
                loss = nn.functional.mse_loss(loc + sc * self.model(x.view(1, k, 1))[:, 0], Y[i].view(1))
                if not keep[i]:  # weight 0: the forward pass still runs (the same dropout draws), no step
                    continue
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            if on_epoch is not None:
                self.corrected_series_ = s.copy()
                on_epoch(epoch + 1)
                self.model.train()
        self.corrected_series_ = s
        self.loss_weights_ = keep.astype(float)
        self.written_ = np.array(sorted(written), int)
        return self

    @torch.no_grad()
    def _trim(self, s, X, Y, epoch, keep, written):
        """read "residual", write "weight": the targets whose robust residual (weights fixed, eval mode) is above
        the threshold get loss weight 0"""
        self.model.eval()
        x, loc, sc = _prep(X, self.input, torch)
        r = Y.numpy() - (loc + sc * self.model(x.unsqueeze(-1))[:, 0]).numpy()
        med = np.median(r)
        sd = max(1.4826 * np.median(np.abs(r - med)), FLOOR * float(s.std())) + 1e-9
        dev = np.abs(r - med)
        flagged = dev > self.threshold * sd
        pos = np.arange(self._span, len(s))
        keep[flagged] = False
        written.update(pos[flagged].tolist())
        self.distances_[:] = 0
        self.distances_[pos] = dev
        self.detected_[pos[flagged]] = True
        self.threshold_ = float(self.threshold * sd)
        self.corrections_.append(dict(epoch=epoch, residual_t0=int(self._span), residual=r.tolist(),
                                      median=float(med), robust_sd=float(sd), threshold=self.threshold_,
                                      flagged=pos[flagged].tolist()))

    @property
    def _span(self):
        """raw values one input is made of: window, + 1 with input diff"""
        return self.window + (self.input == "diff")

    def _pairs(self, s):
        K = self._span
        t = np.arange(K, len(s))
        return torch.tensor(s[t[:, None] - K + np.arange(K)[None]]), torch.tensor(s[K:])

    # --------------------------------------------------------------------------------------------------- read
    def _numpy_model(self):
        m = self.model
        g = dict(Win=m.linear_in.weight[:, 0], bin=m.linear_in.bias, Wih=m.lstm.weight_ih_l0, Whh=m.lstm.weight_hh_l0,
                 bih=m.lstm.bias_ih_l0, bhh=m.lstm.bias_hh_l0, Wout=m.linear_out.weight[0], bout=m.linear_out.bias)
        return {key: v.detach().double().numpy() for key, v in g.items()}

    @staticmethod
    def _states(P, W):
        """W (B, k) -> cell state c and output h after the last value of each window (eval mode), float64."""
        W = np.asarray(W, float)
        c = h = None
        for j in range(W.shape[1]):
            u = np.maximum(W[:, j, None] * P["Win"] + P["bin"], 0)
            g = u @ P["Wih"].T + P["bih"] + P["bhh"]
            if j:
                g = g + h @ P["Whh"].T
            i, f, gg, o = np.split(g, 4, axis=1)
            si = 1 / (1 + np.exp(-i))
            c = si * np.tanh(gg) if j == 0 else 1 / (1 + np.exp(-f)) * c + si * np.tanh(gg)
            h = 1 / (1 + np.exp(-o)) * np.tanh(c)
        return c, h

    def _state_at(self, P, W):
        c, h = self._states(P, _prep(W, self.input, np)[0])
        return c if self.state == "cell" else h

    def _dist(self, A, B):
        if self.distance == "euclidean":
            return np.linalg.norm(np.asarray(A) - np.asarray(B), axis=-1)
        A, B = np.atleast_2d(A), np.atleast_2d(B)
        return np.array([dtw(a, b) for a, b in zip(A, B)])

    def _flag(self, d):
        med = np.median(d)
        thr = med + self.threshold * 1.4826 * np.median(np.abs(d - med))
        return d > thr, thr, med

    def _expected(self, Hs):
        """expected states, distances, flagged windows, threshold and median distance"""
        p = self.estimator_params
        if self.estimator == "kernel":
            E = _kernel_fast(Hs, p.get("window", 4), p.get("sigma", 0.3))
            d = self._dist(Hs, E)
            flagged = self._flag(d)[0]
            E = kernel_excluding(Hs, flagged, half=p.get("window", 4) // 2, sigma=p.get("sigma", 0.3))
        else:
            est = ESTIMATORS[self.estimator] if isinstance(self.estimator, str) else self.estimator
            E = np.asarray(est(Hs, **p), dtype=float).reshape(Hs.shape)
        d = self._dist(Hs, E)
        flagged, thr, med = self._flag(d)
        return E, d, flagged, thr, med

    # -------------------------------------------------------------------------------------------------- write
    def _read_write(self, s, epoch, written):
        """One read and write of the training series s (float32, changed in place)."""
        self.model.eval()
        K, n = self._span, len(s)
        P = self._numpy_model()
        tpos = np.arange(K - 1, n - 1)  # the value that ends each training input
        W = s[np.arange(K, n)[:, None] - K + np.arange(K)[None]]
        Hs = self._state_at(P, W)
        E, d, flagged, thr, med = self._expected(Hs)
        idx = tpos[flagged]
        self.distances_[:] = 0
        self.distances_[tpos] = d
        self.detected_[idx] = True
        self.threshold_ = float(thr)
        fl = np.zeros(n, bool)
        fl[idx] = True
        bounds = np.array([self._bound(s, t, fl) for t in idx]).reshape(-1, 2)
        if not len(idx):
            new = np.array([])
        elif self.correction == "gradient":
            new = self._gradient(s[idx], E[flagged], bounds, W[flagged])
        else:
            new = np.array([self._search_value(P, float(s[t]), E[i_f], bounds[i], med, W[i_f])
                            for i, (t, i_f) in enumerate(zip(idx, np.flatnonzero(flagged)))])
        log = dict(epoch=epoch, dist_t0=K - 1, dist=d.tolist(), threshold=float(thr), flagged=idx.tolist(),
                   state=Hs[flagged].tolist(), expected=E[flagged].tolist(), lo=bounds[:, 0].tolist(),
                   hi=bounds[:, 1].tolist(), old=[], new=[], loss_old=[], loss_new=[], outcome=[])
        for t, v in zip(idx, new):  # in time order: a step's loss sees the values written before it
            v = float(np.float32(v))
            old = float(s[t])
            l_new, l_old = self._step_loss(P, s, t, v), self._step_loss(P, s, t, old)
            if self.accept_if_loss_decreases and not l_new < l_old:
                out = "rejected"
            elif v != s[t]:
                s[t] = v
                written.add(int(t))
                out = "written"
            else:
                out = "unchanged"
            for key, val in (("old", old), ("new", v), ("loss_old", l_old), ("loss_new", l_new), ("outcome", out)):
                log[key].append(val)
        self.corrections_.append(log)

    def _bound(self, s, t, fl):
        lo_r, hi_r = self._range
        if self.bound is None:
            return -np.inf, np.inf
        j = np.arange(max(0, t - 5), min(len(s), t + 6))
        j = j[(j != t) & ~fl[j]]
        v = s[j].astype(float)
        md = np.median(v)
        rsd = max(1.4826 * np.median(np.abs(v - md)), 0.05)
        return max(md - self.bound * rsd, lo_r), min(md + self.bound * rsd, hi_r)

    def _gradient(self, x0, E, bounds, W):
        """Adam (lr 0.05) on every flagged value at once, 101 evaluations, the value with the smallest distance kept;
        the other values of each window stay as they are."""
        m, k = self.model, self.window
        with torch.no_grad():
            Win, b_in = m.linear_in.weight[:, 0].clone(), m.linear_in.bias.clone()
            Wih, Whh = m.lstm.weight_ih_l0.clone(), m.lstm.weight_hh_l0.clone()
            b = (m.lstm.bias_ih_l0 + m.lstm.bias_hh_l0).clone()
        x0 = torch.tensor(np.asarray(x0, np.float32))
        lo, hi = (torch.tensor(bounds[:, i].astype(np.float32)) for i in (0, 1))
        Et, Wfix = torch.tensor(np.asarray(E, np.float32)), torch.tensor(np.asarray(W, np.float32))
        x = x0.clone().requires_grad_()
        opt = torch.optim.Adam([x], lr=0.05)
        best_x, best_d = x0.clone(), torch.full(x0.shape, float("inf"))
        for _ in range(101):
            h = c = None
            xin = _prep(torch.cat([Wfix[:, :-1], x[:, None]], 1), self.input, torch)[0]
            for j in range(k):
                u = torch.relu(xin[:, j, None] * Win + b_in)
                g = u @ Wih.T + b
                if j:
                    g = g + h @ Whh.T
                i, f, gg, o = g.chunk(4, -1)
                ig = torch.sigmoid(i) * torch.tanh(gg)
                c = ig if j == 0 else torch.sigmoid(f) * c + ig
                h = torch.sigmoid(o) * torch.tanh(c)
            S = c if self.state == "cell" else h
            d = torch.linalg.vector_norm(S - Et, dim=-1) if self.distance == "euclidean" else _dtw_torch(S, Et)
            better = d.detach() < best_d
            best_x[better], best_d[better] = x.detach()[better], d.detach()[better]
            opt.zero_grad()
            d.sum().backward()
            opt.step()
            with torch.no_grad():
                x.copy_(torch.minimum(torch.maximum(x, lo), hi))
        return best_x.numpy()

    def _search_value(self, P, x0, E, bound, stop, W, step=0.1, patience=5, max_steps=200):
        lo, hi = bound
        W = np.asarray(W, float).copy()

        def dist(v):
            W[-1] = np.float32(v)
            return float(self._dist(self._state_at(P, W[None])[0], E))
        d0 = dist(x0)
        x, best_x, best_d, prev, sign, stale = x0, x0, d0, d0, -1.0, 0
        for _ in range(max_steps):
            nx = min(max(x + sign * step, lo), hi)
            blocked, x = nx == x, nx
            d = dist(x)
            if d < best_d:
                best_x, best_d, stale = x, d, 0
            else:
                stale += 1
            if d < stop or stale >= patience:
                break
            if d > prev or blocked:
                sign = -sign
            prev = d
        return best_x

    def _step_loss(self, P, s, t, x):
        """summed squared error of the training steps that use s[t] (set to x): targets j in [max(t, K), min(t + K,
        len - 1)] with K the span of one input, forecasts in eval mode"""
        K = self._span
        s = np.asarray(s, float).copy()
        s[t] = x
        loss = 0.0
        for j in range(max(t, K), min(t + K, len(s) - 1) + 1):
            xin, loc, sc = _prep(s[None, j - K:j], self.input, np)
            h = self._states(P, xin)[1]
            loss += (float((loc + sc * (h @ P["Wout"] + P["bout"]))[0]) - s[j]) ** 2
        return loss

    # ------------------------------------------------------------------------------------------------ predict
    @torch.no_grad()
    def predict(self, series):
        """One-step forecasts: element t is the forecast of the value that follows series[t], from the input ending
        at t (the first span - 1 values are padded with the first value)."""
        if not hasattr(self, "model"):
            raise RuntimeError(f"this {type(self).__name__} is not fitted yet: call fit(series) before predict")
        series = check_finite("series", series)
        if series.ndim != 1:
            raise ValueError(f"series must be 1-D, got shape {series.shape}")
        self.model.eval()
        K = self._span
        p = torch.tensor(np.r_[np.full(K - 1, series[0]), series], dtype=torch.float32)
        idx = torch.arange(len(series))[:, None] + torch.arange(K)[None]
        x, loc, sc = _prep(p[idx], self.input, torch)
        return (loc + sc * self.model(x.unsqueeze(-1))[:, 0]).numpy()


def _prep(W, inp, lib):
    """input spans W (..., span) -> model input (..., window), location, scale; forecast = location + scale x output.
    lib: numpy or torch."""
    if inp == "raw":
        return W, 0.0, 1.0
    if inp == "diff":
        return W[..., 1:] - W[..., :-1], W[..., -1], 1.0
    mu = W.mean(-1)
    var = ((W - mu[..., None]) ** 2).mean(-1)
    sd = lib.sqrt(var + REVIN_EPS)
    return (W - mu[..., None]) / sd[..., None], mu, sd


def _kernel_fast(H, window=4, sigma=0.3):
    """rwml.estimators.kernel, vectorised over time steps (the form the Stage C runs used)."""
    n = len(H)
    num, den, cnt, tot = np.zeros_like(H), np.zeros(n), np.zeros(n), np.zeros_like(H)
    for o in range(-(window // 2), window // 2 + 1):
        if o == 0:
            continue
        i = np.arange(max(0, -o), min(n, n - o))
        w = np.exp(-((H[i + o] - H[i]) ** 2).sum(1) / (2 * sigma ** 2))
        num[i] += w[:, None] * H[i + o]
        den[i] += w
        tot[i] += H[i + o]
        cnt[i] += 1
    out = tot / cnt[:, None]
    ok = den > 0
    out[ok] = num[ok] / den[ok, None]
    return out


def _dtw_torch(A, B):
    """dtw() of the curves (i, a_i) and (i, b_i) for each row of A and B (F, H), differentiable"""
    H = A.shape[1]
    i = torch.arange(H, dtype=A.dtype)
    C = torch.sqrt((i[:, None] - i[None]) ** 2 + (A[:, :, None] - B[:, None, :]) ** 2)  # (F, H, H)
    D = [[None] * H for _ in range(H)]
    for r in range(H):
        for q in range(H):
            if r == 0 and q == 0:
                D[r][q] = C[:, 0, 0]
            elif r == 0:
                D[r][q] = D[r][q - 1] + C[:, r, q]
            elif q == 0:
                D[r][q] = D[r - 1][q] + C[:, r, q]
            else:
                D[r][q] = C[:, r, q] + torch.minimum(torch.minimum(D[r - 1][q], D[r][q - 1]), D[r - 1][q - 1])
    return D[-1][-1]
