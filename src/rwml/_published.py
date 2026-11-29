"""The published versions of Corrector LSTM, kept unchanged for reproducibility. Users reach them through
``rwml.CorrectorLSTM(estimator=..., settings=...)``: "reference" (the reference notebook, bit for bit), "nca2024"
(the NCA 2024 paper's text, variant "paper" here) and "ida2024" (Kernel Corrector LSTM, IDA 2024, variant "package"
here).

Baghoussi, Soares, Mendes-Moreira. "Corrector LSTM: built-in training data correction for improved time-series
forecasting". Neural Computing and Applications 36 (2024). doi:10.1007/s00521-024-09962-x. Reference implementation in
rwml: CorrectorLSTM(estimator="sarima", settings="reference") (https://github.com/hesperon/rwml).
Tuna, Baghoussi, Soares, Mendes-Moreira. "Kernel Corrector LSTM". Advances in Intelligent Data Analysis XXII (IDA 2024);
arXiv:2404.18273.

An LSTM is trained on a univariate series, one value in, the next value out. Then:
  detection   in one epoch the LSTM state of every time step is recorded. A state estimator (rwml.estimators) returns
              the states that were expected: a seasonal ARIMA in Corrector LSTM, kernel smoothing in Kernel Corrector
              LSTM. Time steps whose distance between state and expected state is above delta_detect are flagged.
  correction  in the next epoch each flagged input is moved in steps of ``update_value``, in the direction that brings
              the state closer to the expected state, until the distance is below delta_correct.
Training then continues on the corrected series.

Three variants (``variant=``):
  "package"    (settings "ida2024") Kernel Corrector LSTM as this package implemented it before the finalisation
               protocol (docs/protocol/corrector_lstm.md); estimator "kernel", thresholds 0.6 / 0.5.
  "reference"  the reference notebook exactly, down to its random numbers: every forward pass of the search is a full
               training-mode pass (dropout included) and the training step uses the output of the last one; values
               are moved in float32; DTW as similaritymeasures.dtw; SARIMA period 12 whatever the hidden size.
  "paper"      (settings "nca2024") the paper's text where the notebook differs: windows of ``window`` values (the last
               value of a window is the one written), the cell state c_t, Euclidean distance, SARIMA period = hidden
               size with orders chosen once per series by auto_arima, correction once in epoch 50
               (``correct_every=True``: in every epoch from 50), the search stops below delta_correct or after
               ``patience`` steps in a row without a new minimum, the closest value is written, and written values
               stay within the range (min, max) of the series given to fit. Choices approved 2026-11-24
               (docs/protocol/corrector_lstm_paper_spec.md).

The default estimator is "kernel" for "package" and "sarima" for the other two. The "sarima" estimator needs
statsmodels: pip install ".[sarima]" from the source repository
"""

import numpy as np
import torch
from torch import nn

from rwml.data import check_finite
from rwml.estimators import DEFAULT_ON_MAX_ITER, DEFAULT_THRESHOLDS, ESTIMATORS
from rwml.rw_lstm import LSTMForecaster


def dtw(a, b):
    """Dynamic time warping distance between the curves (i, a_i) and (i, b_i), Euclidean point distance."""
    i = np.arange(len(a))
    c = np.hypot(i[:, None] - i[None, :], np.asarray(a)[:, None] - np.asarray(b)[None, :])
    d = np.empty_like(c)
    d[0], d[:, 0] = np.cumsum(c[0]), np.cumsum(c[:, 0])
    for r in range(1, len(a)):
        for k in range(1, len(b)):
            d[r, k] = c[r, k] + min(d[r - 1, k], d[r, k - 1], d[r - 1, k - 1])
    return d[-1, -1]


def dtw_reference(a, b):
    """DTW exactly as similaritymeasures.dtw computes it for the curves (i, a_i) and (i, b_i) (scipy cdist, then the
    same recursion), so that equal distances compare equal as they do in the reference notebook."""
    from scipy.spatial.distance import cdist
    i = np.arange(len(a), dtype=float)
    c = cdist(np.c_[i, np.asarray(a, dtype=float)], np.c_[i, np.asarray(b, dtype=float)], metric="euclidean")
    d = np.zeros(c.shape)
    d[0, 0] = c[0, 0]
    for r in range(1, c.shape[0]):
        d[r, 0] = d[r - 1, 0] + c[r, 0]
    for k in range(1, c.shape[1]):
        d[0, k] = d[0, k - 1] + c[0, k]
    for r in range(1, c.shape[0]):
        for k in range(1, c.shape[1]):
            d[r, k] = c[r, k] + min((d[r - 1, k], d[r, k - 1], d[r - 1, k - 1]))
    return d[-1, -1]


VARIANTS = ("package", "reference", "paper")


def _dataloader_draw():
    """The random number a torch DataLoader takes from the global generator each time it is looped over (its
    _base_seed, drawn even with shuffle=False and no workers). The notebook loops over DataLoaders, so its dropout
    masks depend on these draws; the "reference" variant takes them at the same places."""
    torch.empty((), dtype=torch.int64).random_()


class PublishedCorrectorLSTM:
    # "reference" only: also take the draw of the notebook's validation loop at the end of every epoch. The
    # notebook's plain LSTM (LSTMModel) has that loop and its cLSTM does not; set True to reproduce its plain LSTM.
    _validation_pass = False
    # "reference" only: draws taken between the seed and the model, as in the notebook's cLSTM, which is built after
    # the plain LSTM's two forecast loops (train and validation DataLoaders) that follow its torch.manual_seed(0).
    _init_draws = 0

    """Corrector LSTM for a standardised 1-D series.

    ``fit(series)`` trains on the pairs (series[t] -> series[t + 1]) with batch size 1.
    Epoch ``detect_epoch`` (counted from 0) is the detection epoch, the next one the correction epoch.

    ``estimator`` says how the expected states are obtained: "kernel" (Kernel Corrector LSTM, the default), "sarima"
    (the original Corrector LSTM paper), "median" (beta), or any callable H -> H' on arrays of shape (time steps,
    hidden_size).
    ``estimator_params`` are passed to the estimator, e.g. dict(window=4, sigma=0.3) or dict(order=(1, 0, 1)).
    ``delta_detect`` and ``delta_correct`` are the detection and correction thresholds (correct < detect). None takes
    the default of the estimator: sarima 0.6 / 0.2 and kernel 0.6 / 0.5 from the papers; median and callables use the
    sarima values and are not tuned. They depend on the scale of the data and of the LSTM states.
    ``delta_detect=float("inf")`` gives a plain LSTM.
    ``max_steps`` is the maximum number of iterations of the search for one input. ``on_max_iter`` says what happens
    to an input whose search reaches it: "keep_last" keeps the last value tried, "restore" puts the original value
    back. None takes the default of the estimator, following each paper: "keep_last" for sarima (and for median and
    callables), "restore" for kernel. A search that stops early because it no longer makes progress keeps its last
    value in both cases.
    The array passed to ``fit`` is never modified.
    ``variant`` is "package", "reference" or "paper" (see the module docstring); ``window`` (k, the length of the input
    windows), ``patience`` (steps in a row without a new minimum before the search stops), ``correct_every`` (correct
    in every epoch from the first correction epoch, refitting the estimator on the states of the epoch before; off by
    default) and ``auto_order`` (SARIMA orders chosen by auto_arima on the states of the first detection epoch, then
    kept; None: on for "paper" with sarima unless ``estimator_params`` give an order) are used by "paper" only. None
    for ``detect_epoch``, ``estimator`` and ``max_steps`` takes the variant's default: detection epoch 48 (49 for
    "paper", correction in epoch 50), "kernel" for "package" and "sarima" otherwise, 200 steps (100,000 for
    "reference", whose notebook has no cap). The "paper" variant with sarima detects at 1.2 by default.

    After ``fit``: ``corrected_series_`` (same length as the series), ``detected_`` (flagged time steps, bool),
    ``distances_`` (distance of every time step in the detection epoch), ``n_max_iter_`` (searches that reached
    ``max_steps``) and ``model`` (the LSTMForecaster). "paper" also sets ``estimator_params_``, the estimator
    parameters used, with the orders auto_arima chose (pass them as ``estimator_params`` to reuse them for the same
    series); with ``correct_every``, ``detected_`` marks the values flagged in any correction epoch and ``distances_``
    holds the distances of the last one.
    """

    def __init__(self, hidden_size=12, dropout=0.2, lr=0.01, lr_step=40, epochs=100, detect_epoch=None,
                 estimator=None, estimator_params=None, delta_detect=None, delta_correct=None, update_value=0.1,
                 max_steps=None, on_max_iter=None, seed=0, variant="package", window=1, patience=5,
                 correct_every=False, auto_order=None):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if variant != "paper" and window != 1:
            raise ValueError(f'windows of more than one value need variant="paper", got window={window}')
        self.variant, self.window, self.patience = variant, int(window), patience
        if estimator is None:
            estimator = "kernel" if variant == "package" else "sarima"
        if variant != "paper" and (correct_every or auto_order):
            raise ValueError(f'correct_every and auto_order need variant="paper", got variant={variant!r}')
        if auto_order is None:
            auto_order = variant == "paper" and estimator == "sarima" and "order" not in (estimator_params or {})
        if auto_order and estimator != "sarima":
            raise ValueError(f'auto_order needs estimator="sarima", got {estimator!r}')
        self.correct_every, self.auto_order = bool(correct_every), bool(auto_order)
        if detect_epoch is None:
            detect_epoch = 49 if variant == "paper" else 48  # paper: correction from epoch 50 (Table 1)
        if variant == "paper" and not 0 <= detect_epoch < epochs - 1:
            raise ValueError(f"the correction epoch (detect_epoch + 1) must be in [1, epochs), got {detect_epoch + 1}")
        if estimator_params is None and variant == "reference" and estimator == "sarima":
            estimator_params = {"period": 12}  # the notebook's (2, 1, 2, 12) whatever the hidden size
        self.hidden_size, self.dropout, self.lr, self.lr_step, self.epochs = hidden_size, dropout, lr, lr_step, epochs
        self.detect_epoch, self.estimator, self.estimator_params = detect_epoch, estimator, estimator_params or {}
        if isinstance(estimator, str) and estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {sorted(ESTIMATORS)} or a callable, got {estimator!r}")
        name = estimator if isinstance(estimator, str) else "sarima"  # callables take the sarima defaults
        default = (1.2, 0.2) if variant == "paper" and name == "sarima" else DEFAULT_THRESHOLDS[name]
        self.on_max_iter = DEFAULT_ON_MAX_ITER[name] if on_max_iter is None else on_max_iter
        if self.on_max_iter not in ("keep_last", "restore"):
            raise ValueError('on_max_iter must be "keep_last" or "restore"')
        self.delta_detect = default[0] if delta_detect is None else delta_detect
        self.delta_correct = default[1] if delta_correct is None else delta_correct
        if np.isfinite(self.delta_detect) and self.delta_correct > self.delta_detect:
            raise ValueError(f"delta_correct ({self.delta_correct}) must not be larger than delta_detect "
                             f"({self.delta_detect})")
        if max_steps is None:
            max_steps = 100_000 if variant == "reference" else 200  # the notebook has no cap; this one only guards
        self.update_value, self.max_steps, self.seed = update_value, max_steps, seed

    def _state(self, x):
        """LSTM state (the output of the LSTM, as in the reference code) for the single input value(s) x: (n, hidden)."""
        return self.model.lstm(torch.relu(self.model.linear_in(x.reshape(-1, 1, 1))))[0][:, 0]

    @torch.no_grad()
    def _correct(self, x0, forecast):
        """Search of the reference code: step, turn around when the distance grows, shrink the step when a distance
        comes back, stop when it comes back again. A search that stops early without reaching the correction threshold
        keeps the last value tried, which is near the closest point found. (The reference code means to restore the
        original value there, but its saved value is a view of the input, so the last value tried is what it trains
        on.) A search that reaches max_steps follows on_max_iter."""
        dist = lambda v: dtw(forecast, self._state(torch.tensor(v, dtype=torch.float32))[0].numpy())  # noqa: E731
        d = dist(x0)
        if d <= self.delta_detect:
            return x0
        x, sign, step, seen, give_up = x0, -1.0, self.update_value, [d, d], False
        for _ in range(self.max_steps):
            if d <= self.delta_correct or give_up:
                return x
            x += sign * step
            d = dist(x)
            if d > seen[-1]:
                sign = -sign
            if seen.count(d) > 1:
                step = 0.01
            give_up = seen.count(d) > 2
            seen.append(d)
        if d <= self.delta_correct:
            return x
        self.n_max_iter_ += 1
        return x if self.on_max_iter == "keep_last" else x0

    def fit(self, series, on_epoch=None):
        """Trains on a 1-D series of at least 5 values, corrects it once on the way, and returns self.
        The series is copied, never modified. ``on_epoch``, if given, is called with the number of finished epochs
        after every epoch (for example to read forecasts with ``predict`` while training goes on)."""
        fit = {"package": self._fit_package, "reference": self._fit_reference, "paper": self._fit_paper}[self.variant]
        return fit(series, on_epoch)

    def _forward(self, v):
        """One training-mode forward pass of the model on the input (1, 1, 1), as the notebook's cLSTMModel does it:
        returns the forecast (1, 1) and the LSTM output h (hidden,). Uses the dropout random numbers once."""
        m = self.model
        out, (h, _) = m.lstm(torch.relu(m.linear_in(v)))
        return m.linear_out(m.dropout(h.permute(1, 0, 2).reshape(1, -1))), out[0, 0]

    def _fit_reference(self, series, on_epoch=None):
        """The reference notebook's training loop, step for step (see the module docstring)."""
        torch.manual_seed(self.seed)
        for _ in range(self._init_draws):
            _dataloader_draw()
        series = check_finite("series", series).astype(np.float32)
        if series.ndim != 1 or len(series) < 5:
            raise ValueError(f"series must be 1-D with at least 5 values, got shape {series.shape}")
        x, y = torch.tensor(series[:-1]), torch.tensor(series[1:])
        n, H, D = len(x), self.hidden_size, self.detect_epoch
        self.model = LSTMForecaster(1, H, 1, 1, self.dropout)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.98), eps=1e-9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=self.lr_step, gamma=0.1)
        detect = np.isfinite(self.delta_detect)
        estimate = ESTIMATORS[self.estimator] if isinstance(self.estimator, str) else self.estimator
        self.detected_, self.distances_, self.n_max_iter_ = np.zeros(len(series), bool), np.zeros(len(series)), 0
        self.model.train()
        for epoch in range(self.epochs):
            _dataloader_draw()  # the notebook loops over a torch DataLoader every epoch
            states = []
            for t in range(n):
                opt.zero_grad()
                v = x[t].clone().view(1, 1, 1)
                out, h = self._forward(v)
                if detect and epoch == D:
                    states.append(h.detach().numpy().copy())
                if detect and epoch == D + 1:
                    d = dtw_reference(forecast[t], h.detach().numpy())
                    if self.detected_[t] and t >= 3 and d > self.delta_detect:
                        out = self._search_reference(v, forecast[t], d)
                    x[t] = v[0, 0, 0]
                nn.functional.mse_loss(out, y[t].view(1, 1)).backward()
                opt.step()
            if self._validation_pass:
                _dataloader_draw()  # the notebook's plain LSTM also loops over its validation loader every epoch
            sched.step()
            if detect and epoch == D:
                states = np.array(states)
                forecast = np.asarray(estimate(states, **self.estimator_params)).reshape(n, H)
                self.distances_[:n] = [dtw_reference(f, s) for f, s in zip(forecast, states)]
                self.detected_[3:n] = self.distances_[3:n] > self.delta_detect  # the first three are never changed
            if detect and epoch == D + 1:
                y[:-1] = x[1:]  # the series is rebuilt from the written inputs: the targets follow
            if on_epoch is not None:
                self.corrected_series_ = np.append(x.numpy(), series[-1])
                on_epoch(epoch + 1)
                self.model.train()
        self.corrected_series_ = np.append(x.numpy(), series[-1])
        return self

    def _search_reference(self, v, forecast, d0):
        """The notebook's correction loop for one input v (1, 1, 1), changed in place. Returns the forecast of the last
        forward pass, which the training step uses. The notebook means to restore the original value when it gives up
        but its saved value is a view of the input, so the last value tried stays."""
        dists, signs, phase, update, d, sign = [d0], [-1], 0, self.update_value, d0, -1
        for _ in range(self.max_steps):
            if d <= self.delta_correct:
                return out
            if phase == 0:
                out, h = self._forward(v)  # the notebook first runs the unchanged input again
                phase = 1
            elif phase == 1:
                v[0][0][0] = v[0][0][0] + sign * update  # float32, as in the notebook
                out, h = self._forward(v)
            else:
                out, h = self._forward(v)
                return out
            d = dtw_reference(forecast, h.detach().numpy())
            sign = signs[-1] * -1 if d > dists[-1] else signs[-1] * 1
            if dists.count(d) > 1:
                update = 0.01
            if dists.count(d) > 2:
                phase = 2
            signs.append(sign)
            dists.append(d)
        self.n_max_iter_ += 1
        return out

    def _fit_package(self, series, on_epoch=None):
        torch.manual_seed(self.seed)
        series = check_finite("series", series).astype(np.float32)
        if series.ndim != 1 or len(series) < 5:
            raise ValueError(f"series must be 1-D with at least 5 values, got shape {series.shape}")
        x, y = torch.tensor(series[:-1]), torch.tensor(series[1:])
        n, H = len(x), self.hidden_size
        self.model = LSTMForecaster(1, H, 1, 1, self.dropout)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.98), eps=1e-9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=self.lr_step, gamma=0.1)
        detect = np.isfinite(self.delta_detect)
        estimate = ESTIMATORS[self.estimator] if isinstance(self.estimator, str) else self.estimator
        self.detected_, self.distances_, self.n_max_iter_ = np.zeros(len(series), bool), np.zeros(len(series)), 0
        self.model.train()
        for epoch in range(self.epochs):
            states = []
            for t in range(n):
                if detect and epoch == self.detect_epoch + 1 and self.detected_[t]:
                    x[t] = self._correct(float(x[t]), forecast[t])
                loss = nn.functional.mse_loss(self.model(x[t].view(1, 1, 1)), y[t].view(1, 1))
                if detect and epoch == self.detect_epoch:
                    states.append(self._state(x[t]).detach().numpy()[0])  # before the weight update of this step
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            if detect and epoch == self.detect_epoch:
                states = np.array(states)
                forecast = np.asarray(estimate(states, **self.estimator_params)).reshape(n, H)
                self.distances_[:n] = [dtw(f, s) for f, s in zip(forecast, states)]
                self.detected_[3:n] = self.distances_[3:n] > self.delta_detect  # the first three are never changed
            if detect and epoch == self.detect_epoch + 1:
                y[:-1] = x[1:]  # the targets follow the corrected series
            if on_epoch is not None:
                self.corrected_series_ = np.append(x.numpy(), series[-1])
                on_epoch(epoch + 1)
                self.model.train()
        self.corrected_series_ = np.append(x.numpy(), series[-1])
        return self

    def _cell(self, w):
        """Cell state at the last value of each window w: (n, window) -> (n, hidden)."""
        return self.model.lstm(torch.relu(self.model.linear_in(w.reshape(len(w), -1, 1))))[1][1][0]

    @torch.no_grad()
    def _search(self, s, t, target):
        """Moves s[t - 1] (the last value of the window ending before target t) toward the expected cell state, within
        the range self._range of the series."""
        k, (lo, hi) = self.window, self._range
        dist = lambda: float(torch.linalg.vector_norm(self._cell(s[t - k:t][None])[0] - target))  # noqa: E731
        d0 = dist()
        if d0 <= self.delta_detect:
            return False, d0
        x0 = float(s[t - 1])
        best_x, best_d, prev, sign, stale = x0, d0, d0, -1.0, 0
        for _ in range(self.max_steps):
            x = min(max(float(s[t - 1]) + sign * self.update_value, lo), hi)
            blocked = x == float(s[t - 1])  # at the bound of the range: turn around
            s[t - 1] = x
            d = dist()
            if d < best_d:
                best_x, best_d, stale = float(s[t - 1]), d, 0
            else:
                stale += 1
            if d < self.delta_correct or stale >= self.patience:
                break
            if d > prev or blocked:
                sign = -sign
            prev = d
        else:
            self.n_max_iter_ += 1
        s[t - 1] = best_x
        return True, d0

    def _fit_paper(self, series, on_epoch=None):
        """The paper variant (see the module docstring)."""
        torch.manual_seed(self.seed)
        series = check_finite("series", series).astype(np.float32)
        k = self.window
        if series.ndim != 1 or len(series) < k + 4:
            raise ValueError(f"series must be 1-D with at least window + 4 values, got shape {series.shape}")
        s = torch.tensor(series)
        n, H, D = len(s), self.hidden_size, self.detect_epoch
        self._range = (float(series.min()), float(series.max()))
        self.estimator_params_ = params = dict(self.estimator_params)
        self.model = LSTMForecaster(1, H, 1, 1, self.dropout)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.98), eps=1e-9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=self.lr_step, gamma=0.1)
        detect = np.isfinite(self.delta_detect)
        estimate = ESTIMATORS[self.estimator] if isinstance(self.estimator, str) else self.estimator
        self.detected_, self.distances_, self.n_max_iter_ = np.zeros(n, bool), np.zeros(n), 0
        self.model.train()
        targets = range(k, n)  # window s[t - k:t] -> s[t]
        for epoch in range(self.epochs):
            record = detect and (epoch == D or (self.correct_every and D < epoch < self.epochs - 1))
            correct = detect and (epoch == D + 1 or (self.correct_every and epoch > D + 1))
            states = []
            for i, t in enumerate(targets):
                if correct:
                    flagged, self.distances_[t - 1] = self._search(s, t, expected[i])
                    self.detected_[t - 1] |= flagged
                w = s[t - k:t].view(1, k, 1)
                if record:
                    with torch.no_grad():
                        states.append(self._cell(w)[0].numpy().copy())  # before the weight update of this step
                loss = nn.functional.mse_loss(self.model(w), s[t].view(1, 1))
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            if record:
                states = np.array(states)
                if self.auto_order and "order" not in params:  # once per series, at the first detection epoch
                    from rwml.estimators import auto_sarima_order
                    params.update(auto_sarima_order(states, params.get("period")))
                expected = torch.tensor(np.asarray(estimate(states, **params)).reshape(len(states), H),
                                        dtype=torch.float32)
            if on_epoch is not None:
                self.corrected_series_ = s.numpy().copy()
                on_epoch(epoch + 1)
                self.model.train()
        self.corrected_series_ = s.numpy().copy()
        return self

    @torch.no_grad()
    def predict(self, series):
        """One-step forecasts: element t is the forecast of the value that follows series[t]."""
        if not hasattr(self, "model"):
            raise RuntimeError(f"this {type(self).__name__} is not fitted yet: call fit(series) before predict")
        series = check_finite("series", series)
        if series.ndim != 1:
            raise ValueError(f"series must be 1-D, got shape {series.shape}")
        self.model.eval()
        k = self.window
        p = torch.tensor(np.r_[np.full(k - 1, series[0]), series], dtype=torch.float32)
        idx = torch.arange(len(series))[:, None] + torch.arange(k)[None]
        return self.model(p[idx].unsqueeze(-1)).numpy()[:, 0]

