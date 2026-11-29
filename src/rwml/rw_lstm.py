"""Read-write LSTM (RW-LSTM): backpropagation to the data.

Baghoussi, Soares, Mendes-Moreira. "Read-write LSTM: A Novel Approach Integrating Backpropagation to Data in LSTM".
IEEE ICDM 2025. doi:10.1109/ICDM65498.2025.00012. Reference implementation in rwml:
RWLSTM(read="gradient", write="input", settings="icdm2025") (https://github.com/hesperon/rwml).

A standard LSTM is trained first. From a chosen epoch on, the gradient of the loss with respect to the training inputs
is also used: each training input is moved against its (optionally scaled) gradient, with a step size that is
normalised per sample by a moving average of its squared gradients (Algorithm 1 of the paper).

``RWLSTM()`` = ``RWLSTM(read="residual", write="weight")`` is the one read-write method that passed the shared
confirmation (docs/protocol/rw_lstm.md, addenda 4 to 8): a series estimator on the Stage D base
(rwml.read_write_lstm.ReadWriteLSTM). It writes loss weights, not data: at the write epoch the training targets whose robust residual is
far from the median get loss weight 0, and no value of the series changes. Its gain over the same LSTM without it is a
robust-loss result.
"""
import numpy as np
import torch
from torch import nn

from rwml.data import check_finite

SCALINGS = {None: lambda g: g, "relu": torch.relu, "sigmoid": torch.sigmoid}
DEFAULTS = dict(input_size=1, hidden_size=20, num_layers=1, horizon=1, dropout=0.2, lr=1e-2, lr_step=40, batch_size=32,
                data_lr=0.03, write_after=10, epochs=60, scaling=None, beta=0.9, seed=0, device="cpu",
                write_dropout=0.0, average_start="zero")
# published settings. "icdm2025": the paper's learning rate (1e-3), batch size (1), one LSTM layer of 20, 50 epochs,
# correction rate (1e-3) and the moving average started at zero (its Algorithm 1); what the paper does not state is
# taken from the reference code (RMSprop, learning rate / 10 after 40 epochs, dropout 0.2, writing in the last 4 of
# the 50 epochs, decay 0.9).
# "reference": the reference code as it runs (learning rate 1e-2, batch 32, average started at the first squared
# gradient). See docs/protocol/rw_lstm.md (Gate 1) for every difference and the readings decided there.
SETTINGS = {
    "icdm2025": dict(hidden_size=20, num_layers=1, dropout=0.2, lr=1e-3, lr_step=40, batch_size=1, data_lr=1e-3,
                     write_after=46, epochs=50, scaling=None, beta=0.9, average_start="zero"),
    "reference": dict(hidden_size=20, num_layers=1, dropout=0.2, lr=1e-2, lr_step=40, batch_size=32, data_lr=1e-3,
                      write_after=46, epochs=50, scaling=None, beta=0.9, average_start="first"),
    # the values that worked in the 30-series benchmark of docs/benchmarks.md (the defaults before 1.0; not
    # confirmed, not the paper's)
    "benchmark": {},
}
# the methods: read -> write. "residual" -> "weight" is the confirmed one (internally "Trim"; docs/protocol/rw_lstm.md
# addenda 6 and 8); "gradient" -> "input" is the ICDM 2025 RW-LSTM (experimental). Tested and not confirmed
# (addendum 8): C4 (ties loss trimming), R_tgt, S_epoch, S_instance; rejected earlier: R_inp, S_selective, C3, C7,
# Rollback, Patience.
METHODS = {"residual": "weight", "gradient": "input"}
_WARNED = {"gradient": False}  # the note on the gradient method is given once per process


class LSTMForecaster(nn.Module):
    """Linear -> ReLU -> LSTM -> dropout -> linear on the last hidden state. Input (batch, window, input_size)."""

    def __init__(self, input_size=1, hidden_size=20, num_layers=1, horizon=1, dropout=0.2):
        super().__init__()
        self.linear_in = nn.Linear(input_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.linear_out = nn.Linear(num_layers * hidden_size, horizon)
        for name, p in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(p, 0.0)
            elif "weight_ih" in name:
                nn.init.kaiming_normal_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)

    def forward(self, x):
        """x (batch, window, input_size) -> forecasts (batch, horizon)."""
        _, (h, _) = self.lstm(torch.relu(self.linear_in(x)))
        return self.linear_out(self.dropout(h.permute(1, 0, 2).reshape(len(x), -1)))


class DataWriter:
    """The data update of RW-LSTM (Algorithm 1, lines 9 to 14), for use in your own training loop.

    Keeps one moving average of squared gradients and one step count per training sample.
    ``shape`` is the shape of the whole training input, first axis = samples.

        x = X[idx].requires_grad_()
        loss_fn(model(x), y[idx]).backward()
        X[idx] += writer.step(idx, x.grad)
    """

    def __init__(self, shape, rate=1e-3, scaling=None, beta=0.9, eps=1e-8, device="cpu", average_start="zero"):
        if average_start not in ("zero", "first"):
            raise ValueError(f"average_start must be 'zero' or 'first', got {average_start!r}")
        self.rate, self.scale, self.beta, self.eps, self.average_start = rate, SCALINGS[scaling], beta, eps, average_start
        self.m = torch.zeros(shape, device=device)
        self.t = torch.zeros(shape[0], device=device)

    def step(self, idx, grad):
        """Returns the change to add to the samples ``idx``, given the gradient of the loss w.r.t. them."""
        g = self.scale(grad)
        first = (self.t[idx] == 0).view(-1, *[1] * (g.dim() - 1))
        self.t[idx] += 1
        m = self.beta * self.m[idx] + (1 - self.beta) * g * g
        # "zero": the average starts at 0 (Algorithm 1 of the paper); "first": at the first squared gradient (reference code)
        self.m[idx] = torch.where(first, g * g, m) if self.average_start == "first" else m
        m_hat = self.m[idx] / (1 - self.beta ** self.t[idx]).view(-1, *[1] * (g.dim() - 1))
        return -self.rate * g / torch.sqrt(m_hat + self.eps)


class RWLSTM:
    """RW-LSTM forecaster. ``RWLSTM()`` reads residuals and writes loss weights (confirmed); ``read="gradient"`` reads
    the loss gradient and writes the training inputs (the ICDM 2025 method, experimental). See ``__init__``.

    For read="gradient": X: (n, window) or (n, window, input_size). y: (n,) or (n, horizon).
    The first ``write_after`` epochs are plain LSTM training; in the later epochs the training inputs are written.
    ``data_lr`` is the correction rate, ``scaling`` the gradient scaling function (None, "relu" or "sigmoid").
    At every write step each input value is left unchanged with probability ``write_dropout``.
    The defaults of ``data_lr``, ``write_after`` and ``epochs`` are the values that worked in the benchmark (see
    docs/benchmarks.md); ``RWLSTM.reference_code()`` gives the ones of the reference code. The other defaults follow the reference
    code. ``settings="icdm2025"`` gives the paper's stated values (learning rate 1e-3, batch size 1); what the paper
    does not state (the epoch at which writing starts, the optimiser, the dropout) comes from the original code.
    The arrays passed to ``fit`` are never modified.

    After ``fit``: ``written_data_`` (the training inputs after writing, same shape as X), ``loss_history_``
    (training loss per epoch) and ``model`` (the LSTMForecaster).
    """

    def __init__(self, read="residual", write=None, settings=None, **kw):
        """What the model reads and what it writes are named arguments (``METHODS``); ``settings`` only selects
        published hyperparameter values for exact reproduction.

        ``RWLSTM()`` is ``RWLSTM(read="residual", write="weight")``: the confirmed method, a series estimator
        (``fit(series)``, ``predict(series)``, as ``CorrectorLSTM``). It reads each training target's robust residual
        and writes a loss weight of 0 to the targets it cannot explain; no value of the series changes. Keywords of
        rwml.read_write_lstm.ReadWriteLSTM (``write_epoch`` 25, ``threshold`` 2.5, the Stage D LSTM). After ``fit``:
        ``written_`` (the targets given loss weight 0), ``loss_weights_``, ``distances_``, ``threshold_``,
        ``corrections_``. Confirmed scope (pre-registered; error reduction = 1 - ratio of the geometric means of MASE +
        0.01, 95% CI): 709 M4 and FRED-MD series, 1.66% lower error than the same LSTM without it [1.29%, 2.06%];
        164 LEAD 1.0 building meters, 8.38% lower [6.38%, 10.51%]; two sets of 300 BDG2 meters, 10.32% and 9.74%.

        ``RWLSTM(read="gradient", write="input")`` is the RW-LSTM of the ICDM 2025 paper: it reads the gradient of
        the loss with respect to the training inputs and writes the inputs (``fit(X, y)``, ``predict(X)`` on
        windows). A one-line note says so once at fit; the validated default is ``RWLSTM()``. Keywords (defaults in ``DEFAULTS``):
        input_size 1, hidden_size 20, num_layers 1, horizon 1, dropout 0.2, lr 1e-2, lr_step 40, batch_size 32,
        data_lr 0.03, write_after 10, epochs 60, scaling None, beta 0.9, seed 0, device "cpu", write_dropout 0.0,
        average_start "zero". ``settings``: "icdm2025" (the paper's stated values, the rest from the authors'
        original code), "reference" (the original code as it ran) or "benchmark" (the defaults above); given keywords
        override them. Settings exist for read="gradient" only."""
        if write is None:
            write = METHODS.get(read)
        if (read, write) not in METHODS.items():
            raise ValueError(f"read={read!r} with write={write!r} is not a method of RWLSTM; allowed: "
                             + ", ".join(f'read="{r}", write="{w}"' for r, w in METHODS.items()))
        if read == "residual":
            if settings is not None:
                raise ValueError(f"settings={settings!r} are published values of the gradient method: give "
                                 f'RWLSTM(read="gradient", settings={settings!r})')
            import inspect
            from rwml.read_write_lstm import ReadWriteLSTM
            shared = set(inspect.signature(ReadWriteLSTM.__init__).parameters)  # keywords read="residual" takes too
            grad = sorted(set(kw) & (set(DEFAULTS) - shared))
            if grad:
                raise TypeError(f'{grad} are settings of the gradient method: give RWLSTM(read="gradient", ...)')
            object.__setattr__(self, "_impl", ReadWriteLSTM(read, write, **kw))
            object.__setattr__(self, "settings", None)
            return
        if settings is not None and settings not in SETTINGS:
            raise ValueError(f"settings must be one of {sorted(SETTINGS)} or None, got {settings!r}")
        bad = sorted(set(kw) - set(DEFAULTS))
        if bad:
            raise TypeError(f"unexpected arguments {bad}")
        self.read, self.write, self.settings = read, write, settings
        self._setup(**{**DEFAULTS, **SETTINGS.get(settings, {}), **kw})

    def _setup(self, input_size, hidden_size, num_layers, horizon, dropout, lr, lr_step, batch_size, data_lr,
               write_after, epochs, scaling, beta, seed, device, write_dropout, average_start):
        self.input_size, self.hidden_size, self.num_layers, self.horizon = input_size, hidden_size, num_layers, horizon
        self.dropout, self.lr, self.lr_step, self.batch_size = dropout, lr, lr_step, batch_size
        self.data_lr, self.write_after, self.scaling, self.beta = data_lr, write_after, scaling, beta
        self.epochs, self.seed, self.device, self.write_dropout = epochs, seed, device, write_dropout
        self.average_start = average_start
        if scaling not in SCALINGS:
            raise ValueError(f"scaling must be None, 'relu' or 'sigmoid', got {scaling!r}")

    # read="residual" delegates everything to its ReadWriteLSTM
    def __getattr__(self, name):
        impl = self.__dict__.get("_impl")
        if impl is None:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return getattr(impl, name)

    def __setattr__(self, name, value):
        impl = self.__dict__.get("_impl")
        setattr(impl, name, value) if impl is not None else object.__setattr__(self, name, value)

    def __repr__(self):
        if "_impl" in self.__dict__:
            return "RWLSTM(" + repr(self._impl).split(", write='weight'", 1)[1].lstrip(", ")
        return object.__repr__(self)

    @classmethod
    def reference_code(cls, **kwargs):
        """The settings of the authors' original experiment code (not public): correction rate 1e-3, written in the
        last 4 of 50 epochs, learning rate 1e-2, batch size 32. These are not the settings stated in the paper."""
        return cls(**{"read": "gradient", "settings": "benchmark", "data_lr": 1e-3, "write_after": 46, "epochs": 50,
                      **kwargs})

    def _x(self, X):
        X = check_finite("X", X)
        if X.ndim not in (2, 3) or X[0].size % self.input_size:
            raise ValueError(f"X must have shape (n, window) or (n, window, {self.input_size}), got {X.shape}")
        return torch.tensor(X, dtype=torch.float32, device=self.device).reshape(len(X), -1, self.input_size)

    def fit(self, X, y=None, epochs=None):
        """Trains on X (n, window) or (n, window, input_size) and y (n,) or (n, horizon); returns self.
        ``epochs`` overrides the value given at construction. X and y are copied, never modified."""
        if "_impl" in self.__dict__:  # read="residual": fit(series, on_epoch=None)
            self._impl.fit(X, y)
            return self
        if y is None:
            raise TypeError('fit(X, y): y is missing (only RWLSTM(read="residual") fits a series alone)')
        if not _WARNED["gradient"]:
            import warnings
            warnings.warn("RWLSTM(read='gradient') is the ICDM 2025 method; the validated default is RWLSTM()",
                          UserWarning, stacklevel=2)
            _WARNED["gradient"] = True
        epochs = self.epochs if epochs is None else epochs
        torch.manual_seed(self.seed)
        y = check_finite("y", y)
        shape, self._y_shape = np.shape(X), y.shape[1:]
        X = self._x(X)
        if len(y) != len(X) or y[0].size != self.horizon:
            raise ValueError(f"y must have shape ({len(X)},) or ({len(X)}, {self.horizon}) to match X and horizon, "
                             f"got {y.shape}")
        y = torch.tensor(y, dtype=torch.float32, device=self.device).reshape(len(X), self.horizon)
        self.model = LSTMForecaster(self.input_size, self.hidden_size, self.num_layers, self.horizon,
                                    self.dropout).to(self.device)
        opt = torch.optim.RMSprop(self.model.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=self.lr_step, gamma=0.1)
        writer = DataWriter(X.shape, self.data_lr, self.scaling, self.beta, device=self.device, average_start=self.average_start)
        keep = torch.Generator(device=self.device).manual_seed(self.seed)  # its own generator: the model's training is unchanged
        self.loss_history_ = []
        for epoch in range(epochs):
            write, total = epoch >= self.write_after, 0.0
            self.model.train()
            for idx in torch.arange(len(X), device=self.device).split(self.batch_size):
                x = X[idx].requires_grad_(write)
                loss = nn.functional.mse_loss(self.model(x), y[idx])
                opt.zero_grad()
                loss.backward()  # one backward pass gives the gradients of the weights and of the inputs
                opt.step()
                if write:
                    change = writer.step(idx, x.grad)
                    if self.write_dropout:
                        change = change * (torch.rand(change.shape, generator=keep, device=self.device) >= self.write_dropout)
                    X[idx] += change
                total += loss.item() * len(idx)
            sched.step()
            self.loss_history_.append(total / len(X))
        self.written_data_ = X.cpu().numpy().reshape(shape)
        return self

    @torch.no_grad()
    def predict(self, X):
        """Forecasts for X (n, window) or (n, window, input_size), in the shape of the y given to ``fit``."""
        if "_impl" in self.__dict__:  # read="residual": predict(series)
            return self._impl.predict(X)
        if not hasattr(self, "model"):
            raise RuntimeError("this RWLSTM is not fitted yet: call fit(X, y) before predict")
        self.model.eval()
        return self.model(self._x(X)).cpu().numpy().reshape(len(X), *self._y_shape)
