"""Corrector LSTM: an LSTM that rewrites suspicious values of its own training series while it learns.

The idea comes from two papers:
  Baghoussi, Soares, Mendes-Moreira. "Corrector LSTM: built-in training data correction for improved time-series
  forecasting". Neural Computing and Applications 36 (2024) ("nca2024").
  Tuna, Baghoussi, Soares, Mendes-Moreira. "Kernel Corrector LSTM". Advances in Intelligent Data Analysis XXII
  (IDA 2024); arXiv:2404.18273 ("ida2024").

How it works (the defaults, confirmed in Stage D of the protocol; docs/methods/corrector_lstm.md):
  1. An LSTM reads the first differences of the last ``window`` + 1 values (``window``: one seasonal period, at least
     4) and forecasts the next value, trained with batch 1 for ``epochs`` epochs.
  2. Read: before epoch ``correction_epoch`` the model's state after every training window (``state``: the cell
     state) is compared with the state expected from its neighbours (``estimator``: Gaussian kernel smoothing of the
     neighbouring states; the steps flagged in a first pass are left out of the second). A window is flagged when its
     distance (``distance``) is above median + ``threshold`` x 1.4826 x MAD of all distances.
  3. Write: the last value of each flagged window gets a new value that brings its state to the expected state
     (``correction``: Adam on the value), kept within a local bound (median of the 10 nearest unflagged values
     +- ``bound`` robust standard deviations, and the range of the series). The new value is written only if the
     squared error of the training steps that use the value decreases (``accept_if_loss_decreases``).
  4. Training goes on with the written series (inputs and targets).

The method is CorrectorLSTM(read="state", write="value") (rwml.read_write_lstm.ReadWriteLSTM, the shared base of
the read-write LSTMs of this package). ``settings`` gives the published versions instead, unchanged, for
reproducibility: "reference" (the papers' reference notebook, bit for bit), "nca2024" (the NCA 2024 paper's text),
both with estimator="sarima", and "ida2024" (Kernel Corrector LSTM), with estimator="kernel". Only the defaults were
benchmarked as the method (docs/methods/corrector_lstm.md).
"""
import warnings

from rwml._published import PublishedCorrectorLSTM, dtw, dtw_reference  # noqa: F401  (dtw, dtw_reference: public)
from rwml.estimators import ESTIMATORS  # noqa: F401  (the estimators by name)
from rwml.read_write_lstm import INPUTS, REVIN_EPS, ReadWriteLSTM, _dtw_torch, _kernel_fast, _prep  # noqa: F401

SETTINGS = {"reference": "reference", "nca2024": "paper", "ida2024": "package"}
# the estimator each published version uses: settings= must not change the method, so the estimator must match
SETTINGS_ESTIMATOR = {"reference": "sarima", "nca2024": "sarima", "ida2024": "kernel"}
_OLD_VARIANTS = {"reference": "reference", "paper": "nca2024", "package": "ida2024"}
# settings of the method that have no meaning for the published versions, and the reverse
_METHOD_ONLY = ("distance", "state", "threshold", "correction", "bound", "accept_if_loss_decreases", "season")
_PUBLISHED_ONLY = ("delta_detect", "delta_correct", "update_value", "max_steps", "on_max_iter", "patience",
                   "auto_order")
DEFAULTS = dict(hidden_size=24, lr=0.002982753918930202, dropout=0.2, window=None, season=None, input="diff",
                epochs=100, lr_step=40, correction_epoch=75, distance="euclidean", estimator="kernel", estimator_params=None, state="cell",
                threshold=3.0, correction="gradient", bound=3.0, accept_if_loss_decreases=True, correct_every=None,
                seed=0)


class CorrectorLSTM(ReadWriteLSTM):
    """Corrector LSTM for a standardised 1-D series (see the module docstring).

    LSTM (the Stage D base, docs/protocol/corrector_lstm.md addenda 8 and 9): ``hidden_size`` (24), ``lr``
    (0.002982753918930202, Adam with betas (0.9, 0.98), divided by 10 every ``lr_step`` = 40 epochs), ``dropout``
    (0.2), ``epochs`` (100), ``seed`` (0).
    ``window``: None (default) = one seasonal period, max(``season``, 4); or an integer (input values).
    ``season``: the seasonal period of the series (e.g. 12 for monthly, 24 for hourly data); None = not seasonal (1),
    so the window is 4. The Stage D confirmation used the M4 periods (yearly, weekly, daily 1, quarterly 4, monthly
    12, hourly 24).
    ``input``: "diff" (default: the ``window`` first differences of the last ``window`` + 1 values; forecast = last
    value + output), "raw" (the last ``window`` values; the Stage C default) or "revin" (the last ``window`` values
    minus their mean, divided by
    sqrt(their variance + 1e-5); forecast = mean + sd x output). The loss is always the squared error of the
    forecast of the value; the read and write work through the input (the state of value t is the state after the
    input that ends at t).
    Read and write:
      ``correction_epoch``          75: the correction runs before this epoch (counted from 0)
      ``distance``                  "euclidean" or "dtw" (dynamic time warping of the two state vectors)
      ``estimator``                 "kernel": Gaussian kernel smoothing of the neighbouring states, computed twice,
                                    the second time without the steps flagged the first time; "sarima" (needs
                                    statsmodels), "median", or a callable H -> H' on arrays (time steps, units)
      ``estimator_params``          keyword arguments of the estimator, e.g. dict(window=4, sigma=0.3) for "kernel"
      ``state``                     "cell" (c_t) or "hidden" (h_t), after the last value of the window
      ``threshold``                 3.0: flagged when distance > median + threshold x 1.4826 x MAD of the distances
      ``correction``                "gradient" (Adam on the value, lr 0.05, 100 steps, the best value kept) or
                                    "search" (steps of 0.1, reversed when the distance grows, stop after 5 steps
                                    without a new minimum or below the median distance)
      ``bound``                     3.0: new values within the median of the 10 nearest unflagged values +- bound x
                                    robust sd (at least 0.05), and within the range of the series; None: no bound
      ``accept_if_loss_decreases``  True: a value is written only if the summed squared error of the training steps
                                    that use it decreases
      ``correct_every``             None: correct once; an integer e: correct at correction_epoch, + e, + 2e, ...
    ``read`` and ``write``: "state" and "value" (the only combination of CorrectorLSTM).
    ``settings``: "reference", "nca2024" or "ida2024" gives the published version instead (its own defaults; it also
    takes its own settings such as ``delta_detect``; see rwml._published). It does not change the method: the
    estimator must match the paper ("sarima" for "reference" and "nca2024", "kernel" for "ida2024"), e.g.
    ``CorrectorLSTM(estimator="sarima", settings="nca2024")``. The method's other read and write settings above do not
    apply to the published versions.

    After ``fit``: ``corrected_series_`` (the training series as written), ``detected_`` (flagged in any correction,
    bool), ``written_`` (positions written), ``distances_`` (distance of every position in the last correction; 0 where
    no window ends), ``threshold_`` (the last threshold), ``corrections_`` (one dict per correction with every
    distance, flagged value, bound, proposed value, losses and outcome), ``model`` (the LSTMForecaster).
    The array passed to ``fit`` is never modified.
    """

    def __init__(self, hidden_size=None, lr=None, dropout=None, window=None, season=None, input=None, epochs=None,
                 lr_step=None,
                 correction_epoch=None, distance=None, estimator=None, estimator_params=None, state=None,
                 threshold=None, correction=None, bound="default", accept_if_loss_decreases=None,
                 correct_every=None, seed=None, read="state", write="value", settings=None, variant=None,
                 **published):
        if (read, write) != ("state", "value"):
            raise ValueError(f'read={read!r} with write={write!r} is not a method of CorrectorLSTM; allowed: '
                             f'read="state", write="value" (see also RWLSTM)')
        given = {k: v for k, v in dict(hidden_size=hidden_size, lr=lr, dropout=dropout, window=window, season=season,
                                       input=input, epochs=epochs,
                                       lr_step=lr_step, correction_epoch=correction_epoch, distance=distance,
                                       estimator=estimator, estimator_params=estimator_params, state=state,
                                       threshold=threshold, correction=correction,
                                       accept_if_loss_decreases=accept_if_loss_decreases,
                                       correct_every=correct_every, seed=seed).items() if v is not None}
        if bound != "default":
            given["bound"] = bound
        legacy = variant is not None
        if legacy:  # the names used by the research scripts before 1.0 (no estimator check, as before)
            if variant not in _OLD_VARIANTS:
                raise ValueError(f"variant must be one of {sorted(_OLD_VARIANTS)}, got {variant!r}")
            if settings is not None:
                raise ValueError("give settings or variant, not both")
            warnings.warn("variant= is deprecated: use settings=", DeprecationWarning, stacklevel=2)
            settings = _OLD_VARIANTS[variant]
        if settings is not None:
            if settings not in SETTINGS:
                raise ValueError(f"settings must be one of {sorted(SETTINGS)} or None, got {settings!r}")
            need = SETTINGS_ESTIMATOR[settings]
            if not legacy and given.get("estimator", DEFAULTS["estimator"]) != need:
                raise ValueError(f'settings={settings!r} is the published version with estimator={need!r}: give '
                                 f'CorrectorLSTM(estimator={need!r}, settings={settings!r})')
            bad = [k for k in _METHOD_ONLY if k in given]
            if bad:
                raise ValueError(f"{bad} are settings of the method, not of settings={settings!r}")
            chosen = settings
            kw = dict(given, **published)
            if "correction_epoch" in kw:
                kw["detect_epoch"] = kw.pop("correction_epoch") - 1
            if chosen == "nca2024" and "correct_every" in kw:
                kw["correct_every"] = bool(kw["correct_every"])
            object.__setattr__(self, "_impl", PublishedCorrectorLSTM(variant=SETTINGS[chosen], **kw))
            object.__setattr__(self, "settings", chosen)
            return
        if published:
            raise TypeError(f"{sorted(published)} are settings of the published versions: give settings= (and the "
                            f"paper's estimator)")
        self.settings = None
        if "correction_epoch" in given:
            given["write_epoch"] = given.pop("correction_epoch")
        super().__init__("state", "value", **given)

    _epoch_name = "correction_epoch"

    @property
    def correction_epoch(self):
        """the epoch before which the correction runs (the base's ``write_epoch``)"""
        return self.write_epoch

    @correction_epoch.setter
    def correction_epoch(self, value):
        self.write_epoch = value

    # settings= delegates everything to the published version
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
            return f"CorrectorLSTM(estimator={SETTINGS_ESTIMATOR[self.settings]!r}, settings={self.settings!r})"
        default = dict(DEFAULTS, estimator_params={})
        diff = {k: getattr(self, k) for k in DEFAULTS if getattr(self, k) != default[k]
                and not (k == "window" and self._auto_window)}
        return "CorrectorLSTM(" + ", ".join(f"{k}={v!r}" for k, v in diff.items()) + ")"

    def fit(self, series, on_epoch=None):
        """Trains on a 1-D series (at least window + 2 values, + 3 with input "diff"), reads and writes it on the way,
        returns self.
        ``on_epoch``, if given, is called with the number of finished epochs after every epoch."""
        if "_impl" in self.__dict__:
            self._impl.fit(series, on_epoch)
            return self
        return super().fit(series, on_epoch)

    def predict(self, series):
        """One-step forecasts: element t is the forecast of the value that follows series[t], from the input ending
        at t (the first span - 1 values are padded with the first value)."""
        if "_impl" in self.__dict__:
            return self._impl.predict(series)
        return super().predict(series)
