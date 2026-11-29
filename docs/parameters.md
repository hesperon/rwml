# Parameters

Results and the differences from the papers: [benchmarks.md](benchmarks.md).
The estimators of Corrector LSTM: [choosing_an_estimator.md](choosing_an_estimator.md).

## RW-LSTM

`RWLSTM(...)`, then `fit(X, y)` with X `(n, window)` or `(n, window, input_size)` and y `(n,)` or `(n, horizon)`,
then `predict(X)`. After `fit`: `written_data_` (the training inputs after writing), `loss_history_`, `model`.

| parameter | meaning | default |
|---|---|---|
| `data_lr` | correction rate: size of one write step, in units of the data | `0.03` |
| `write_after` | epochs of plain training before writing starts | `10` |
| `epochs` | training epochs (can also be passed to `fit`) | `60` |
| `scaling` | gradient scaling function: `None`, `"relu"`, `"sigmoid"` | `None` |
| `beta` | decay of the per-sample moving average | `0.9` |
| `hidden_size`, `num_layers`, `horizon`, `dropout`, `lr`, `lr_step`, `batch_size`, `seed`, `device` | the LSTM and its training | reference code |

### Defaults and the `reference_code` settings

The defaults of `data_lr`, `write_after` and `epochs` are the values that worked in setup A of [benchmarks.md](benchmarks.md).
`RWLSTM.reference_code()` gives the settings of the authors' reference code, and accepts the same arguments:

```python
from rwml import RWLSTM

model = RWLSTM.reference_code()                     # data_lr=1e-3, write_after=46, epochs=50
model = RWLSTM.reference_code(scaling="sigmoid")    # the sigmoid variant
```

| | `RWLSTM(read="gradient", settings="benchmark")` (the pre-1.0 `RWLSTM()`) | `RWLSTM.reference_code()` |
|---|---|---|
| `data_lr` | 0.03 | 0.001 |
| `write_after` | 10 | 46 |
| `epochs` | 60 | 50 |
| `lr`, `batch_size` | 0.01, 32 | 0.01, 32 |

What a model reads and writes is chosen by `read` and `write`; `settings` only sets a paper's hyperparameter values
and never changes the method. `RWLSTM()` is `RWLSTM(read="residual", write="weight")` (below); the gradient method of
the ICDM 2025 paper is `RWLSTM(read="gradient", write="input")` (`write` follows from `read`; other combinations raise
a `ValueError` that names the allowed ones). Its published values (given keywords override them):

| settings | what it is |
|---|---|
| `RWLSTM(read="gradient", settings="icdm2025")` | the ICDM 2025 paper's stated settings (learning rate 1e-3, batch size 1, LSTM size 20, 50 epochs, correction rate 1e-3, the moving average started at zero); what the paper does not state (RMSprop, dropout 0.2, writing in the last 4 epochs, learning rate / 10 after 40 epochs) is taken from the reference code |
| `RWLSTM(read="gradient", settings="reference")` | the reference code as it runs (learning rate 1e-2, batch size 32, the moving average started at the first squared gradient) |
| `RWLSTM(read="gradient", settings="benchmark")` | the pre-1.0 defaults (the values that worked in the 30-series benchmark; not confirmed, not the paper's) |

`settings` with `read="residual"` raises (there are no published values for it). CorrectorLSTM's published settings
are `"nca2024"`, `"ida2024"` and `"reference"`, each with its paper's estimator (see CorrectorLSTM below).
PastProp-RNN is a separate class, `PastPropLSTM`, with its three variants (below).

Data should be standardised: `data_lr` is in units of the data.

For your own training loop, use `DataWriter`:

```python
from rwml import DataWriter

writer = DataWriter(X.shape, rate=0.03)     # X: torch tensor of all training inputs, idx: indices of the batch
x = X[idx].requires_grad_()
loss_fn(model(x), y[idx]).backward()
X[idx] += writer.step(idx, x.grad)
```

### `RWLSTM()` = `RWLSTM(read="residual", write="weight")`: the confirmed method

`RWLSTM()` is a series estimator, like `CorrectorLSTM`: `fit(series)`, then `predict(series)` (element t is the
forecast of the value after series[t]). It is `ReadWriteLSTM(read="residual", write="weight")` (below) on
the Stage D LSTM. **It writes loss weights, not data:** before epoch `write_epoch` (25), with the weights fixed, the
training targets whose residual (target minus forecast) is farther than `threshold` (2.5) robust sd from the median
residual get loss weight 0 (the robust sd is at least 0.05 x the sd of the training series), and their training
steps are not taken from then on. No value of the series changes. After `fit`: `written_` (the targets given weight
0), `loss_weights_` (one per target series[t], t >= span), `distances_` (|residual - median| per target),
`threshold_` (in units of the series), `corrections_` (the log of the read).

Confirmed on 709 fresh series (602 M4, 107 FRED-MD, 5 seeds; `docs/protocol/rw_lstm.md`, addendum 8): error 1.66%
lower than the same LSTM without it (ratio 0.9834, 95% CI [0.9794, 0.9871]), 1.03% lower than a Huber loss and 0.38%
lower than trimming the targets flagged by the loss gradient. Its gain is a robust-loss result. The other styles of
the protocol (C4, R_tgt, S_epoch, S_instance) did not beat loss trimming and are not options. The gradient method
(the ICDM 2025 method) prints a one-line note once at `fit`; the validated default is `RWLSTM()`.

## ReadWriteLSTM: the shared base

`ReadWriteLSTM(read, write, ...)` is the base of `CorrectorLSTM()` and `RWLSTM()`: one LSTM forecaster
(the Stage D base: input `"diff"`, window max(`season`, 4), hidden 24, lr 0.002982753918930202, dropout 0.2, 100
epochs, batch 1 in time order) that reads its training series once, before `write_epoch`, and writes back.

| `read` | `write` | entry point | defaults |
|---|---|---|---|
| `"state"` (the model's state against its neighbours) | `"value"` (the series value) | `CorrectorLSTM()` | write before epoch 75, threshold 3 MADs |
| `"residual"` (the robust residual of each target) | `"weight"` (loss weight 0) | `RWLSTM()` | write before epoch 25, threshold 2.5 robust sd |

Only these two combinations passed their confirmation; any other raises a `ValueError` that names them. There is no
`schedule=` option: only one write before `write_epoch` has been confirmed (writing every epoch or at every training
step were tested and rejected). The settings `distance`, `estimator`, `estimator_params`, `state`, `correction`,
`bound`, `accept_if_loss_decreases` and `correct_every` belong to read `"state"` and are refused with
`"residual"`.

## CorrectorLSTM

`CorrectorLSTM(...)`, then `fit(series)` with a standardised 1-D series, then `predict(series)` (element t is the
forecast of the value after `series[t]`). How it works and its benchmark: [methods/corrector_lstm.md](methods/corrector_lstm.md).
After `fit`: `corrected_series_`, `written_`, `detected_`, `distances_`, `threshold_`, `corrections_`, `model`.

| parameter | meaning | default |
|---|---|---|
| `hidden_size`, `lr`, `dropout`, `epochs`, `lr_step`, `seed` | the LSTM: units, Adam learning rate (divided by 10 every `lr_step` epochs), dropout, epochs, seed | `24`, `0.002982753918930202`, `0.2`, `100`, `40`, `0` |
| `window` | input values per window; `None`: one seasonal period, max(`season`, 4) | `None` |
| `season` | seasonal period of the series (12 monthly, 24 hourly, ...); `None`: not seasonal (window 4) | `None` |
| `correction_epoch` | the read and write run before this epoch (from 0) | `75` |
| `distance` | `"euclidean"` or `"dtw"` | `"euclidean"` |
| `estimator` | expected states: `"kernel"` (neighbours, flagged steps left out of the second pass), `"sarima"`, `"median"` or a callable | `"kernel"` |
| `input` | `"diff"` (the first differences of the last `window` + 1 values; forecast = last value + output), `"raw"` (the last `window` values) or `"revin"` (the values minus their mean, divided by their sd; forecast = mean + sd x output); the read and write work through the input | `"diff"` |
| `estimator_params` | e.g. `dict(window=4, sigma=0.3)` | estimator defaults |
| `state` | `"cell"` or `"hidden"` | `"cell"` |
| `threshold` | flag when distance > median + threshold x 1.4826 x MAD; `float("inf")`: the plain LSTM | `3.0` |
| `correction` | `"gradient"` (Adam on the value) or `"search"` (steps of 0.1) | `"gradient"` |
| `bound` | new values within the local median +- bound x robust sd and the range of the series; `None`: no bound | `3.0` |
| `accept_if_loss_decreases` | write only if the squared error of the steps that use the value decreases | `True` |
| `correct_every` | `None`: once; an integer e: every e epochs from `correction_epoch` | `None` |

Only the defaults were benchmarked (Stage D of the protocol; until then: `input="raw"`, `window=4`, `hidden_size=12`,
`lr=0.0010405841387027184`, `dropout=0.0`, `correction_epoch=50`).

### Published settings: the published versions

`CorrectorLSTM(estimator=..., settings=...)` gives a published version, unchanged, with its own defaults and settings.
`settings` does not change the method: the estimator must be the paper's (`"sarima"` for `"reference"` and
`"nca2024"`, `"kernel"` for `"ida2024"`; otherwise a `ValueError` names the right call), e.g.
`CorrectorLSTM(estimator="sarima", settings="nca2024")`.

| settings | what | settings of its own (defaults) |
|---|---|---|
| `"reference"` | the reference notebook of the Corrector LSTM papers, bit for bit | `delta_detect` 0.6, `delta_correct` 0.2, `update_value` 0.1, `max_steps` 100000, `estimator` "sarima" with period 12, window 1 |
| `"nca2024"` | Corrector LSTM as the NCA 2024 paper describes it (cell state, Euclidean distance, windows, SARIMA orders by auto_arima) | `window` 1, `delta_detect` 1.2, `delta_correct` 0.2, `update_value` 0.1, `patience` 5, `max_steps` 200, `correction_epoch` 50, `auto_order`, `correct_every` (True: every epoch) |
| `"ida2024"` | Kernel Corrector LSTM (IDA 2024) as this package implemented it until 0.2.0 (LSTM output, DTW, kernel estimate) | `delta_detect` 0.6, `delta_correct` 0.5, `update_value` 0.1, `max_steps` 200, `on_max_iter` "restore", `correction_epoch` 49 |

All published settings: `hidden_size` 12, `lr` 0.01, `dropout` 0.2, `epochs` 100, `lr_step` 40; `estimator` and
`estimator_params` as listed. Their thresholds depend on the scale of the data: standardise the series.
The differences between the notebook and the paper were measured on NAB series (benchmark available on request).
Until 0.2.0 these were `variant="reference"`, `variant="paper"`, `variant="package"` (the default),
`PaperCorrectorLSTM` and `KernelCorrectorLSTM`; those names still work, with a deprecation warning (`preset=` and
`style=`, used before 1.0, were removed in 1.0).

## PastProp-RNN

`PastPropLSTM(variant=...)`, then `fit(series)` with a standardised (or [0, 1]-scaled) 1-D series, then
`forecast(series, start)` (one-step forecasts of `series[start:]`). After `fit`: `corrected_series_` (the training
series as the model wrote it), `model`. `data_lr=0` gives the plain LSTM with the same training.

| parameter | meaning | default |
|---|---|---|
| `variant` | `"epoch"` (deltas added after each epoch), `"instance"` (added as they are computed), `"selective"` | `"instance"` |
| `data_lr` | correction rate: the delta of an input value is `-data_lr` times the gradient of its loss | `1.0` (paper) |
| `wait`, `keep`, `neighbours` | Selective only: epochs without correction, share of deltas kept, neighbours on each side in the ranking | `10`, `0.1`, `2` |
| `window`, `hidden_size`, `lr`, `epochs`, `batch_size`, `dropout`, `seed` | the LSTM and its training (Adam, batches in time order) | paper: `5`, `200`, `1e-3`, `50`, `1`, `0` |

## Window LSTM and its read-write variants (`rwml.experimental`)

Experimental since 1.0: tested and not confirmed (docs/protocol/rw_lstm.md, addenda 4, 6 and 8), no claim. Import
from `rwml.experimental`. The confirmed trimming method is `RWLSTM()` (`read="residual"`, `write="weight"`).

`WindowLSTM(...)`: the last `window` values minus their median in, the next value out (the median is added back),
shuffled batches. `fit(series)`, then `forecast(series, start)`. This is the plain model of the NAB benchmark.

| parameter | meaning | default |
|---|---|---|
| `window`, `hidden_size`, `lr`, `epochs`, `batch_size` | the LSTM and its training (Adam) | `12`, `32`, `3e-3`, `20`, `1` |
| `loss` | `"mse"` or `"huber"` | `"mse"` |
| `dropout`, `shuffle`, `seed` | | `0.2`, `True`, `0` |

`TrimWrite(k=3.5, at=10, ...)`: at epoch `at` the model reads its in-sample residuals and gives loss weight 0, for
the rest of training, to every target whose robust z score is above `k`. `fit(series)`; after it, `trimmed_`.

All three writers take `min_spread` (default `0.05`): the robust standard deviation of the residuals is at least
`min_spread` times the standard deviation of the series. Without it, a model that fits most of a noise-free series
exactly has a spread near zero and treats almost every residual as far. `min_spread=0` gives the behaviour before
0.2.0.

`RollbackWrite(k=3.5, rollback=2, gate=True, ...)` and `PatienceWrite(k=3.5, q=0.9, max_patience=16, ...)` write at
forecast time. `fit(series, n_val)` trains on `series[:-n_val]` and uses the last `n_val` values to set the threshold
(median plus `k` robust standard deviations of the absolute residuals) and, for RollbackWrite, the gate; for
PatienceWrite the patience (`q` quantile of how long the model's past departures lasted before the series came
back). `forecast(series, start)` then writes live from the end of the training part: every forecast is made from the
series as the model has written it; `written_series_` holds that series. `series` must begin with the series given
to `fit`. After `fit`: `threshold_`, `gate_open_` (RollbackWrite), `patience_`, `return_times_` (PatienceWrite).
After `forecast`: `episodes_`, the start of every write episode (rolled-back writes leave no trace in
`written_series_`).
