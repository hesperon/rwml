# Changelog

1.0.0 is the first public release (PyPI and github.com/hesperon/rwml). The entries below it are pre-release
development versions, kept as a record.

## 1.0.0 (2026-11-29)

First public release of rwml: Read-Write Machine Learning for time series (weights and training data change together,
in one training run). Release notes with what is confirmed and the known limits: `docs/release_notes_1.0.md`.

- **Methods are named by what they read and write** (API change before the release): `RWLSTM(read="residual",
  write="weight")` (the default, `RWLSTM()`; internally "Trim"), `RWLSTM(read="gradient", write="input")` (the ICDM
  2025 method, experimental, warns once at fit), `CorrectorLSTM(read="state", write="value")` (the default);
  `ReadWriteLSTM(read, write)` (was `detector`). `write` follows from `read`; other combinations raise and name the
  allowed ones.
- `settings=` replaces `preset=`: published hyperparameter values only ("icdm2025", "reference", "benchmark" for
  `RWLSTM(read="gradient")`; "nca2024", "reference" with `estimator="sarima"` and "ida2024" with `estimator="kernel"` for
  `CorrectorLSTM`). It never changes the method: a mismatched estimator or read raises. `preset=` and `style=` are
  removed. All published settings still reproduce their stored outputs bit for bit (tests).
- Examples fixed: four synthetic examples used keywords that no longer applied (`delta_detect`, `detect_epoch`,
  `data_lr` without the gradient method) or the old `rwml.TrimWrite` import; they now use the 1.0 calls.
- Everything of 1.0.0rc1 below, unchanged in behaviour except the names above.
- Confirmations behind 1.0 (batched research trainer, pre-registered, Holm-corrected; error reduction of `RWLSTM()`
  against the same LSTM without writing): injected faults 42.67% (631 series), BDG2 10.32% and, on a second fresh draw, 9.74%
  (300 meters each), LEAD 1.0 8.38% (164 meters), M4 + FRED-MD 1.66% (709 series). Largest single gains: 94.9% (FRED-MD
  T40, injected faults) and 93.1% (a real BDG2 meter).
- Known limits listed in the release notes (stuck values; ARIMA still ahead of `RWLSTM()` alone on building
  meters; writes are for the model that makes them).
- The scale guard for `RWLSTM()` was tested on the second BDG2 draw and is not adopted (too few meters to test it); it stays a
  documented candidate.

## 1.0.0rc1 (release candidate, 2026-11-28; local tag only, not released)

- **`rwml.bench.reproduce`**: the batched research trainers that produced every confirmed number (Trim, the twin, the
  RW-LSTM styles and the improved CorrectorLSTM), copied verbatim, with one command per confirmation (`staged`,
  `rwlstm`, `lead`, `bdg2`, `bdg2b`) that regenerates its numbers from the raw data and the pre-registered series lists.
  Checked: bit-identical to the research scripts; the LEAD twin run regenerated with zero difference on 164 series.
- **Removed from the package: the research rerun command** (`python -m rwml.bench corrector_lstm --stage ...`). It
  planned calls into research scripts that the package does not ship; it now lives in the research repository
  (`scripts/bench_runner.py`). `rwml.bench.reproduce`, the leaderboard, `rwml.bench.results` and
  `rwml.bench.release` stay. The leaderboard reads its list of finished methods from `rwml/bench/methods.json`.
- README: a list of known limits (stuck values first).
- **`rwml.combine`**: the average of one-step forecasts (the Trim + ARIMA recipe confirmed on BDG2).
- Every published number names its trainer; `RWLSTM` fits one series at a time and gives close but not identical
  single-series results.
- Read-Write Machine Learning leads the README; PastProp-RNN is cited as KDD MiLeTS 2020 (arXiv extended version).

## 0.4.0 (prepared 2026-11-28; local, not released)

- **`RWLSTM()` is now the confirmed style Trim** (`style="trim"`), the configuration confirmed on M4 + FRED-MD, LEAD and
  BDG2. The published RW-LSTM (ICDM 2025) is `RWLSTM(preset="icdm2025")` (or `"reference"`); the pre-1.0 default
  values are `preset="benchmark"`. Published RW-LSTM keywords given without a preset raise a `TypeError` that names
  the presets.
- **Window writes moved to `rwml.experimental`** (`WindowLSTM`, `TrimWrite`, `RollbackWrite`, `PatienceWrite`): tested,
  not confirmed, no claim. `rwml.WindowLSTM` and the others raise an `AttributeError` that names the new place.
- **BDG2 confirmation** (300 building meters never used): Trim 10.32% lower error than the same LSTM without it;
  Trim averaged with ARIMA 3.99% lower than ARIMA (3.18% without 4 zero-scale meters).
- README: which call reproduces which paper; Kernel Corrector LSTM's later rechecks (no confirmed gain); PastProp
  shipped with no claim (its pilot showed no gain).

- **`RWLSTM(style="trim")` confirmed on real faults:** LEAD 1.0, 164 commercial building meters (hourly
  electricity, labelled anomalies left in the data), 8.38% lower error than the same LSTM without it [6.38%,
  10.51%], 13.24% on the 44 meters with faults in training (`docs/protocol/lead_confirm.md`, addendum 3), with the
  settings frozen from M4. The docstring states the confirmed scope.

- **`ReadWriteLSTM(detector, write)`: one shared base** for the read-write LSTMs (`rwml.read_write_lstm`), on the
  Stage D LSTM. Confirmed combinations only: `detector="state", write="value"` (`CorrectorLSTM()`, which is now
  built on it, with bit-identical results) and `detector="residual", write="weight"` (below). Any other combination
  raises a `ValueError` that names the confirmed ones. No `schedule=` option: only one write before `write_epoch` is
  confirmed.
- **`RWLSTM(style="trim")`**, the read-write style confirmed on 709 fresh series (`docs/protocol/rw_lstm.md`,
  addendum 8): it writes loss weights (weight 0 for targets with a far residual), not data; error 1.66% lower than
  the same LSTM without it (ratio 0.9834 [0.9794, 0.9871]) and 0.38% lower than gradient-flagged loss trimming. A
  series estimator (`fit(series)`, `predict(series)`), checked against the trainer of the confirmed runs
  (`tests/test_read_write_lstm.py`). `RWLSTM()` and its presets are unchanged (the published ICDM 2025 version).
- Website export: `reduction_pct` = 100 (1 - (MASE + 0.01) / (MASE of the twin + 0.01)), how much lower the error is
  with writing; `gain_pct` is how much higher the error is without writing.
- **New `CorrectorLSTM()` defaults: the Stage D base.** `input="diff"` (the first differences of the window;
  forecast = last value + output), `window=None` (one seasonal period, max(`season`, 4); new argument `season`, None
  = not seasonal, window 4), hidden 24, lr 0.002982753918930202, dropout 0.2, correction before epoch 75; the read
  and write are unchanged. Confirmed on 675 fresh series (protocol addenda 8 and 9): the base LSTM's error is 63%
  lower than the Stage C default's, and CorrectorLSTM on it beats the same base with writing off by 0.17% (0.9983
  [0.9973, 0.9991]). The old defaults: `CorrectorLSTM(input="raw", window=4, hidden_size=12,
  lr=0.0010405841387027184, dropout=0.0, correction_epoch=50)`. Other inputs: `"raw"`, `"revin"` (the window minus
  its mean, divided by its sd).
- **`RWLSTM(preset=...)`**: `"icdm2025"` (the paper's learning rate and batch size, the moving average started at
  zero, the rest from the reference code) and `"reference"` (the reference code as it runs). Given keywords override
  the preset. `RWLSTM()` and `RWLSTM.reference_code()` are unchanged.
- Statistical baselines (naive, seasonal naive, ETS, Theta, ARIMA) in the benchmark and the leaderboard.

## 0.3.0 (2026-11-26; local, never released)

- **One class, new defaults.** `CorrectorLSTM()` is now the method chosen and confirmed by the pre-registered
  protocol (`docs/protocol/corrector_lstm.md`): windows of 4 values, the cell state, kernel smoothing of the
  neighbouring states without the flagged ones, a robust threshold (3 MADs), a new value found by gradient within a
  local bound, written only if the training error of the steps that use it goes down, once before epoch 50. On 441
  unseen series: test error ratio 0.9932, 95% CI [0.9910, 0.9953], against the same LSTM with writing off
  (`docs/benchmarks/corrector_lstm.md`). Settings: `distance`, `estimator`, `state`, `threshold`, `correction`,
  `bound`, `accept_if_loss_decreases`, `correct_every`, `correction_epoch` and the LSTM settings.
- **Presets for the published versions:** `preset="reference"` (the notebook, bit for bit), `"nca2024"` (the NCA
  2024 paper, formerly `variant="paper"` / `PaperCorrectorLSTM`), `"ida2024"` (Kernel Corrector LSTM, formerly the
  default `CorrectorLSTM()` / `KernelCorrectorLSTM`). The old names still work, with a DeprecationWarning; the
  presets give bit-identical results to 0.2.0 (`tests/test_corrector_method.py`).
- `rwml.bench`: raw results loader (`rwml.bench.results`), rerun command (`python -m rwml.bench corrector_lstm
  --stage C`), leaderboard (`docs/leaderboard.md`), release asset of the raw results, website export
  (`site_export/`). Extra: `pip install "rwml[bench]"`.
- `rwml.estimators.kernel_excluding`.

## 0.2.0 (2026-11-18)

- **Changed default:** the default estimator of `CorrectorLSTM` is now `"kernel"` (Kernel Corrector LSTM), with its
  thresholds 0.6 / 0.5 and `on_max_iter="restore"`. `CorrectorLSTM()` no longer needs statsmodels and is the same
  as `KernelCorrectorLSTM()`. For the method of the original Corrector LSTM paper, the default until 0.1.2, pass
  `estimator="sarima"`.
- Results on real series (M4 Monthly, pre-registered) in `docs/benchmarks.md`: Kernel Corrector LSTM confirmed
  (better on 24 of 30 series, median error 5% lower); Corrector LSTM with `"sarima"` and RW-LSTM not confirmed.
- `"median"` estimator: from experimental to beta, with its results on the real series.
- RW-LSTM is marked experimental: on 30 M4 Monthly series drawn at random it was worse than the plain LSTM on 25,
  with a median error 38% higher.
- A test of whether the plain model can tell where rwml will gain: no measure passed.
- Scripts of the M4 runs in `scripts/`, pre-registrations and per-series results in `docs/`.
- Wording: rwml is described by what the model does (it changes its own training data while it learns, deciding what
  to write from its own internal state). Test conditions are named setup A, B and C and described only in
  `docs/benchmarks.md`.

## 0.1.2 (2026-11-17)

- README shortened: what it is, install, quickstart, what to expect, citation, licence. Detailed results, setup and
  the differences from the papers moved to `docs/benchmarks.md`, parameters to `docs/parameters.md`.
- The PyPI publishing workflow is named `release.yml`. No change to the code.

## 0.1.1 (2026-11-17)

- `RWLSTM.paper()` is renamed `RWLSTM.reference_code()`: its settings are those of the reference code, not of the
  paper. There is no paper preset, because the paper does not state every setting.
- `KernelCorrectorLSTM` is a class (a subclass of `CorrectorLSTM`).
- Clear errors for invalid input: NaN or infinite values, wrong shapes, unknown `scaling` or `estimator`,
  `delta_correct` above `delta_detect`, `predict` before `fit`, constant series in `standardize`.
- README: install from PyPI; RW-LSTM result on seeds never used for tuning; every known difference from the papers
  listed; statement that the published figures were not reproduced.
- The RW-LSTM slow test runs on fresh seeds.

## 0.1.0 (2026-11-17)

RW-LSTM, Corrector LSTM and Kernel Corrector LSTM.

- RW-LSTM: `RWLSTM`, `DataWriter`, `LSTMForecaster`, `make_windows`, `standardize`.
- Defaults set to the values that work on noisy inputs; `RWLSTM.paper()` gives the original settings.
- Corrector LSTM: `CorrectorLSTM` (needs `statsmodels`).
- Corrector LSTM: `estimator` hyperparameter (`sarima`, `kernel`, experimental `median`, or a callable), `on_max_iter`, `KernelCorrectorLSTM`; thresholds renamed `delta_detect` / `delta_correct`.
