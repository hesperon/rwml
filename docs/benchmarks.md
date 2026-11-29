# Results, setup and differences from the papers

> Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

**Results in this package come from our own protocols, not from the papers' runs:** they use different data and splits
than the papers, so the papers' figures are not directly comparable. The implementations follow the
papers and the authors' reference code; every known difference is listed below. All results on this page are
measured on one synthetic example.

- [Setup](#setup)
- [RW-LSTM: results](#rw-lstm-results) and [differences from the paper](#rw-lstm-differences-from-the-paper)
- [Corrector LSTM: results](#corrector-lstm-and-kernel-corrector-lstm-results) and
  [differences from the papers](#corrector-lstm-and-kernel-corrector-lstm-differences-from-the-papers)
- [Running the tests](#running-the-tests)

## Setup

rwml is defined by what the model does, not by a kind of data: the model changes its own training data while it
learns, deciding what to write from its own internal state. The setups below are only the test conditions under
which that was measured. They are described here, in data terms, and referred to by letter everywhere else.

All setups use a sine with period 24 plus Gaussian noise of standard deviation 0.05. That small noise sets the
level of error the series allows for a one-step forecast: a mean squared error of about 0.0025.

| Setup | What is done to the training part | Test part |
|---|---|---|
| **A** | Gaussian noise of standard deviation 0.5 is added to every training value | untouched |
| **B** | isolated values are moved by 3 (spikes): 10% of the values for RW-LSTM, 8% for Corrector LSTM | untouched |
| **C** | nothing; the series has a trend of 0.01 per time step and a sine of amplitude 0.2 (Corrector LSTM only) | untouched |

The model is trained on the training part and judged on the test part, against the same model with the read-write
part switched off ("plain LSTM"), with the same seed.

| | RW-LSTM (gradient, ICDM) | Corrector LSTM |
|---|---|---|
| Series length, training part | 600, 480 | 300, 240 |
| What the changes of setups A and B touch | the inputs only (targets untouched) | the series (inputs and targets) |
| Model input | windows of 8 values | one value |
| Error | mean squared error of one-step forecasts on the test part | the same |
| Seeds of the slow test (setup A) | 200 to 219, never used for any choice | 10 to 29, not used to choose any default |
| Plain LSTM | `RWLSTM(data_lr=0)` | `CorrectorLSTM(delta_detect=float("inf"))` |

**In model terms.** In setup A the plain RW-LSTM model had a test error of 0.016, about six times the level the
series allows: it was held back by its training data, and writing lowered its error. In setup B its error was
0.004, already close to that level, and writing raised it. For Corrector LSTM the same reading has not been checked:
its plain model has a much larger error in every setup.

Numbers are from Linux (CPU). On other platforms they differ in the last digits and the same seed can give a
different result.

## RW-LSTM: results

Measured with `tests/test_behaviour.py` and `examples/rw_lstm_synthetic.py`.

Measured on a synthetic noisy sine (`tests/test_behaviour.py`, `examples/rw_lstm_synthetic.py`):

- **Setup A, out of sample:** on 20 seeds that were never used
  to choose any setting (200 to 219), writing with the default settings lowered the forecast error on clean test
  data on 14 of 20 seeds. Mean squared error 0.0113 against 0.0161 for the plain LSTM (30% lower, median ratio
  0.65); on the worst seed it was 1.9 times the plain LSTM's. The written inputs ended closer to the clean series
  on 20 of 20 (mean distance 0.387 against 0.398). This is `pytest -m slow`, run on Linux.
- **On the seeds used to choose the defaults** (30 to 49) the result was better: 17 of 20 seeds, mean squared
  error 42% lower, and better than random writes of the same size on 17 of 20. Read these as optimistic; the
  comparison with random writes was not repeated out of sample.
- **When it does not help:** in setup B, and with level shifts (parts of the training inputs moved up or down for 20
  time steps), writing did not move the changed points back towards their original values and made the forecast
  worse, at every correction rate tried. Every written
  value moves by about `data_lr` per epoch whatever the size of its gradient, so large isolated errors are not
  repaired.
- **Step size matters:** with the `reference_code` preset (`data_lr=1e-3`, four writing epochs) the data moves by
  at most 0.004 and the forecast is almost the same as the plain LSTM. A rate that is too large hurts.
- **`"sigmoid"` scaling** maps every gradient to a positive number, so all written values drift downwards.
- Apart from the two noisy-input results, the statements in this list come from single exploratory runs on the
  same synthetic sine and are not covered by a test.

## RW-LSTM: differences from the paper

Paper: "Read-write LSTM: A Novel Approach Integrating Backpropagation to Data in LSTM" (ICDM 2025).

- **Published results not reproduced.** The paper's comparison on the M4 and NAB series (wins against LSTM and
  Informer) was not rerun with this package.
- **Hyperparameters.** The paper states learning rate 1e-3, batch size 1, one LSTM layer of size 20, 50 epochs
  and correction rate 1e-3 (`preset="icdm2025"`). The defaults here and the `reference_code` preset use 1e-2 and
  32, as the reference code does.
- **Not stated in the paper, taken from the reference code:** the optimiser (RMSprop with the learning rate
  divided by 10 after 40 epochs), dropout 0.2, the mean squared error loss, the linear layer and ReLU in front of
  the LSTM, and the epoch at which writing starts (the paper calls it user-defined).
- **Gradients are taken from the mean loss of a batch**, so each sample's gradient is divided by the batch size.
  Without scaling this cancels in the normalised step. With `"relu"` or `"sigmoid"` scaling it does not, so those
  variants match the paper only with `batch_size=1`.
- **The step is divided by sqrt(m + eps)**, as in Algorithm 1 of the paper (step 14) and the reference code.
- **The moving average starts at zero**, as in Algorithm 1. The reference code starts it at the first squared
  gradient.
- **Writes are applied after each batch** instead of after each epoch (the paper and the reference code). Each
  sample is visited once per epoch, so the written data is the same.
- **What is written is the windows**, not the series: a time point that appears in several windows gets a
  separate value in each. Targets are not written.

## Corrector LSTM and Kernel Corrector LSTM: results

Measured with `tests/test_behaviour_corrector.py` and `examples/corrector_lstm_synthetic.py`. All estimators side by
side: [choosing_an_estimator.md](choosing_an_estimator.md).

Measured on a synthetic noisy sine (`tests/test_behaviour_corrector.py`, `examples/corrector_lstm_synthetic.py`):

- **Noisy series:** with Gaussian noise on the training series, correction lowered the forecast error on clean
  test data. `"sarima"`: on 19 of 20 seeds, mean squared error 0.0484 against 0.0691 for the plain LSTM, corrected
  series closer to the clean one on 18 of 20. `"kernel"`: on 20 of 20 seeds, 0.0562 against 0.0691, closer on 20
  of 20. All estimators: [Choosing an estimator](choosing_an_estimator.md).
- **Clean series with a trend:** the Kernel Corrector LSTM paper shows a series without outliers that the method
  changed anyway, after which the model failed to capture it. It wins more often than the LSTM on M4 Monthly but
  loses by more when it loses.
- **When it does not help:** with spikes in the training series (`"sarima"`) the forecast got worse on all five seeds at all
  three thresholds tried (by 7% to 450%). Most spikes are flagged and changed, but so are many clean values (at
  threshold 0.6 about 40% of the series is flagged), and the corrected series ends farther from the clean one.
- **Real series from the reference repository** (`Twitter_volume_IBM`, first 500 values, one seed): the one-step
  error was 2% to 6% lower than the plain LSTM across thresholds 0.6 to 1.4. The much larger gain shown in the
  reference README was not reproduced; it is computed with predictions shifted by one step.
- The spike result and the real-series result come from single exploratory runs and are not covered by a test.

## Corrector LSTM and Kernel Corrector LSTM: differences from the papers

Papers: "Corrector LSTM: built-in training data correction for improved time-series forecasting" (Neural Computing
and Applications, 2024) and "Kernel Corrector LSTM" (arXiv:2404.18273).

- **Published results not reproduced.** The comparisons of both papers on the M4 and NAB series were not rerun
  with this package. On the one real series tried, the gain was far smaller than the reference repository shows
  (see above).
- **One correction pass.** The Corrector LSTM paper describes a cycle (correct, retrain, repeat until the distance
  is below the threshold) within 50 epochs. Here, as in the reference notebook, there is one detection epoch (48)
  and one correction epoch (49) in 100 epochs.
- **The SARIMA does not forecast.** The paper describes a SARIMA fitted in one epoch that forecasts the states of
  the next. Here, as in the reference code, it is fitted to the states of the detection epoch and its in-sample
  one-step predictions of those same states are used, both for detection and, one epoch later, as the target of
  the correction.
- **No memory between time steps.** With one value per input and a fresh state for every sample, the state depends
  only on the current input. This is how the reference code and the paper's setup (input sequences of length 1)
  work.
- **The "cell states" are the output of the LSTM**, as in the reference code, not the internal cell state.
- **The distance is dynamic time warping** over the points (unit index, state value), as in the reference code; the
  Corrector LSTM paper describes it as Euclidean.
- **SARIMA orders are fixed** at (1, 0, 1)(2, 1, 2) with the LSTM size as period. The paper selects them with
  `auto_arima`.
- **Rules of the correction search taken from the reference code:** the first three time steps are never
  corrected; a flagged input is left alone if its distance in the correction epoch is already below
  `delta_detect`; the search starts downwards, turns around when the distance grows, and shrinks its step to 0.01
  (whatever `update_value` is) when a distance repeats.
- **A search that stops early keeps the last value it tried.** The reference code means to restore the original
  value there, but its saved value is a view of the input, so the last value tried is what it trains on. Restoring
  the original value instead leaves almost every input unchanged.
- **The search is bounded** by `max_steps` (200); the reference loop has no bound. A search that reaches the bound
  follows `on_max_iter`: the last value tried for `"sarima"`, the original value for `"kernel"`, as the Kernel
  Corrector LSTM paper says.
- **Kernel Corrector LSTM:** the paper gives neither the window nor sigma (the defaults here were calibrated, see
  [Choosing an estimator](choosing_an_estimator.md)), prints
  the kernel without the minus sign in the exponent (a Gaussian kernel is used), and does not say how the window is
  handled at the ends of the series (it is cut off here). The paper tunes the learning rate and batch size for
  each series; here they are fixed at 0.01 and 1. No reference code for Kernel Corrector LSTM was available to
  compare with.

## Real series: M4 Monthly, pre-registered

The design was written and committed before any M4 series was loaded
([showcase_preregistration.md](showcase_preregistration.md)); nothing in it was changed afterwards. Every series
with its measures and ratios: [showcase/results.md](showcase/results.md). Code: `scripts/download_m4.py`,
`scripts/showcase.py`.

**Data.** M4 Monthly from the Monash repository on Zenodo (doi 10.5281/zenodo.4656480, CC BY 4.0). Candidates:
series with at least 300 observations and no missing values, excluding the first 250 series of the file (the papers
used the first 199). 16637 candidates. Each series is cut to its last 300 observations, 240 for training and 60 for
testing, and standardised with the training part.

**Selection.** Three measures are computed on the training part only, from a classical decomposition with period
12: the noise share (variance of the remainder against seasonal plus remainder), the outlier share (remainder points
flagged by a Hampel filter) and the trend share (variance of the trend against the series). Three sets of 30 series
were drawn with a fixed random generator:

| Set | Rule | Candidates matching |
|---|---|---|
| noisy (the pre-registered set of the README) | noise share 0.25 to 0.60, outlier share at most 2%, trend share at most 0.5 | 85 |
| outlier-heavy | outlier share at least 5% | 1917 |
| typical (the random set of the README) | none: 30 candidates at random | 16637 |

The rule of the noisy set comes from the synthetic results above: it describes the kind of series on which rwml
had gained before. No series was removed or replaced after the draw (one series is in two sets by chance, so there
are 89 series).

**Settings.** Package defaults, nothing tuned on M4, seeds 0 to 4. Error: mean squared error of one-step forecasts
on the 60 test values. Ratio: mean error of the method over the 5 seeds divided by that of the plain LSTM. No fit
failed. When this was run the default estimator of `CorrectorLSTM` was `"sarima"`.

**Bar, noisy set only:** a method is confirmed if it is better on at least 20 of the 30 series and its median
ratio is at most 0.95. `"median"` was reported only.

| Set | Method | Better on | Median ratio | Best | Worst | Bar |
|---|---|---|---|---|---|---|
| noisy | RW-LSTM (gradient, ICDM) | 17 of 30 | 0.94 | 0.49 | 1.37 | not confirmed |
| noisy | Corrector LSTM, `"sarima"` | 12 of 30 | 1.03 | 0.52 | 1.21 | not confirmed |
| noisy | Kernel Corrector LSTM | 24 of 30 | 0.95 | 0.74 | 1.12 | confirmed |
| noisy | Corrector LSTM, `"median"` | 24 of 30 | 0.86 | 0.51 | 1.17 | reported only |
| outlier-heavy | RW-LSTM (gradient, ICDM) | 17 of 30 | 0.94 | 0.51 | 2.24 | |
| outlier-heavy | Corrector LSTM, `"sarima"` | 18 of 30 | 1.00 | 0.45 | 1.72 | |
| outlier-heavy | Kernel Corrector LSTM | 18 of 30 | 0.99 | 0.60 | 1.72 | |
| outlier-heavy | Corrector LSTM, `"median"` | 17 of 30 | 0.96 | 0.44 | 1.44 | |
| typical | RW-LSTM (gradient, ICDM) | 5 of 30 | 1.38 | 0.54 | 3.64 | |
| typical | Corrector LSTM, `"sarima"` | 14 of 30 | 1.00 | 0.78 | 1.12 | |
| typical | Kernel Corrector LSTM | 13 of 30 | 1.00 | 0.80 | 1.03 | |
| typical | Corrector LSTM, `"median"` | 16 of 30 | 1.00 | 0.75 | 1.15 | |

- **Kernel Corrector LSTM met the bar, narrowly:** its median ratio is 0.946 against a bar of 0.95. The gain is
  small but consistent, and on typical series it changes almost nothing. This is why `"kernel"` is the default
  estimator since 0.2.0.
- **RW-LSTM (gradient, ICDM), `RWLSTM(read="gradient")`, is marked experimental** (not `RWLSTM()`): on typical series it was worse than the plain LSTM on 25 of 30, with a median
  error 38% higher.
- **Limits.** One draw of 30 series per set, one-step forecasts, one data set. The 60 test values of each series
  are the only held-out data. The settings of Kernel Corrector LSTM were fixed before the run and are unchanged,
  but it was made the default after these results were seen, on these same series.

## Can the plain model tell where rwml will gain?

Pre-registered before the results above were looked at
([diagnostic_preregistration.md](diagnostic_preregistration.md)); result:
[diagnostic/stage1.md](diagnostic/stage1.md); code: `scripts/diagnostic.py`.

Three measures were taken from the plain model and the training part of the 89 series: the spread of its validation
error across 5 seeds, its validation error against a naive forecast, and the disagreement of its hidden states with
their kernel-smoothed estimate. A measure had to reach a rank correlation of 0.30 with the gain, and a difference of
0.05 in median ratio between the 30 highest and 30 lowest series, for at least two of the three methods.

**No measure passed.** State disagreement predicted the gain of RW-LSTM only (correlation +0.38); the other eight
correlations were between -0.24 and +0.22. The confirmation stage was not run. There is at present no tested way to
tell from the plain model where rwml will gain.

## Running the tests

```bash
pip install -e .[dev]
pytest              # unit tests and a quick behaviour check
pytest -m slow      # 20-seed behaviour tests (RW-LSTM 1 minute, Corrector LSTM about half an hour)
```
