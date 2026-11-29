# CorrectorLSTM

> This page records the Stage C benchmark of the 0.3.0 CorrectorLSTM defaults (441 series, error 0.68% lower than the same LSTM with writing off). The 1.0 defaults were refined afterwards (Stage D; docs/parameters.md) and confirmed on 675 fresh series: 0.17% lower [0.09%, 0.27%] (docs/protocol/corrector_lstm.md, addenda 8 to 10); with 5% injected faults in training, 22.63% lower [20.57%, 24.78%] (docs/protocol/winning_story.md). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

`rwml.CorrectorLSTM` is an LSTM forecaster that reads its own states once during training and writes new values into
its copy of the training series where a state does not fit its neighbours. The idea comes from Corrector LSTM
(Baghoussi, Soares, Mendes-Moreira, Neural Computing and Applications 36, 2024) and Kernel Corrector LSTM (Tuna,
Baghoussi, Soares, Mendes-Moreira, Advances in Intelligent Data Analysis XXII, IDA 2024). The defaults below were
designed and chosen on one set of series and confirmed once on another
([protocol](../protocol/corrector_lstm.md), [benchmark](../benchmarks/corrector_lstm.md)).

```python
from rwml import CorrectorLSTM, standardize

z, mu, sd = standardize(series, n_fit=350)
m = CorrectorLSTM(season=12).fit(z[:350])  # the confirmed defaults; season: 12 for monthly data, None if none
forecast = m.predict(z[349:-1])           # forecast[t]: the value after z[349 + t]
m.written_, m.corrected_series_           # what was written
CorrectorLSTM(threshold=float("inf"))     # writing off: the plain LSTM, for comparison
```

## How it works

1. **Learn.** An LSTM (hidden size 24, one layer) reads the first differences of the last `window` + 1 values and
   forecasts the next value (the last value plus its output). The window is one seasonal period, at least 4 (`season`:
   12 for monthly, 24 for hourly data; without a season, 4). It trains on the training series with batch 1, Adam
   (learning rate 0.00298, divided by 10 every 40 epochs), dropout 0.2, for 100 epochs. The series you pass is copied;
   it is never modified. (Until the Stage D confirmation the defaults were raw windows of 4 values, hidden 12, lr
   0.00104, no dropout, correction before epoch 50: `CorrectorLSTM(input="raw", window=4, hidden_size=12,
   lr=0.0010405841387027184, dropout=0.0, correction_epoch=50)`.)
2. **Read** (once, before epoch 75). For every training window the model computes its cell state after the last
   value. The expected state of a window is a Gaussian-kernel average of the states of its 2 neighbours on each side
   (weights fall with the distance between states). Windows whose Euclidean distance to the expected state is above
   median + 3 x 1.4826 x MAD of all distances are flagged; the expected states are then computed again without the
   flagged windows (so a glitch does not pull its neighbours' expectations), and the windows are flagged again.
3. **Write.** For the last value of each flagged window the model looks for the value that brings the cell state to
   the expected state (through the differencing of the input): 100 steps of Adam (learning rate 0.05) on that value, keeping the value with the smallest
   distance. The new value is kept within a local bound: the median of the 10 nearest unflagged values +- 3 robust
   standard deviations (at least 0.05), and within the range of the series. It is written only if the summed squared
   error of the training steps that use the value (as input or as target) goes down.
4. **Learn on.** Training continues from the same weights on the written series (inputs and targets).

Where nothing is flagged or nothing passes the loss check, the model is exactly the plain LSTM with the same seed.
After `fit`: `corrected_series_`, `written_`, `detected_`, `distances_`, `threshold_`, `corrections_` (every flagged
value with its state, expected state, bound, proposed value, losses before and after and the outcome) and `model`.

## Hyperparameters

| parameter | default | options |
|---|---|---|
| `hidden_size` | 24 | LSTM units |
| `lr` | 0.002982753918930202 | Adam learning rate (betas 0.9, 0.98), divided by 10 every `lr_step` epochs |
| `lr_step` | 40 | |
| `dropout` | 0.2 | on the last hidden state |
| `window` | `None` | `None`: one seasonal period, max(`season`, 4); or an integer: input values per window |
| `season` | `None` | the seasonal period of the series (e.g. 12 monthly, 24 hourly, 4 quarterly); `None`: not seasonal, so the window is 4 |
| `input` | `"diff"` | `"diff"`: the window first differences of the last window + 1 values, forecast = last value + output; `"raw"`: the last window values (the Stage C default); `"revin"`: the window values minus their mean, divided by sqrt(variance + 1e-5), forecast = mean + sd x output (tuned in Stage D, not selected) |
| `epochs` | 100 | |
| `seed` | 0 | |
| `correction_epoch` | 75 | the read and write run before this epoch (counted from 0) |
| `distance` | `"euclidean"` | `"dtw"` (dynamic time warping of the two state vectors) |
| `estimator` | `"kernel"` | kernel smoothing of the neighbouring states, flagged steps left out of the second pass (`estimator_params`: `window`=4, `sigma`=0.3); `"sarima"` (needs statsmodels), `"median"`, or a callable H (steps x units) -> H' |
| `state` | `"cell"` | `"hidden"` (the output h_t) |
| `threshold` | 3.0 | robust z: flagged when distance > median + threshold x 1.4826 x MAD; `float("inf")` writes nothing |
| `correction` | `"gradient"` | `"search"`: steps of 0.1 in the direction that brings the state closer, stopping after 5 steps without a new minimum or below the median distance |
| `bound` | 3.0 | local bound in robust sd; `None`: no bound |
| `accept_if_loss_decreases` | True | False writes every proposed value |
| `correct_every` | None | None: once; an integer e: again every e epochs |

**Only the defaults were benchmarked.** The other options are there to study the method; none of them has a result
on the benchmark, and none was changed after the benchmark (the post-hoc analysis below did not touch any default).

## Presets: the published versions

| call | what it reproduces |
|---|---|
| `CorrectorLSTM(estimator="sarima", settings="reference")` | the reference notebook of the papers, bit for bit (tests against the notebook itself: `tests/test_corrector_variants.py`) |
| `CorrectorLSTM(estimator="sarima", settings="nca2024")` | Corrector LSTM as the NCA 2024 paper describes it, where its text differs from the notebook (cell state, Euclidean distance, windows, SARIMA orders by auto_arima, correction in epoch 50) |
| `CorrectorLSTM(estimator="kernel", settings="ida2024")` | Kernel Corrector LSTM (IDA 2024) as this package implemented it until 0.2.0 (LSTM output, DTW, kernel estimate, thresholds 0.6 / 0.5) |

Each preset has its published defaults and settings (`delta_detect`, `delta_correct`, `update_value`, ...;
[parameters](../parameters.md)). They are kept for reproducibility and comparison, not as alternatives to the method.

## Benchmark

On the meta-test of the protocol: 441 series never used for any design or tuning choice (30 NAB, 300 M4, 50 per
frequency, 111 NN5), last 500 values, 70 / 10 / 20 split, one-step forecasts, MASE, 5 seeds. Ratio: geometric mean
over series of (test MASE + 0.01) of CorrectorLSTM over the same LSTM with writing off at the same configuration;
95% CI by resampling series within benchmarks. Better / tied / worse: Diebold-Mariano test per series, 5%.

| | series | ratio [95% CI] | better / tied / worse |
|---|---|---|---|
| **all** | 441 | **0.9932 [0.9910, 0.9953]** | 131 / 238 / 72 |
| NAB | 30 | 0.983 | 4 / 24 / 2 |
| M4 | 300 | 0.992 | 120 / 125 / 55 |
| NN5 | 111 | 1.000 | 7 / 89 / 15 |

This is the pre-registered result (addendum 7 of the protocol): ratio below 1 and the upper end of the 95% CI below 1,
passed (97.5% CI [0.9906, 0.9956]). Test error is 0.68% lower on average; there is no gain on NN5.

The published presets on the same series (seed 0; ratio to the same LSTM; above 1: higher error):

| preset | ratio [95% CI] | better / tied / worse | training values written |
|---|---|---|---|
| `reference` | 1.290 [1.233, 1.351] | 80 / 130 / 231 | 31.3% |
| `nca2024` (auto_arima off, protocol addendum 3) | 1.262 [1.208, 1.320] | 79 / 145 / 217 | 10.6% |
| `ida2024` (run after Stage C, outside the pre-registered comparison) | 1.263 [1.209, 1.321] | 82 / 141 / 218 | 11.3% |

CorrectorLSTM itself writes 2.0% of the training values on average.

The full benchmark page has every comparison (per-series tuning, the writing-off twin), the ranking against the
baselines, results per dataset, efficiency and the known limitations: [benchmarks/corrector_lstm.md](../benchmarks/corrector_lstm.md).
A forecast without a model (repeating the last value) has 29% lower average error than the LSTM on these series and
beats it on most M4 yearly, quarterly, monthly, weekly and daily series, where the test values leave the training
range (the LSTM wins on M4 hourly, NAB and NN5). CorrectorLSTM improves the LSTM it is built on; it does not fix an
LSTM that cannot extrapolate a trend.

Standard statistical forecasters are much stronger still on these series: ETS, Theta and ARIMA (fitted on the
training part, parameters then fixed; added after Stage C, protocol addendum 8) have 51% to 54% lower average
test error than the LSTM (M4: about 65% lower, NN5: about 21% lower; NAB: 9 to 12% higher) and rank first to
third of 12 entries; CorrectorLSTM ranks sixth. Stage D of the protocol improves the base model before CorrectorLSTM
is promoted.

### Stage D: a stronger base, confirmed on fresh series

After Stage C the base LSTM was improved on meta-train (protocol addenda 8 and 9): differenced input (`input="diff"`),
a window of one seasonal period, hidden 24, lr 0.00298, dropout 0.2. CorrectorLSTM on that base, with the method
unchanged (level writes, correction before epoch 75), was confirmed once on 675 series never used before (609 new
M4 series, 66 Melbourne Pedestrian Counts series: City of Melbourne Pedestrian Counting System, CC BY 4.0, via the Monash archive, Zenodo 4656626), 5 seeds (`../protocol/corrector_lstm_default/stageD/confirm/`):

| comparison | ratio [95% CI] | better / tied / worse |
|---|---|---|
| CorrectorLSTM vs the same base with writing off (pre-registered) | **0.9983 [0.9973, 0.9991]**, passes | 58 / 575 / 42 |
| the Stage C pair again (CorrectorLSTM vs LSTM, raw input, window 4) | 0.9938 [0.9923, 0.9952] | 282 / 287 / 106 |
| the new base vs the Stage C base | 0.371 [0.344, 0.400] | 439 / 201 / 35 |
| the new base vs naive / Theta / ETS / ARIMA | 0.731 / 0.991 / 1.068 / 1.109 | |

The new base cuts the error of the old one by 63%, beats naive and seasonal naive and ties Theta, but stays 7 to
11% behind ETS and ARIMA (leaderboard: ARIMA, ETS, Theta, then CorrectorLSTM, then the base LSTM).

**Most of the accuracy gained since Stage C comes from the base, not from writing.** On this base, writing adds
0.17% on average (ratio 0.9983); per series the gain ranges from -2.3% (worst) to +24.5% (best), post-hoc. Since
the Stage D confirmation these are the package defaults (`input="diff"`, `window=None` = one seasonal period with
`season=`, hidden 24, lr 0.00298, dropout 0.2, correction before epoch 75, the read and write unchanged).

### Distribution of the gain (post-hoc)

**Post-hoc:** described after the pre-registered result was known, to see where the gain comes from; nothing here was
used to change the method. Gain of a series = log(error of the LSTM / error of CorrectorLSTM), shown as a percentage.

- Worst series **-3.6%** (higher error), best **+27.5%**. No series loses more than 5%; 20 gain more than 5%, 4 more
  than 10%. Median gain 0.0% (10th percentile -0.5%, 90th +2.2%).
- By share of training values written (known when training ends):

| share written | series | mean gain [95% CI] | median gain | better / tied / worse |
|---|---|---|---|---|
| 0 | 51 | 0.00% | 0.00% | 0 / 51 / 0 |
| (0, 2%] | 195 | +0.17% [+0.07, +0.28] | 0.00% | 41 / 121 / 33 |
| (2, 5%] | 160 | +1.08% [+0.66, +1.57] | +0.39% | 74 / 52 / 34 |
| above 5% | 35 | +2.71% [+1.36, +4.40] | +0.87% | 16 / 14 / 5 |

- The largest gains were on series with isolated spikes or level jumps in the training part (NAB server metrics, M4
  weekly, quarterly and daily); the largest losses (-1.6% to -3.6%) on smooth M4 series where the written values changed
  nothing useful, or where the test level lies outside anything in training.

Details and figures: `docs/protocol/corrector_lstm_default/stageC_posthoc/`.

## Known limitations

- **The gain is small and uneven:** 0.68% on average, none on NN5. Compare with the plain LSTM
  (`threshold=float("inf")`) on held-out data before relying on it.
- **Trending series:** where the test values leave the range of the training part, both CorrectorLSTM and the plain
  LSTM are far worse than repeating the last value (benchmark page, Result).
- **Only the defaults were benchmarked.**
- **Missing blocks (runs of zeros) are not written back.** On the synthetic sanity suite of Stage A (a sine of
  amplitude 1 around 3 with noise, 400 training values, three blocks of 3 to 6 zeros, 14 values in all, about 2.9
  scaled units below the clean values; seeds 0 to 2), none of the Stage A candidates for the default brings any of the
  14 values back within 1.0 of the clean value (0 of 14 for every candidate with the kernel estimate, all seeds). The
  kernel estimate weighs neighbouring states by their similarity, so inside a block the neighbouring zeros are the
  expected state: a short block looks like a short level shift, and level shifts are meant to be left alone.

  What restored some of them in Stage A, at the price of writing clean values:

  | design | missing values within 1.0 (of 14) | clean series written |
  |---|---|---|
  | leave-one-out estimate (round 2 candidates) | 3 to 5 | level series: 13 to 21% of the unshifted values |
  | paper choices with a relative threshold, every 10 epochs | 8.7 | 25% |
  | the five default candidates (kernel estimate) | 0 | 0.5 to 0.8% |

  Use a gap filler (interpolation, or a model fitted on the observed values) before fitting when a series has missing
  values coded as zeros or as a constant.
- **Training cost:** one model per series with batch 1; see the efficiency table of the benchmark page.
