# rwml 1.0: release notes

**Read-Write Machine Learning.** A read-write model changes its weights and its training data together, in one
training run, writing whatever helps it learn. rwml 1.0 brings this to time-series forecasting with LSTMs. The main
use case is training data with faults (outages, spikes, stuck values), but the writing is not limited to faults.


## What is in 1.0

Methods are named by what they read and what they write; `settings=` only sets a paper's hyperparameter values.

| call | reads | writes | status |
|---|---|---|---|
| `RWLSTM()` = `RWLSTM(read="residual", write="weight")` | each training target's robust residual | loss weight 0 for the targets it cannot explain | confirmed |
| `CorrectorLSTM()` = `CorrectorLSTM(read="state", write="value")` | its hidden states (kernel estimator) | new values for training inputs, kept only if the training loss falls | confirmed |
| `RWLSTM(read="gradient", write="input")` | the loss gradient for each training input | the training inputs | experimental (the ICDM 2025 RW-LSTM; warns once at fit) |

Exact paper reproduction: `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(estimator="sarima",
settings="nca2024")`, `CorrectorLSTM(estimator="kernel", settings="ida2024")`, `CorrectorLSTM(estimator="sarima",
settings="reference")`. A setting never changes the method: a wrong combination raises and names the right call.

- **`rwml.combine`**: the average of one-step forecasts, for the `RWLSTM()` + ARIMA recipe confirmed on building meters.
- **`rwml.bench.reproduce`**: the batched research trainers that produced every confirmed number, copied verbatim, with
  one command per confirmation that regenerates its numbers from the raw data and the pre-registered series lists.
  How far each command was checked: `bdg2b` was run end to end before the release and compared with the confirmation's
  numbers: identical claims (P1 9.74% and P2 3.16%, CI and better / tied / worse counts equal; P1 bit for
  bit, P2 to the reported precision). `staged`, `rwlstm`, `lead` and `bdg2` are trainer-verified: their
  trainers are bit-identical to the research code (tests), and the LEAD twin at seed 0 was regenerated with zero
  difference on all 164 series; their full runs were not repeated.
- **`rwml.experimental`**: the window-write methods, not confirmed, kept for research.

## What is confirmed, and where

Every claim was pre-registered (rules written before any fit), tested on series never used to design the method, with
Holm correction over each confirmation's claims. Largest single-series gains first, then the averages.

**Largest single-series gains (RWLSTM() against the same LSTM with writing off):**

| series | error reduction | what was wrong in its training data | source |
|---|---|---|---|
| FRED-MD T40 (US macro series) | 94.9% | 18 injected faults: 6 spikes, a level shift, a stuck run, 2 dropouts | Experiment 2 |
| BDG2 meter Lamb_education_Marc (real building) | 93.1% | 251 positions the data owners flagged in its training part | BDG2 confirmation |
| BDG2 meter Bull_office_Marco (real building) | 78.6% | raw readings, faults left in | BDG2 confirmation 2 |

**Averages (error reduction, 95% CI):**

| confirmation | series | RWLSTM() vs the same LSTM without writing | other confirmed claims |
|---|---|---|---|
| Injected faults, 5% of training values (Experiment 2) | 631 | 42.67% [40.53%, 44.83%] | CorrectorLSTM vs its LSTM: 22.63% [20.57%, 24.78%] |
| BDG2 building meters | 300 | 10.32% [7.99%, 12.72%] | RWLSTM() + ARIMA vs ARIMA: 3.99% [2.03%, 5.87%] |
| BDG2 building meters, second draw | 300 | 9.74% [7.96%, 11.61%] | RWLSTM() + ARIMA vs ARIMA: 3.16% [1.63%, 4.74%] |
| LEAD 1.0 building meters | 164 | 8.38% [6.38%, 10.51%] | 13.24% on the 44 meters with faults in training |
| M4 + FRED-MD (benchmark data, mostly clean) | 709 | 1.66% [1.29%, 2.06%] | |
| M4 + pedestrian (CorrectorLSTM) | 675 | | CorrectorLSTM vs its LSTM: 0.17% [0.09%, 0.27%] |

Protocols and addenda: `docs/protocol/` in the repository; the full claim table (36 claims, 29 hold, failures
included) is on the website's evidence page.

## How the numbers were made (the trainer label)

All confirmed numbers come from the batched research trainer, shipped as `rwml.bench.reproduce`, which trains many
series at once. The everyday estimators (`RWLSTM`, `CorrectorLSTM`) fit one series at a time and give close but not
identical results on single series (for example 11.9% against 8.4% on the median BDG2 meter). In aggregate they agree:
on 60 BDG2 meters, a pre-registered check gave `RWLSTM()` a 9.24% error reduction against the batched trainer's 9.80%
[6.86%, 12.82%]. Every published number names its trainer.

## Known limits

- **Not a replacement for ARIMA on clean, regular data.** On building meters RWLSTM() alone is still behind ARIMA
  (ARIMA's error 6.7% and 7.1% lower on the two BDG2 draws, 4.7% on LEAD); averaging RWLSTM()'s forecasts with
  ARIMA's beats ARIMA. On the Experiment 2
  series without injected faults, ARIMA and ETS are slightly better than RWLSTM().
- **A cleaning filter closes much of the gap for classical models.** After a Hampel filter, ARIMA and ETS come close
  to RWLSTM() on data with injected faults.
- **Stuck values** are the weakest fault type: a stuck run looks normal locally, so it is rarely flagged, and writes to
  it often stay far from the true value.
- **Writes are for the model that makes them.** ARIMA fitted on CorrectorLSTM's written series does worse than ARIMA
  after a cleaning filter; the written series is not a cleaned dataset for other models.
- **Regular on/off schedules** can lose: on the second BDG2 draw the largest loss (129.7% higher error) was a meter
  with a strict on/off pattern, where RWLSTM() gave no weight to normal transitions.
- **The gain on mostly clean data is small** (1.66% on M4 + FRED-MD), and since `RWLSTM()` writes loss weights it is
  a robust-loss result: 1.03% lower error than a Huber loss; ETS and ARIMA have lower error on those series.
- **Where rwml gains cannot be read from the plain model beforehand.** Three measures were tested (the spread of its
  error across seeds, its error against a naive forecast, the disagreement of its hidden states with their smoothed
  estimate); none predicted the gain. Compare with writing off on held-out data.
- **`RWLSTM(read="gradient")`, the ICDM 2025 method,** is kept as published: on 30 M4 Monthly series drawn at random
  it had higher error than the plain LSTM on 25 of 30 (median 38% higher); compare it with writing off (`data_lr=0`) on
  held-out data (`docs/benchmarks.md`).
- Results in this package come from our own pre-registered protocols on fresh data; they use different data and splits than the papers, so the papers' figures are not directly comparable (differences: `docs/benchmarks.md`).

## Install

```
pip install rwml
```

Source: https://github.com/hesperon/rwml. Website: https://hesperon.com. Developed by Hesperon AI.
