# Confirmation on real data with labelled faults: LEAD 1.0 (pre-registration)

> Public copy of a pre-registration record. Internal process notes were removed; every rule, claim, result and deviation is unchanged. Names used in this record: Trim = `RWLSTM()` (read="residual", write="weight"); E1 = `CorrectorLSTM()`; the twin = the same LSTM with writing off. Paths to `scripts/`, logs, result folders and data files refer to the research repository, which is not public; the series lists and the commands that regenerate the confirmed numbers ship with the package (`rwml.bench.reproduce`, `python -m rwml.bench.reproduce --help`). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

Written and committed 2026-11-27 before any fit on this data;
the dataset was chosen and downloaded first. Results
go in addenda below, never into this text. Every result is reported as an error reduction, 100 (1 - (MASE_new + 0.01)
/ (MASE_ref + 0.01)), with its 95% CI and better / tied / worse.

**Data.** LEAD 1.0 public subset (`lead1.0-small.csv`, sha256 a161537f...62b32c): hourly electricity meter readings
of 200 commercial buildings (2016), with point anomalies labelled by the dataset's authors. Never used in any design
or tuning of ours.

**Series.** Each building's last 500 hourly values, if they are complete (no missing reading), on consecutive hours,
and the training part is not constant. Expected: 166 buildings. Protocol handling as in the M4 confirmations: 70 / 10
/ 20 (train / validation / test), z-scored with the training part, one-step forecasts, MASE with the training part's
seasonal naive scale; season 24 (window max(24, 4) = 24 values). The labelled anomalies stay in the data as observed
(training, validation and test).

**Entries.** The frozen configurations of the RW-LSTM confirmation (`docs/protocol/rw_lstm/styles/stageB/frozen.json`),
all on the Stage D base, seeds 0 to 4, with the batched trainers of the confirmations:
- `twin`: the LSTM with writing off;
- `CorrectorLSTM`: arm E1 (the `CorrectorLSTM()` defaults);
- `Trim`: `RWLSTM(style="trim")` (threshold 2.5, write epoch 25).

Descriptive context: ETS (AICc), ARIMA (auto), Theta, naive and seasonal naive (`scripts/baselines.py`).

**Claims** (Holm over the 4; ratio = geometric mean over the series of (MASE + 0.01) ratios, each MASE averaged over
the 5 seeds; 95% bootstrap CI over series, 10,000 resamples, seed 12345; p = one-sided bootstrap p of "ratio below 1";
per-series Diebold-Mariano with the HLN correction, 5%):

| claim | comparison | series | passes if |
|---|---|---|---|
| P1 | Trim vs twin | all | ratio < 1, upper end of the 95% CI < 1, Holm-adjusted p < 0.05 |
| P2 | CorrectorLSTM vs twin | all | as P1 |
| S1 | Trim vs twin | the series whose training part holds at least one labelled anomaly | as P1 |
| S2 | CorrectorLSTM vs twin | as S1 | as P1 |

**Reported, not claims.** Each method against ETS, ARIMA and Theta; a leaderboard of all entries; the test error on
the test steps not labelled anomalous; the per-series reductions and the share of training values written or
trimmed; 8 example series by the fixed rule of the site export (5 largest reductions, the median, 2 largest
increases).

**Website export.** `site_export/web/lead/` in the method-folder format, after the run.

### Addendum 1 (2026-11-27, before any fit): the series

`scripts/lead_confirm.py prep` keeps **164** buildings (the text above expected 166 from a count that did not yet
check consecutive hours): 34 are skipped for a missing reading in the last 500 values, 2 because those values are not
on consecutive hours. **44** of the 164 have at least one labelled anomaly in the training part (claims S1 and S2).
The run is queued on the VM to start when Experiment 1 of the winning story ends.

### Addendum 2 (2026-11-28, before any fit): examples and attribution

Besides the 8 examples of the fixed rule, the export adds 2 series
by a second fixed rule: the 2 largest reductions (Trim against its twin) among the 44 series with a labelled anomaly in
training, with the labelled positions in examples.json. The export holds only our results (errors, reductions,
forecasts on the examples), not the labels file, and carries the attribution: LEAD 1.0 (Gulati and Arjunan) and
Building Data Genome 2 (CC BY-SA 4.0). Nothing else in the text above changes.

### Addendum 3 (2026-11-28): result

Run on the VM 2026-11-28 01:26 to 03:14 UTC (code 6a358ec); report `scripts/lead_report.py` (code 68229dc with the
fix of the next commit: Diebold-Mariano on the unlabelled test steps only for that row). No NaN in any entry.

| claim | comparison | ratio [95% CI] | error reduction | better / tied / worse | Holm p | result |
|---|---|---|---|---|---|---|
| P1 | Trim vs twin, 164 series | 0.9162 [0.8949, 0.9362] | 8.38% | 60 / 98 / 6 | 0.0004 | holds |
| P2 | CorrectorLSTM vs twin, 164 | 0.9966 [0.9948, 0.9983] | 0.34% | 21 / 131 / 12 | 0.0004 | holds |
| S1 | Trim vs twin, 44 with a labelled anomaly in training | 0.8676 [0.8138, 0.9176] | 13.24% | 16 / 26 / 2 | 0.0004 | holds |
| S2 | CorrectorLSTM vs twin, the same 44 | 0.9918 [0.9867, 0.9968] | 0.82% | 10 / 32 / 2 | 0.0007 | holds |

Reported (not claims), error reduction [95% CI], 164 series: Trim vs ETS 15.16% [9.51%, 20.80%], vs ARIMA -4.74%
[-8.72%, -0.80%], vs Theta 21.04% [14.92%, 26.96%]; twin vs ETS 7.40%, vs ARIMA -14.31%. On the 44 series with a
labelled anomaly in training: Trim vs ETS 10.37% [1.12%, 19.36%], vs ARIMA 3.46% [-4.29%, 11.05%]. Leaderboard (SGM of
MASE + 0.01): ARIMA 0.303, Trim 0.317, naive 0.337, CorrectorLSTM 0.345, twin 0.346, ETS 0.374, Theta 0.402,
seasonal naive 0.558. On the test steps not labelled anomalous: Trim vs twin 5.19% [3.28%, 7.29%] (61 / 97 / 6).
Share of training values changed: Trim trims 9.2% of training targets, CorrectorLSTM writes 0.46%.

For the record: (1) Trim vs ARIMA on the 44 meters with faults in training (3.46% lower error, CI
crossing 0) is not a win and is never to be written as one. (2) Trim trims 9.2% of training targets here against 1.2%
on M4, with its threshold (2.5) and write epoch (25) frozen from the M4 confirmation: no tuning on LEAD.

**Correction (2026-11-28, 13:35 UTC).** Record line (2) above compares with the wrong number: 1.2% is CorrectorLSTM's
share of values written on the Stage D set, not Trim's. Trim trims 4.2% of training targets on average on the 709
M4 + FRED-MD series of the RW-LSTM confirmation (median 3.7%; results store, stage rwlstm_confirm, n_written / train_end)
against 9.2% on LEAD. Nothing else changes.
