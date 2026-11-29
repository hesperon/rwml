# Winning story: where read-write learning helps strong baselines (pre-registration)

> Public copy of a pre-registration record. Internal process notes were removed; every rule, claim, result and deviation is unchanged. Names used in this record: Trim = `RWLSTM()` (read="residual", write="weight"); E1 = `CorrectorLSTM()`; the twin = the same LSTM with writing off. Paths to `scripts/`, logs, result folders and data files refer to the research repository, which is not public; the series lists and the commands that regenerate the confirmed numbers ship with the package (`rwml.bench.reproduce`, `python -m rwml.bench.reproduce --help`). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

Written 2026-11-27. Each experiment is pre-registered
here and committed before it runs; each claim is run once. Results are added as addenda below, never by editing the
pre-registered text. Every result is reported as an error reduction: 100 (1 - (MASE_new + 0.01) / (MASE_ref + 0.01)).

## Experiment 1: CorrectorLSTM's writes for any forecaster (pre-registered 2026-11-27, before any run)

**Question.** Do the values CorrectorLSTM writes into its training series make the statistical forecasters better
when they are fitted on the written series?

**Series.** The 675 series of the Stage D confirmation (side `fresh` of `scripts/stageD.py`: 609 M4 of all six
frequencies, 66 pedestrian counts), with the protocol's handling: the last 500 values, 70 / 10 / 20 (train /
validation / test), z-scored with the training part, MASE with the training part's seasonal naive scale. These series
were used once, to confirm CorrectorLSTM against its twin; nothing of this experiment (cleaners, thresholds, claims) was
chosen on them.

**Written series.** For seed s = 0 to 4: the training part with each written position replaced by its written value
(stored runs: stage `stageD_confirm`, arm `E1`, configuration 22, columns `written` and `written_new`, in the z-scored
level space). Validation and test parts as observed. A series with no write in a seed is the raw series (its result is
the raw one by construction). No LSTM is retrained.

**Forecasters.** ARIMA (auto), ETS (AICc) and Theta of `scripts/baselines.py`, unchanged: parameters estimated on the
training part only, one-step forecasts over validation and test with the observed values.

**Entries** (each forecaster on each training series):
- `raw`: the training part as observed (the check: equal to the stored Stage D baselines);
- `corrected`: the written training part, one fit per seed; per series the test MASE is the mean over the 5 seeds;
- `hampel`: Hampel filter of the training part: window of w = m values (the seasonal period) if m > 1, else 7,
  centred (half-width w // 2, truncated at the ends of the training part); a value is replaced by the window median if
  it is farther than 3 x 1.4826 x MAD of the window from that median; one pass on the observed values;
- `stl`: STL-residual replacement: if m > 1 and the training part has at least 2m values, STL (period m, robust) of
  the training part; else trend = centred rolling median of 7 values (truncated at the ends), no season. Residual r =
  value - trend - season; a value with |r - median r| > 3 x 1.4826 x MAD(r) is replaced by trend + season.

**Scores.** Ratio = geometric mean over the series of (MASE of the first + 0.01) / (MASE of the second + 0.01). 95%
bootstrap CI stratified by stratum (M4 yearly, quarterly, monthly, weekly, daily, hourly; pedestrian), 10,000
resamples, seed 12345. Per series, Diebold-Mariano (HLN correction, 5%) gives better / tied / worse.

**Claims** (Holm over the 4):

| claim | comparison | passes if |
|---|---|---|
| A1 | ARIMA corrected vs ARIMA raw | ratio < 1, upper end of the 95% CI < 1, Holm-adjusted p < 0.05 (p: one-sided bootstrap p of "ratio below 1") |
| A2 | ETS corrected vs ETS raw | as A1 |
| B1 | ARIMA corrected vs ARIMA on the best standard cleaner | non-inferiority: upper end of the 95% CI < 1.01 and Holm-adjusted p < 0.05 (p: one-sided bootstrap p of "ratio below 1.01"); "beats" if also the upper end < 1 |
| B2 | ETS corrected vs ETS on the best standard cleaner | as B1 |

The best standard cleaner of a forecaster is the one of `hampel` and `stl` with the lower ratio to `raw` on the test
parts. It is chosen on the test parts, which favours the control.

**Reported, not claims.** Theta in every comparison; every cleaner against raw; the distribution of the per-series
reductions by share written (0, (0, 2%], (2, 5%], above 5%); per stratum.

**Expectation, written before the run.** CorrectorLSTM writes 1.2% of the training values on average, and none in
many series, so most series will tie and the effect, if any, will be small.

**Website export.** `site_export/web/writes_for_any_model/`: summary.json (claims), per-series results of every entry,
4 example series by a fixed rule (largest reduction, median, largest increase, and the series with the most writes).

## Experiment 2: fault injection, "when data breaks" (pre-registered 2026-11-27, before any run)

**Series.** (1) A fresh M4 draw, not used in any stage so far: eligible as in `scripts/rwlstm_fresh.py` and also not
in `docs/protocol/rw_lstm/confirm/fresh_split.json`; seed 20261130; 132 each of Quarterly, Monthly and Daily and all
remaining Hourly series (62 by the counts of that file; no Yearly or Weekly series remain), written to
`docs/protocol/winning_story/fresh_split.json` before any fit. (2) The 66 pedestrian series of Stage D. (3) The 107
FRED-MD series of the RW-LSTM confirmation. Data handling as the protocol: last 500 values, 70 / 10 / 20, z-scored with
the clean training part, MASE with the clean training part's scale.

**Faults**, in the training part only (validation and test stay clean), from the clean z-scored values, with seed
20261131 + series index: a share r of the training values is affected, split equally between four types (rounded,
the remainder to spikes): spikes (one value, + or - 5 to 10 robust sd of the training part, sign and size uniform),
level shifts (segments of 10 to 30 values shifted by + or - 3 to 6 robust sd), stuck values (segments of 5 to 20
values frozen at the segment's first value), dropouts (segments of 1 to 5 values set to the value that means 0 in
original units). Segments do not overlap. Conditions: clean (r = 0), mixed at r = 1%, 2%, 5% and 10%, and each type
alone at 5% (9 conditions).

**Entries.** The LSTM with writing off (the twin), `CorrectorLSTM()` and `RWLSTM(style="trim")`, all three on the
Stage D base with the batched trainers of their confirmations, seeds 0 to 2 (3 seeds, to fit the compute: a protocol
choice); ARIMA, ETS and Theta (`scripts/baselines.py`); ARIMA and ETS after the Hampel filter of Experiment 1;
ARIMA and ETS on CorrectorLSTM's written training series (Experiment 1's construction, one fit per seed).

**Claims** at mixed 5% (Holm over the 11): ratios and CIs as in Experiment 1 (stratified by M4 frequency, pedestrian,
FRED-MD; 10,000 resamples, seed 12345).

| claim | comparison | passes if |
|---|---|---|
| a1, a2 | CorrectorLSTM vs twin; Trim vs twin | ratio < 1, upper end of the 95% CI < 1, Holm p < 0.05 |
| b1 to b6 | degradation of X from clean to 5%, X in {CorrectorLSTM, Trim}, against the degradation of each of twin, ARIMA, ETS | per series g = log((MASE at 5% + 0.01) / (MASE clean + 0.01)); mean of g_X - g_ref < 0, upper end of the 95% CI < 0, Holm p < 0.05 |
| c1, c2 | the best read-write entry vs ARIMA raw; vs ETS raw | as a1; the best of CorrectorLSTM and Trim is chosen by validation MASE (GM + 0.01) at 5% |
| d1 | ARIMA on CorrectorLSTM's written series vs ARIMA after Hampel | as a1 |

**Reported, not claims.** Every entry at every condition; each fault type alone; the main figure: test error (GM of
MASE + 0.01) against the fault rate, one line per entry, 95% bands.

**Disk.** About 2 to 3 GB of caches and Parquet. It starts when the VM has that plus 5 GB free.

## Experiment 3: NAB in the website format (descriptive, no claims; defined 2026-11-27)

The 27 NAB series of the RW-LSTM Stage B (meta-train). These series were used to select C4's settings, so every
number is descriptive, not a confirmation. Entries from the stored runs only (`scripts/nab_export.py`): C4
(configuration 1, seeds 0 to 2), its twin, CorrectorLSTM (Stage D tuning runs, configuration 22), ARIMA, ETS, Theta,
naive, seasonal naive. Data: NAB, MIT licence.

### Addendum 1 (2026-11-27): Experiment 3 kept as a design-set record; no NAB confirmation possible

- The site does not show the 27 design-set NAB series. Their
  numbers stay here only, labelled as design-set: `docs/protocol/winning_story/nab_design_set/` (summary.json,
  per_series.json, examples.json, from `scripts/nab_export.py`). No `site_export/web/nab/` folder is made.
- A NAB confirmation needs NAB series never used in any design or selection. There are none: the 57 usable NAB series
  (58 minus art_flatline) were all used for tuning and evaluation in the Gate 2 NAB suite of 2026-11-24 (the suite in
  which Trim, Rollback and Patience were first tuned; `docs/benchmarks/nab/`, marked UNVALIDATED), and the protocol
  then split them into 27 meta-train (design) and 30 meta-test (the Stage C evaluation). 0 remain, below the floor of
  20 of the task, so the NAB confirmation is not run.

### Addendum 2 (2026-11-27, before any Experiment 2 fit): the fault check

`scripts/fault_injection.py check` on the 631 series (458 fresh M4, 66 pedestrian, 107 FRED-MD):
`docs/protocol/winning_story/exp2_check/` (check.json, faults_mixed_05.png). Affected share of the training values:
mixed 1% 1.05% (0.68 to 1.32), 2% 2.00%, 5% 5.09% (4.59 to 5.45), 10% 10.00%; each single type at 5% 5.09%.
A clarification of the registered rule, no change: a series' quota per type is the rounded share split in four, so at
the mixed rates it is often below the minimum segment length (2 to 5 values per type at 5%); a segment is then cut to
the quota, so mixed level shifts and stuck values are short, and at 1% and 2% most affected values are spikes (the
remainder goes to spikes). The single-type conditions at 5% have segments of the full registered lengths.

### Addendum 3 (2026-11-28): Experiment 1 result

Run on the VM (code 540212d, fits 2026-11-27 20:35 to 2026-11-28 01:25 UTC); exported to the results store as stage
`winning_exp1` (24 tables) and reported with code eea9731. Check: the raw entries reproduce the stored Stage D
baselines exactly (max abs difference 0 for ARIMA, ETS and Theta). CorrectorLSTM wrote 1.25% of training values on
average; 514 of the 675 series have at least one write in some seed. The best standard cleaner is Hampel for both
ARIMA and ETS (STL is far worse).

| claim | comparison | ratio [95% CI] | error reduction | better / tied / worse | Holm p | result |
|---|---|---|---|---|---|---|
| A1 | ARIMA corrected vs raw | 1.0004 [0.9969, 1.0038] | -0.04% | 53 / 562 / 60 | 0.60 | does not hold |
| A2 | ETS corrected vs raw | 0.9995 [0.9978, 1.0011] | 0.05% | 35 / 609 / 31 | 0.60 | does not hold |
| B1 | ARIMA corrected vs Hampel | 0.9748 [0.9634, 0.9852] | 2.52% | 100 / 505 / 70 | 0.0004 | holds (and beats) |
| B2 | ETS corrected vs Hampel | 0.9782 [0.9659, 0.9898] | 2.18% | 79 / 553 / 43 | 0.0004 | holds (and beats) |

Reported: Theta corrected vs raw 0.20% lower error [0.06%, 0.37%] (37 / 605 / 33). Against raw data, Hampel raises
the error of ARIMA, ETS and Theta by 2.6%, 2.2% and 2.5%, STL by 11.5%, 20.1% and 2.6%.

Reading: CorrectorLSTM's writes do not lower the error of ARIMA or ETS refitted on them (A1, A2 fail); they are
harmless where the two standard cleaners do harm (B1, B2 hold because the cleaners lose to raw data, not because the
writes help). The large per-series changes (from 33.7% lower to 55.6% higher error, examples in the ops report) come
mostly from a handful of small writes changing the order auto-ARIMA selects: on the 4 most extreme series, the
order differs from the raw fit in 11 of the 12 seed fits checked (for example T708: (0,2,2) on raw, (2,2,2), (3,2,1)
and (1,2,2) on the written data). This is model-selection sensitivity, not repaired faults.

### Addendum 4 (2026-11-28, before any Experiment 2 baseline result is looked at): fewer baseline fits

For runtime, the baselines were set to 62,469 fits (about 15 to 20 hours on
the shared VM). The Hampel entries (ARIMA and ETS after the Hampel filter) and the written-series entries (ARIMA and
ETS on CorrectorLSTM's written training series, 3 seeds) are fitted only at the conditions the claims use, clean and
mixed 5%. ARIMA, ETS and Theta on the raw (faulted) series stay at all 9 conditions, as do the twin, CorrectorLSTM and
Trim. No claim changes: b1 to b6 use clean and mixed 5%, c1, c2 and d1 use mixed 5%. The main figure keeps every
entry fitted at every rate; Hampel and written lines show the two claim conditions only. Fits already done at other
conditions are kept and reported.

### Addendum 5 (2026-11-28): Experiment 2 result

LSTM runs 2026-11-27 21:38 to 2026-11-28 08:37 UTC (code 204ddb2); baselines under addendum 4 (code 91807dc), ended
17:24 UTC; report `scripts/exp2_report.py` (the report first plotted the written and Hampel entries at conditions where
they were not fitted, copying the raw runs; fixed before any text used it). 631 series, 3 seeds. **10 of the 11 claims
hold** (Holm over 11):

| claim | comparison at mixed 5% | estimate [95% CI] | better / tied / worse or share | result |
|---|---|---|---|---|
| a1 | CorrectorLSTM vs twin | 22.63% lower error [20.57%, 24.78%] | 461 / 153 / 17 | holds |
| a2 | Trim vs twin | 42.67% lower error [40.53%, 44.83%] | 517 / 110 / 4 | holds |
| b1 | degradation, CorrectorLSTM vs twin | mean log difference -0.256 [-0.284, -0.229] | 90% of series less degraded | holds |
| b2 | degradation, CorrectorLSTM vs ARIMA | -0.842 [-0.903, -0.781] | 86% | holds |
| b3 | degradation, CorrectorLSTM vs ETS | -0.862 [-0.941, -0.788] | 82% | holds |
| b4 | degradation, Trim vs twin | -0.540 [-0.579, -0.503] | 95% | holds |
| b5 | degradation, Trim vs ARIMA | -1.126 [-1.191, -1.062] | 97% | holds |
| b6 | degradation, Trim vs ETS | -1.146 [-1.229, -1.070] | 97% | holds |
| c1 | best read-write entry (Trim, by validation) vs ARIMA | 65.04% lower error [62.85%, 67.11%] | 514 / 96 / 21 | holds |
| c2 | Trim vs ETS | 66.26% lower error [63.62%, 68.92%] | 486 / 124 / 21 | holds |
| d1 | ARIMA on CorrectorLSTM's written series vs ARIMA after Hampel | -80.25% (higher error) [-90.77%, -70.78%] | 47 / 146 / 438 | does not hold |

Test error (SGM of MASE + 0.01) by mixed fault rate, twin / CorrectorLSTM / Trim / ARIMA / ETS: clean 0.525 / 0.524 /
0.516 / 0.479 / 0.486; 1% 0.623 / 0.567 / 0.522 / 1.154 / 1.290; 2% 0.741 / 0.612 / 0.530 / 1.418 / 1.681; 5% 0.940 /
0.727 / 0.539 / 1.542 / 1.598; 10% 1.301 / 0.950 / 0.554 / 1.653 / 1.371. At 5%, ARIMA and ETS after the Hampel filter:
0.593 and 0.554 (descriptive; Trim 0.539). By fault type at 5%: spikes and dropouts hurt ARIMA and ETS most; level
shifts and stuck values barely (shift: ARIMA 0.616, ETS 0.574; stuck: 0.507, 0.503).

Reading: with faults in the training data, Trim keeps nearly its clean error up to 10% faulty values while every other
entry degrades; ARIMA and ETS on raw faulty data degrade most. A standard cleaner (Hampel) restores most of ARIMA's
and ETS's accuracy at 5%, and CorrectorLSTM's written data does not (d1 fails): its writes are made for the LSTM, not for
ARIMA.
