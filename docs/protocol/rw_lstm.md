# RW-LSTM: finalisation protocol

> Public copy of a pre-registration record. Internal process notes were removed; every rule, claim, result and deviation is unchanged. Names used in this record: Trim = `RWLSTM()` (read="residual", write="weight"); E1 = `CorrectorLSTM()`; the twin = the same LSTM with writing off. Paths to `scripts/`, logs, result folders and data files refer to the research repository, which is not public; the series lists and the commands that regenerate the confirmed numbers ship with the package (`rwml.bench.reproduce`, `python -m rwml.bench.reproduce --help`). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

Written 2026-11-27 (night, the user asleep; every reading taken without the user is marked **decided at night, to
confirm**). Nothing in this file changes after the commit that adds it; changes are dated addenda at the end,
written before the run they affect. It follows the CorrectorLSTM protocol (`corrector_lstm.md`): gates on correct
code, a design stage on synthetic data, selection on meta-train, one confirmation on data never used.

Method: Read-write LSTM (Baghoussi, Soares, Mendes-Moreira, "Read-write LSTM: A Novel Approach Integrating
Backpropagation to Data in LSTM", IEEE ICDM 2025). Reference code: the authors' notebook
`rw_lstm.ipynb`, commit 2f0e7a3 (not public). Core idea, kept by every design below: the
gradient of the training loss with respect to the training data decides what is written.

## Gate 1: correct code

### 1a. Reference against package (`scripts/rwlstm_gate1.py`, results in `rw_lstm/gate1/gate1a.md`)

3 meta-train series of the CorrectorLSTM split (NAB art_daily_no_noise, M4 monthly T1030, M4 hourly T1), training
part only, windows of 3 (the reference's), seed 0; the reference notebook executed unmodified (only its data
loading given the same windows), the package with the reference's settings (`preset="reference"`, i.e.
`reference_code(average_start="first")`).

| setting | written training windows, largest difference | test forecasts, largest difference |
|---|---|---|
| dropout 0 | 1.2e-7 | 3.6e-7 |
| dropout 0.2 (both as they are) | 5e-3 to 7e-3 | 0.04 to 0.10 |
| dropout 0.2, the reference's DataLoader with its own generator | 6.0e-8 | 1.2e-7 |

**Match.** The one mismatch is explained and shown: the reference's `DataLoader` draws one number from the global
random generator each time an epoch's iteration starts (train and validation loaders), so the reference's dropout
masks differ from the package's after the first epoch. Giving the loader its own generator (the only change) makes
the two codes agree to float precision with dropout on. The package is not changed for this: its dropout masks are
as random as the reference's, from a different position of the stream.

### 1b. Differences between paper, reference code and package

The paper text is not on the machines and nothing may be downloaded tonight; the paper side below is the reading
recorded when the package was written (`docs/benchmarks.md`, "RW-LSTM: differences from the paper").

| # | point | paper | reference code | package | reading taken |
|---|---|---|---|---|---|
| 1 | learning rate, batch size | 1e-3, 1 | 1e-2, 32 | default 1e-2, 32 | preset `icdm2025`: the paper's 1e-3 and 1 |
| 2 | optimiser, lr schedule | not stated | RMSprop, / 10 after 40 epochs | the same | the reference's (paper silent) |
| 3 | hidden size, layers, dropout | not stated | 20, 1, 0.2 | the same | the reference's |
| 4 | epochs, when writing starts | not stated | 50, writing in epochs 46-49 (`epoch > 45`) | default 60, from epoch 10; preset: 50 and 46 | the reference's for the preset; **decided at night, to confirm** |
| 5 | correction rate | not stated in the recorded reading | 1e-3 | default 0.03 | the reference's 1e-3 for the preset; **decided at night, to confirm** |
| 6 | moving average of squared gradients | Algorithm 1: starts at zero, bias-corrected | starts at the first squared gradient | `average_start` "zero" (default) or "first" | `icdm2025`: zero (Algorithm 1); `reference`: first |
| 7 | step | -rate x g / sqrt(m_hat) + eps or sqrt(m_hat + eps) (ambiguous) | sqrt(m_hat + 1e-8) | sqrt(m_hat + 1e-8) | the reference's; **decided at night, to confirm** |
| 8 | gradient scaling | none, ReLU, sigmoid | the same | the same | unchanged |
| 9 | gradient per sample | of its own loss | of the batch-mean loss (/ batch size) | of the batch-mean loss | equal at batch 1 (the preset); without scaling the batch factor cancels in the normalised step |
| 10 | what is written | the inputs | each window's own input copy | the same; targets never | unchanged in the presets; Stage A tests the alternatives |
| 11 | when writes are applied | per step | after the epoch | after each batch | each sample is visited once per epoch, so the written data are the same (1a) |
| 12 | normalisation | not stated | z-score of the whole series (training and validation) | the caller standardises; the protocol uses the training part only | training part only: the test part is never read before forecasting |
| 13 | random generator | not stated | DataLoader draws from the global generator | no draw | see 1a; not changed |
| 14 | windows | not stated in the recorded reading | 3 values | the caller's | presets leave it to the caller; the protocol uses the base model's window |

### 1c. Sanity tests (`scripts/rwlstm_stageA.py`, package arms `pkg_default`, `pkg_icdm2025`, `pkg_reference`)

The suite of CorrectorLSTM's Stage A (`scripts/stageA_design.py`): far values (8 values moved by 4), level shifts,
short missing blocks (zeros), clean series; seeds 0, 1, 2; training part = the first 400 of 500 values; the test
part is never given to `fit` (checked: same parameters and written data when the test part is replaced by noise,
forecasts causal). Results: `rw_lstm/gate1/gate1c.md`.

### 1d. Presets

`RWLSTM(preset="icdm2025")` (row 1 to 9 above) and `RWLSTM(preset="reference")` (the reference code as it runs);
keywords given with a preset override its values. Tests: `tests/test_rw_lstm_presets.py`.

## Stage A: design on synthetic data only (`scripts/rwlstm_stageA.py`)

Base model (**decided at night, to confirm**): Stage D's base is not selected yet, so its fallback is used: input =
first differences of a window of 4, hidden 12, Adam lr 0.001 (0.9, 0.98, 1e-9), lr / 10 every 40 epochs, 100
epochs, batch 1, no dropout; writing from epoch 50. Candidates: the paper's mechanics on this base (`A0`: input
copies, level space, no scaling, the adaptive per-value step at rate 1e-3, every value, every epoch), then one
change at a time (what is written: inputs / targets / the shared series value; write space: level / difference;
scaling none / ReLU / sigmoid; fixed / adaptive step; all / flagged by a robust threshold; local bound / none;
accept only if the loss of the steps that use the value decreases / always; every epoch / once), then combinations
of the changes that helped. Every candidate is logged, failures included (`rw_lstm/stageA/`).

**Pass rule** (the user's, 2026-11-27): on average at least 6 of 8 far values within 1.0 of clean, level shifts
left alone (at most 5% of the shifted values written), under 5% of the clean values written, test part untouched.
A value counts as written when it moved by more than 0.1 (scaled units), because these writes are continuous
(**decided at night, to confirm**).

## Stage B: selection on meta-train (only if Stage A has passing candidates)

At most 5 candidates; CorrectorLSTM's meta-train split (327 series); the same base LSTM as Stage D's selection
(first differences if not ready); the same budget as the plain LSTM (the plain LSTM's tuned configuration, seeds 0
to 2, and each candidate's write rate from a grid of the same size as the LSTM's); score: GM of validation MASE +
0.01; the selected version and its defaults are frozen by addendum before anything else runs.

## Confirmation (not run tonight)

On a fresh test set never used by CorrectorLSTM's Stages A to D or by RW-LSTM's Stages A and B, drawn by the rule
of CorrectorLSTM's addendum 8 (new M4 series, stratified by frequency, and a new Monash dataset under CC BY or
similar), excluding every series of `corrector_lstm_default/stageD/fresh_split.json`: the frozen RW-LSTM against
the same base LSTM with writing off, 5 seeds, SGM ratio of test MASE with 95% bootstrap CI stratified by dataset,
Diebold-Mariano better / tied / worse, share written, the baselines and the leaderboard. Pass: ratio below 1 and the
upper end of the CI below 1. Runs only after the user's go.

## Addenda

### Addendum 1 (2026-11-27, night): Stage A result and the Stage B plan

**Gate 1** passed: 1a (reference matched; the dropout difference is the reference DataLoader's draw from the global
generator, shown), 1b (spec above), 1c (the package as it is: no far value brought back, `icdm2025` and `reference`
move the data by about 0.001, the default by about 0.07; test part untouched), 1d (presets and tests).

**Stage A** (`rw_lstm/stageA/stageA.md`, 23 candidates, failures included). The paper's mechanics on the base (input
copies, the normalised per-value step, every value, every epoch) do not bring any far value back: the normalised
step moves every value by about the same small amount. What passes: writing the targets (or the shared series
value) only where the gradient is unusually large (robust threshold), within a local bound, with a step size of
0.1. On Stage D's selected base only **C4** still passes: targets written, values flagged by the size of their loss
gradient (median + 3 x 1.4826 x MAD), the flags of the first step kept, local bound (median +- 3 robust sd of the 10
nearest values), one pass of 100 normalised gradient steps (rate 0.1) before epoch 50; 7.7 of 8 far values back,
3.8% of the shifted and 2.2% of the clean values written, test MSE on the far series halved (0.020 against 0.044).
The core idea is kept: the gradient of the loss with respect to the data decides what is written and how.

**Stage B plan** (not run on the night of 2026-11-27: the VM was used by CorrectorLSTM's Stage D). Candidates, at
most 5: C4 (leading), C1, C7, C3 (`scripts/rwlstm_stageA.py`). Base: Stage D's selected LSTM (configuration 22 of
`scripts/stageD.py`: first differences, window one seasonal period, hidden 24, lr 0.00298, dropout 0.2). Data:
CorrectorLSTM's meta-train split (327 series), meta-train only. Budget: the base's configuration is fixed (it was
tuned for the plain LSTM); each candidate tunes only its write rate from {0.03, 0.1, 0.3} and its write epoch from
{25, 50, 75}, 9 configurations, seed 0, scored by the GM of validation MASE + 0.01; the best of each candidate is
refit with seeds 1 and 2 and scored on the meta-train test parts; the candidate with the lowest SGM ratio to the
base LSTM (same seeds) is selected and frozen by addendum before anything else. The writes need a batched version
of the harness (as `scripts/stageD.py` is for CorrectorLSTM), checked against the one-series harness first.

### Addendum 2 (2026-11-27, night): Stage B as it runs

Written and committed before any Stage B run; the VM became free after CorrectorLSTM's Stage D confirmation.
**Candidates: C4 only** (`scripts/stageB_rw.py`, batched, checked against the one-series harness: equal to 2.7e-7).
C1 failed Stage A on the Stage D base (10% of the clean values written); C3 and C7 (the shared series value) would
need a second batched implementation, not written tonight (**decided at night, to confirm**). Base: Stage D's
selected LSTM, configuration 22 (`stageD/step2/decision.json`), frozen. Budget: 9 configurations of C4 (write rate
{0.03, 0.1, 0.3} x write epoch {25, 50, 75}), seed 0, 327 meta-train series, GM of validation MASE + 0.01; the best
one is refit with seeds 1 and 2. Comparison on the meta-train test parts with the base LSTM at seeds 0 to 2 (the
Stage D runs of configuration 22: the same trainer and seeds, so they are C4's writing-off twin): SGM ratio with
95% bootstrap CI (stratified by NAB and M4, seed 12345), Diebold-Mariano. Freeze rule: if C4's validation GM (seed
mean) is below the base's, C4 with its selected rate and write epoch is frozen as the Stage B version (addendum 3,
written after the result, before anything else); otherwise RW-LSTM stays experimental and the result is reported as
it is. No fresh-set run tonight.

### Addendum 3 (2026-11-27, night): Stage B result, frozen version

Written after the Stage B result (`rw_lstm/stageB/table.md`, `stageB.png`, Parquet `rwlstm_stageB`), before anything
else runs. Validation GM (seed mean, seeds 0 to 2): C4 0.6435, base LSTM 0.6671, so by the freeze rule of addendum 2
**C4 is frozen as the Stage B version of RW-LSTM**: the Stage D base LSTM (input first differences, window one
seasonal period, hidden 24, lr 0.00298, dropout 0.2, 100 epochs, batch 1), and before epoch 50, with the weights
fixed, one pass of 100 normalised gradient steps (rate 0.03, moving average of g^2 with decay 0.9 started at zero,
bias-corrected) on the training targets whose loss gradient is above median + 3 x 1.4826 x MAD of their series
(flags of the first step kept), each kept within median +- 3 robust sd (at least 0.05) of the 10 nearest observed
values; the inputs stay as observed.

Test parts of the meta-train series (seeds 0 to 2), C4 against the base with no write (its twin): SGM ratio
**0.9755 [0.9670, 0.9828]**, Diebold-Mariano 67 better / 245 tied / 15 worse; NAB 0.882, M4 0.984; 4.4% of the
training targets written; per series worst -9.3%, best +164%, 42 series above +5%, 2 below -5%. For comparison,
CorrectorLSTM on the same base and series: 0.9954 [0.9908, 0.9991].

**What this is.** For a target, the gradient of the squared loss is twice its residual, so C4 moves the targets with
unusually large residuals towards the model's own forecast, within a local bound: the model reads its errors and
rewrites the training targets it cannot fit. A control that does the same without writing (a robust loss such as
Huber or a trimmed loss at the same threshold) is needed before the gain can be credited to the writing; it is
added to the confirmation below.

**Confirmation plan (not run; needs the user's go).** A fresh test set disjoint from everything used so far,
including CorrectorLSTM's Stage D fresh set: new M4 series (the eligible unused ones left after
`corrector_lstm_default/stageD/fresh_split.json`, about 100 per frequency where available, all remaining Yearly,
which are none) and a new Monash dataset under CC BY (to be proposed). Arms, seeds 0 to 4: the frozen C4; the base
LSTM (twin); the base LSTM with a Huber loss at the same threshold (control); CorrectorLSTM on the base; the five
baselines. Pass: C4 against the twin, SGM ratio below 1 and the upper end of the 95% CI below 1; reported with the
control, per dataset, Diebold-Mariano, the leaderboard and the gain distribution (post-hoc).

### Addendum 4 (2026-11-27): other read-write styles, Stage A and Stage B plan

Written and committed before any run of these styles. The user's decisions of 2026-11-27 (morning): readings 1, 2,
4, 7, 8 of the night log confirmed; the package should offer several validated read-write styles, each a named
option only if it passes Stage A and Stage B; styles that fail are documented as tested and rejected, not shipped.
Time box: one day of VM time from the first Stage A run (2026-11-27 about 09:30 UTC); what has passed at the end is
frozen, what has not run is reported as not tested.

**Common to every style.** Base: Stage D's selected LSTM (first differences, window one seasonal period, hidden 24,
lr 0.00298, dropout 0.2, 100 epochs, batch 1); in Stage A the harness's `BASE_D` (window 24, the sine's period).
Spread floor: a robust spread (1.4826 MAD) is never below 0.05 x the standard deviation of the training series (as
in `rwml.window_writes`). Local bound, where a value is written: median +- 3 robust sd (at least 0.05) of the 10
nearest observed values, as C4.

| style | what is read | what is written, when |
|---|---|---|
| `R_tgt` | the robust residual of each training target (target minus forecast, weights fixed): flagged when farther than 3 robust sd (with the floor) from the median residual, flags of the first step kept | the flagged targets, as C4 (one pass of 100 normalised gradient steps before the write epoch, local bound) |
| `R_inp` | the same residual flags, per time point (the residual of the step whose target is that point) | the input copies of the flagged time points (every window that reads them), one pass of 100 normalised gradient steps of the input loss, local bound; targets as observed |
| `S_epoch` | C4's flags (loss gradient, first step, kept) | the flagged targets, one normalised step per epoch from the write epoch on, gradients summed over the epoch (PastProp epoch-wise) |
| `S_instance` | C4's flags, computed before the write epoch and kept | each flagged target takes one normalised step right after its own training step, from the write epoch on (PastProp instance-wise) |
| `S_selective` | PastProp's selective rule: from the write epoch on, the raw gradient step -rate x g of every target, ranked by its mean absolute size over the target and 2 neighbours on each side; the top 3% kept | those targets, every epoch, local bound (raw steps, as PastProp) |
| `C3` | the shared series value (one per time point, used as target and in inputs): flagged by its summed loss gradient, flags of the first step kept | the flagged values, one pass of 100 normalised steps before the write epoch, local bound without flagged neighbours, a write kept only if the summed loss of the steps that use the value decreases |
| `C7` | as C3 | as C3, without the loss check |
| `Trim` | the robust residual of each training target at the write epoch (TrimWrite: robust z above k = 3.5, with the floor) | the loss weights: those targets get weight 0 from then on; values unchanged |
| `Rollback` | at forecast time, the residual of each incoming value; threshold = median + k robust sd (k = 3.5, with the floor) of the absolute residuals on the validation part | the model's forecast in place of a value farther than the threshold, for at most `rollback` = 2 consecutive values, then rolled back; used only if the validation part's trimmed error (90% smallest) is lower than without writing (the gate) |
| `Patience` | as Rollback; patience = the 0.9 quantile of the return times of the model's past departures (training and validation parts), **at most the window size** (at least half of the departures must return, else no writing) | the forecast in place of a departing value for up to the patience; kept if the series returns, rolled back if not |

C4 itself stays frozen (addendum 3); it is rerun in Stage A only as a reference.

**Stage A** (`scripts/rwlstm_stageA.py`, the suite and pass rule of addendum 1, seeds 0 to 2, on `BASE_D`).
Adaptations, **decided for the user, to confirm**: (a) `Trim` does not change values; it passes if at least 6 of 8
far values are trimmed, at most 5% of the shifted values and under 5% of the clean values are trimmed. (b)
`Rollback` and `Patience` write only at forecast time: they train on the first 300 values, set the threshold on
values 300 to 399, and write live from value 300 on; the rule is read on values 300 to 399 (far values within 1.0
of clean: share at least 75%, the equivalent of 6 of 8; shifted values written (the -2 shift from 300 on) at most
5%; clean values written under 5%); the test part (400 to 499) is never given to `fit`, and the live forecasts
there are causal. Every style is logged, failures included.

**Stage B** (only styles that pass Stage A; `scripts/rw_styles.py`, batched like `scripts/stageB_rw.py`, checked
against the harness on the same model, and the no-write trainer checked against Stage D's base runs). Meta-train
only (327 series), the base frozen; the same budget as C4: 9 configurations of each style's two own settings, seed
0, scored by the GM of validation MASE + 0.01, the best refit with seeds 1 and 2:

| style | grid (3 x 3) |
|---|---|
| R_tgt, R_inp, S_epoch, S_instance, S_selective, C3, C7 | write rate {0.03, 0.1, 0.3} x write epoch {25, 50, 75} |
| Trim | k {2.5, 3.5, 4.5} x write epoch {25, 50, 75} |
| Rollback | k {2.5, 3.5, 4.5} x rollback {1, 2, 4} |
| Patience | k {2.5, 3.5, 4.5} x q {0.5, 0.75, 0.9} |

The twin of every style is the base LSTM with no write (Stage D's configuration 22 runs, seeds 0 to 2). `Rollback`
and `Patience` train exactly as the base (their weights equal the twin's) and set their threshold and gate on the
validation part, so their validation score is not a fair selection score; the test parts decide. **Freeze rule**: a
style passes Stage B if its validation GM (seed mean) is below the twin's and, on the meta-train test parts, its SGM
ratio to the twin is below 1 with the upper end of the 95% bootstrap CI (stratified by NAB and M4, seed 12345) below
1. Every passing style is frozen by addendum with its selected settings before the confirmation's addendum, and
becomes a named option of `RWLSTM` once the confirmation has run (the package changes only with the user's go).

### Addendum 5 (2026-11-27): the shared confirmation, pre-registered

Written and committed before the fresh set is drawn or any of its data is loaded; Stage B of the styles (addendum 4)
is still running, so the arms below are named by rule: "the frozen styles" are those that pass addendum 4's freeze
rule, frozen with their selected settings by addendum 6 before any confirmation run. Design by the user
(2026-11-27); readings taken for the user are marked **to confirm**.

**Fresh set** (`docs/protocol/rw_lstm/confirm/fresh_split.json`, `scripts/rwlstm_fresh.py`), never used by any
stage of either protocol:
- M4: eligible as in CorrectorLSTM's addendum 8 (at least 150 values, no missing value), not in `split.json`, not
  in Stage D's `fresh_split.json`; Monthly also excludes every name excluded there (`m4_seen_names.txt`, the first
  250 series, the showcase and the earlier draws, a list of the names used earlier). Left after Stage D: Yearly 0, Weekly
  74. Drawn with seed 20261129: all 74 Weekly, 132 each of Quarterly, Monthly, Daily, Hourly: 602 series, stratified
  by frequency (**to confirm**: Weekly cannot give more, so the others give 132 instead of 120).
- Monash: **FRED-MD** (Zenodo record 4654833, version 2, `fred_md_dataset.zip`, 169,107 bytes, md5
  339cc7c28d9e6358bd6ed4115f1b166d, licence CC BY 4.0; 107 monthly macroeconomic series from the FRED-MD database,
  McCracken and Ng 2016). Pre-approved by the user if CC BY 4.0 with the checksum recorded; downloaded into a new
  empty folder on the VM, the checksum checked before use. Every series with at least 150 values and no missing
  value; m = 12. Not used before by either protocol.
- Every series: the last 500 values, train / validation / test 70 / 10 / 20, z-scored with the training part, MASE
  with the protocol's seasonal periods (weekly, daily 1, quarterly 4, monthly and FRED-MD 12, hourly 24).

**Arms**, all on the Stage D base (configuration 22: first differences, window one seasonal period, hidden 24, lr
0.00298, dropout 0.2, 100 epochs, batch 1), seeds 0 to 4, `scripts/rw_styles.py`:
1. `twin`: the base with no write.
2. `C4`: frozen (addendum 3): rate 0.03, write epoch 50.
3. Every frozen style of addendum 6, with its selected settings.
4. Robust-loss controls, no writing, from C4's write epoch (50) on, at C4's flag threshold of each series
   (computed as C4 computes it, from the weights at that epoch): `huber` (Huber loss whose threshold on |residual|
   is half C4's threshold on |gradient|, so the same targets are down-weighted) and `trimC4` (loss weight 0 on the
   targets C4 flags: their steps are not taken).
5. `E1`: CorrectorLSTM with the new package defaults (the Stage D base, correction before epoch 75, level writes).
6. Baselines, one fit each: naive, seasonal naive, ETS, Theta, ARIMA (`scripts/baselines.py`).

**Claims.** Ratio = SGM of test MASE (mean over the 5 seeds per series) of the first arm over the second, 95%
bootstrap CI (10,000 resamples of series, stratified by M4 frequency and FRED-MD, seed 12345); one-sided bootstrap
p = (1 + number of resampled mean log ratios >= 0) / 10,001.
- **Primary:** C4 beats `twin`: ratio below 1 and the upper end of the 95% CI below 1 (as addendum 3's plan).
- **Secondary, the important one:** C4 beats `huber` and C4 beats `trimC4`. If either fails, the report says that
  the gain comes from robustness to the flagged targets, not from writing them.
- **Each frozen style:** beats `twin`, `huber` and `trimC4`; it passes only if all three hold.
- **Holm:** the secondary claims and every style claim form one family (2 + 3 x the number of frozen styles), Holm
  at 0.05 on the one-sided p; a claim holds if its ratio is below 1 and its Holm-adjusted p is below 0.05 (**to
  confirm**: the primary claim is judged alone, by its CI, as pre-registered in addendum 3).
- Reported with every claim: per stratum, Diebold-Mariano better / tied / worse (HLN, 5%), share of targets written
  or trimmed; E1 and every arm against the baselines; the leaderboard of all entries (Bradley-Terry, the base LSTM =
  1000); the distribution of the gain per style (post-hoc, labelled so); raw results in Parquet with a manifest;
  every figure looked at before it is reported. Nothing is tuned or changed after the data are loaded.

**Package.** Each style that passes its three claims becomes a named option of `RWLSTM` (C4 included if it passes
its primary and secondary claims), only with the user's go; styles that fail stay documented as tested and
rejected.

### Addendum 6 (2026-11-27): Stage B of the styles, frozen versions

Written after the Stage B result of the styles (`rw_lstm/styles/stageB/table.md`, `stageB_styles.png`), before any
confirmation run. Stage A (`rw_lstm/styles/stageA.md`): R_tgt, S_epoch, S_instance, Trim and Rollback passed; R_inp
(far values not brought back), S_selective (9.1% of clean values written), C3 and C7 (5.7% and 7.0% written
elsewhere in the far series) and Patience (10% written in the missing-value series) failed and are documented as
tested and rejected. Stage B (meta-train test parts, seeds 0 to 2, against the twin):

| style | selected setting | validation GM | test ratio [95% CI] | freeze rule |
|---|---|---|---|---|
| R_tgt | rate 0.1, write epoch 50 | 0.6414 | 0.9752 [0.9651, 0.9845] | passes, **frozen** |
| S_epoch | rate 0.1, write epoch 25 | 0.6359 | 0.9617 [0.9455, 0.9764] | passes, **frozen** |
| S_instance | rate 0.1, write epoch 50 | 0.6411 | 0.9705 [0.9596, 0.9805] | passes, **frozen** |
| Trim | k 2.5, write epoch 25 | 0.6370 | 0.9661 [0.9521, 0.9808] | passes, **frozen** |
| Rollback | k 2.5, rollback 2 | 0.6588 | 1.0491 [1.0347, 1.0648] | fails (test worse), rejected |

(twin's validation GM 0.6671.) The arms of the confirmation are therefore twin, C4, R_tgt, S_epoch, S_instance,
Trim, huber, trimC4, E1 and the five baselines (`rw_lstm/styles/stageB/frozen.json`), and the Holm family of
addendum 5 has 2 + 3 x 4 = 14 claims. Two notes for the reading of the result: Trim writes no value, only loss
weights, so its claim against `trimC4` compares two trimming rules; and every passing style moves or drops the
targets with the largest residuals, which is what the robust-loss controls test. The Rollback runs first failed on
a bug of the job's bookkeeping (a duplicate key, before any result was written) and were rerun with the fix
(`8b65410`); the other styles' runs use `9d87abe`, their selection runs `8b65410` (no change to their code path).

### Addendum 7 (2026-11-27): the 14 readings of Gate 1b checked against the paper

The user supplied the paper (IEEE ICDM 2025, pp. 51-60, DOI 10.1109/ICDM65498.2025.00012; PDF sha256
4ff313c2290c9013c6697d2bebde38d8c7a97deb50ed1969cac8906273135deb, not committed). Each row of the table in 1b was
read against Section III (Algorithm 1, equations 4a-4c, read on the typeset page) and Section IV.C. Five rows change
on the paper side; no preset value and no code changes:

| # | point | the recorded reading said | the paper says | effect |
|---|---|---|---|---|
| 3 | hidden size, layers, dropout | not stated | "a single LSTM layer of size 20" (IV.C); dropout not stated | the preset's 20 and 1 layer are the paper's; dropout 0.2 stays from the reference |
| 4 | epochs, when writing starts | not stated | 50 epochs (IV.C); writing from "a user-defined correction epoch", no value given; it "can be applied for a single epoch ... or extended across subsequent epochs" (III) | 50 epochs confirmed by the paper; the write start (epoch 46, the reference's) stays the only stated value, now a reading of the code, not of the paper |
| 5 | correction rate | not stated in the recorded reading | "The correction rate chosen in this study was fixed 1 x 10^-3" (IV.C) | the preset's 1e-3 is the paper's: no longer decided at night |
| 7 | step | ambiguous: sqrt(m_hat) + eps or sqrt(m_hat + eps) | Algorithm 1 step 14 and eq. 4c: -eta x g' / sqrt(m_hat + eps), eps typically 1e-8 | not ambiguous; the reference, the package and the presets already compute this |
| 11 | when writes are applied | per step | Algorithm 1 updates every sample once per epoch, after the backward pass; the text: the gradients "refine the data itself after each learning epoch" | the paper agrees with the reference (after the epoch); the package's per-batch application gives the same written data (1a), as before |

Unchanged and now checked: 1 (lr 1e-3, batch 1: IV.C), 2 (optimiser and lr schedule not stated), 6 (moving average
starts at zero, per sample, bias-corrected: Algorithm 1 steps 3, 12, 13), 8 (scaling none, ReLU, sigmoid), 9 (the
gradient of the sample's own loss; batch 1), 10 (the inputs of each sample, X_i <- X_i + delta_i: the reference's
per-window copies), 12 and 13 (not stated), 14 (window not stated; the 8 of IV.C is the Informer's sequence length).
Not in the table and stated by the paper: 1,000 observations per series, an 80/20 holdout, MASE and the
Diebold-Mariano test. The `icdm2025` preset therefore stands as written; only the provenance of rows 3, 4, 5 and 7
moves from "decided at night" to "the paper".

### Addendum 8 (2026-11-27): result of the shared confirmation

Run as pre-registered in addendum 5 with the frozen versions of addenda 3 and 6: 709 fresh series (602 M4, 107
FRED-MD), 9 LSTM arms x 5 seeds, the five baselines. Raw results: Parquet stage `rwlstm_confirm`
(`docs/protocol/rw_lstm/results/rwlstm_confirm_manifest.csv`); report, figures and scores:
`docs/protocol/rw_lstm/confirm/report/` (`scripts/rwlstm_confirm_report.py`).

- **Primary: C4 beats its twin: 0.9883 [0.9858, 0.9907], better / tied / worse 142 / 507 / 60. Passes.**
- **Secondary: not met.** C4 beats the Huber control (0.9947, Holm p 0.0014) but not the loss-trimming control on the
  same flagged targets (1.0012 [1.0001, 1.0026], Holm p 1.0). As pre-registered, the result is reported as: the gain
  of C4 over its twin comes from robustness to the flagged targets, not from writing them.
- Styles (each against twin, huber and trimC4, Holm over 14 claims): **Trim passes all three** (0.9834, 0.9897,
  0.9962; Holm p of the last 0.011). R_tgt, S_epoch and S_instance beat twin and huber but not trimC4, so they do not
  pass. Trim writes loss weights (weight 0 on residual-flagged targets), so its pass is also a robust-loss result.
- CorrectorLSTM (the package default) on this set against the same twin: 0.9985 [0.9976, 0.9993].
- Against the baselines, every LSTM arm is behind ETS, ARIMA and Theta on the SGM ratio (Trim: ETS 1.051,
  ARIMA 1.088, Theta 0.946, so ahead of Theta) and ahead of naive and seasonal naive.

Incident, no effect on the design: the VM disk filled up at about 12:00 UTC while the confirmation ran. Two run files
were written empty (E1 seed 4 and one ARIMA baseline file); they were moved aside (suffix `.empty_from_full_disk`)
and rerun with the same code and settings. The failure of E1 seed 4 ended the main loop, and Python's process pool then
cancelled the jobs not yet started: the five Trim jobs. They were run afterwards with the same code (commit 0f397db),
the existing files being skipped. All 45 run files were checked (709 series each, finite errors) before the export.
The figure of the report needed the comparisons of the two controls against the twin, which were not computed; they
were added as descriptive rows (not in the Holm family), commit 9a203b5.
