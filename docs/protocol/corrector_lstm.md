# Corrector LSTM: finalisation protocol

> Public copy of a pre-registration record. Internal process notes were removed; every rule, claim, result and deviation is unchanged. Names used in this record: Trim = `RWLSTM()` (read="residual", write="weight"); E1 = `CorrectorLSTM()`; the twin = the same LSTM with writing off. Paths to `scripts/`, logs, result folders and data files refer to the research repository, which is not public; the series lists and the commands that regenerate the confirmed numbers ship with the package (`rwml.bench.reproduce`, `python -m rwml.bench.reproduce --help`). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

Written 2026-11-24, before any run under it. Nothing in this file changes after the commit that adds it; every
change is a dated addendum at the end, written before the run it affects, with the reason.

The protocol follows the idea of RealMLP (Holzmüller et al., NeurIPS 2024): default settings are tuned on a
meta-train benchmark and judged on a disjoint meta-test benchmark, next to versions tuned per dataset with the same
budget. It decides what `rwml` ships as the Corrector LSTM default. The Corrector LSTM is described as a model that
reads its training data, checks its own states against what an estimator expects, and writes the training values
where they disagree.

Sources: the paper (Baghoussi, Soares, Mendes-Moreira, Neural Computing and Applications 36, 2024), the reference
notebook (`corrector_LSTM_main.ipynb`, not public), and a 13-point comparison of the two in the research log
(2026-11-24, not public).

## Shared definitions

**Task.** One-step-ahead forecasting: the model forecasts value t from the observed values before t (inputs are the
observed series, as in the notebook). Over the validation and test parts the inputs are the observed values; the
model is not refitted.

**Arms.** `lstm` (plain LSTM), `reference` and `paper` (the two Corrector LSTM variants), and `twin(X)`: arm X's
configuration with writing off (detection threshold infinite), the control that separates the writes from the rest
of the configuration.

**Metrics.**
- MSE on the scaled series.
- MASE: mean absolute error divided by the in-sample mean absolute error of the seasonal naive forecast on the
  training part. Seasonal period m: NAB 1; M4 Yearly 1, Quarterly 4, Monthly 12, Weekly 1, Daily 1, Hourly 24;
  NN5 Daily 7 (if NN5 is approved, see Gate 3).
- Diebold-Mariano: Harvey-Leybourne-Newbold correction, horizon 1, squared-error loss, two-sided, 5%. Per series:
  better = significant and lower MSE, worse = significant and higher MSE, tied otherwise. With several seeds, the loss
  differential at each step is the mean over seeds of the difference of squared errors.
- Shifted geometric mean ratio (SGM ratio) of arm A to arm B: exp(mean over series of ln((MASE_A + 0.01) /
  (MASE_B + 0.01))), MASE averaged over seeds per series first. Below 1 means A has lower errors.
- Bootstrap CI: 10,000 resamples of series (stratified by benchmark: NAB, M4, the new benchmark), percentile
  interval, resampling seed 12345.
- Critical difference diagram: Friedman test, then Nemenyi at 5%, on the ranks of the seed-mean test MASE per series
  across all arms of Gate 4.

**Seeds.** A seed sets NumPy and PyTorch (`np.random.seed`, `torch.manual_seed`) before each model, as the notebook
does. Runs are on one device type per gate (chosen by the timing step before Gate 3), with deterministic algorithms.

## Gate 1: correct code

`rwml.CorrectorLSTM(variant=...)` with two variants:

- `variant="reference"`: the reference notebook exactly. Input windows of one value; the compared state is the LSTM
  output h_t (`lstm_out`); distance DTW as `similaritymeasures.dtw` on (index, value) curves; SARIMA orders fixed to
  (1,0,1)(2,1,2,12); detection at the end of epoch 48 and correction in epoch 49 (0-based, `epoch == 48`,
  `epoch == 49`); detection threshold 0.6 and correction threshold 0.2 by default; step 0.1, 0.01 after a distance
  repeats, stop when a distance appears a third time, keep the last value tried; the first 3 inputs are never
  written; the series is rebuilt from the written inputs (targets follow); Adam lr 0.01, betas (0.9, 0.98), eps 1e-9,
  StepLR 40 epochs, gamma 0.1; batch 1, no shuffling, dropout 0.2, one LSTM layer of 12 units; 100 epochs.
- `variant="paper"`: windows of k values; the compared state is the cell state c_t at the last value of each
  window; Euclidean distance; SARIMA orders (1,0,1)(2,1,2,m) with m = hidden size; states recorded in epoch
  e_i - 1 and compared in epoch e_i while the model learns (e_i = 50 by default, Table 1); the last value of a window
  above the detection threshold moves in steps of 0.1, direction reversed when the distance grows, until the distance
  is at most the correction threshold or five steps bring no new minimum, and the value with the smallest distance is
  written. Where the paper is silent, the reference settings apply. Remaining difference from the paper: SARIMA orders
  are fixed, not chosen by `auto_arima` per series (cost); stated in the docs.
- Both accept `estimator="sarima"` or `"kernel"` (the package's kernel smoothing of the recorded states).
- `PaperCorrectorLSTM` stays as a thin alias of `CorrectorLSTM(variant="paper")` for the NAB suite; nothing is
  removed.

Unit tests (all must pass on the VM before Gate 2):
1. Only training data is written: values outside the training part are never changed; `corrected_series_` differs
   from the input only at flagged training positions.
2. Test data is never read during training: fitting on a series whose test part is replaced (random values, NaN)
   gives bit-identical parameters and written series; forecasts are causal (changing value t changes no forecast
   before t + 1).
3. Determinism: two fits with the same seed give bit-identical parameters, written series and forecasts.
4. The reference variant reproduces the notebook: on 3 fixed NAB series (realTweets/Twitter_volume_IBM.csv, the
   notebook's own example; artificialWithAnomaly/art_daily_jumpsup.csv; realKnownCause/nyc_taxi.csv), under the
   notebook's protocol (first 500 values, 88/12 split, the notebook's Normalizer, seed 0), the notebook's code and the
   package give the same written positions, written series within 1e-6 and train and test forecasts (cLSTM and
   LSTM) within 1e-4, in scaled units. The notebook code is run from a local copy outside the repository (the
   reference repository states no licence, so none of its code is committed) and NAB values are read from the local
   data folder (never committed); the test is skipped when either path is absent and its VM result is recorded in
   the Gate 1 report. If the notebook code itself gives different numbers under two library versions, that is
   reported and handled by addendum.

After Gate 1: one run of each arm is timed on CPU and on GPU (one series, and a batch of series per GPU job), and the
compute estimate for Gates 2 to 4 is reported before any further run.

## Gate 2: reproduction of the paper (report only, no pass or fail)

- Series: the NAB series of the 7 categories, art_flatline excluded (constant: the notebook's Normalizer divides by
  zero), 57 series. The paper says 55 series; its Table 6 sums to 56 (3 of the 5 artificial series without
  anomalies) and does not name the excluded ones, so all 57 are run and the results are also reported per category,
  next to Table 6.
- Every NAB series is longer than 1000 values, so the first 500 values are used (paper Sec. 6.1; the notebook takes
  `[:500]`). Split 88/12 as the notebook (`split_index = int(0.88 * len(data_y))`). Scaling: the notebook's
  Normalizer fitted on the 500 values.
- Settings: 100 epochs, detection threshold 0.6, correction threshold 0.2, update value 0.1, hidden 12, windows of
  one value; `reference` as in Gate 1; `paper` with k = 1 (the paper's experiments) and correction epoch 50.
  Baseline: the notebook's LSTM (same settings, no writing).
- Seeds: the notebook's seed (0), then seeds 0 to 9.
- Report per variant: better / tied / worse against the LSTM by Diebold-Mariano for seed 0 and for each of seeds
  0 to 9, with mean, minimum, maximum and standard deviation across seeds; per category next to Table 6
  (26 / 24 / 6).
- Repeat everything with the scaling fitted on the training part only (first 88%).

## Gate 3: defaults on meta-train

**Data, split once, by series, before any tuning** (split seed 20261124, recorded with the lists of names):
- NAB: the 57 series of Gate 2, split per category into halves (meta-train gets floor(n/2) of each category, chosen
  at random, meta-test the rest): 27 meta-train, 30 meta-test.
- M4: 300 series per side, disjoint, stratified by frequency. Eligible: series with at least 150 values. Quota: 50 per
  frequency per side (Yearly, Quarterly, Monthly, Weekly, Daily, Hourly); a frequency with fewer than 100 eligible
  series gives all of them, split evenly, and its shortfall is spread over the other frequencies in proportion to
  their eligible counts. Only M4 Monthly is on the VM; the other frequencies need a download (Monash archive on
  Zenodo, CC BY 4.0), which waits for the user's approval.
- New benchmark, meta-test only: proposed NN5 Daily without missing values (Monash archive, Zenodo record 4656117,
  CC BY 4.0, 111 series of daily cash withdrawals, 0.3 MB), never used in this project. Downloaded only after the
  user approves; if another one is chosen, it is fixed by addendum before Gate 3.

**Per series**: the last 500 values (all if shorter); split 70 / 10 / 20 (train / validation / test); z-scored with
the training part. Models are fitted on the training part only.

**Search spaces** (the same distributions where arms share a setting):
- all arms: hidden {12, 24, 48}; lr log-uniform [1e-3, 3e-2]; dropout {0, 0.2}; 100 epochs.
- `lstm`: window k {1, 4, 12}.
- `reference`: k = 1; detection threshold {0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 2.0}; correction threshold {0.1, 0.2, 0.4},
  below the detection threshold (redrawn otherwise); estimator {sarima, kernel}; correction epoch {25, 50, 75}
  (detection epoch one before).
- `paper`: as `reference`, plus k {1, 4, 12}.

**Budget, the same for each arm**: 40 configurations of random search (configuration 0 is the published setting:
hidden 12, lr 0.01, dropout 0.2, k 1, detection 0.6 for `reference` and 1.2 for `paper`, correction 0.2, sarima,
correction epoch 49 / 50); each configuration fitted with seed 0 on every meta-train series; score = geometric mean
over meta-train series of (validation MASE + 0.01). The best configuration of each arm is its tuned default.
Nothing from meta-test is read in Gate 3.

## Gate 4: meta-test

Meta-test series only, 5 seeds (0 to 4), fitted on the training part, scored on the test part.
- **Tuned defaults vs tuned defaults**: `reference`, `paper` and `lstm` with their Gate 3 defaults, and
  `twin(reference)`, `twin(paper)`.
- **Per-series HPO vs per-series HPO**: per series and arm, 30 configurations of random search from the Gate 3
  spaces, fitted with seed 0, chosen on validation MASE; the chosen configuration is then run with the 5 seeds;
  twins of the chosen Corrector configurations as controls.
- Report: SGM ratio to `lstm` (same regime) with the bootstrap CI; better / tied / worse by Diebold-Mariano; the
  critical difference diagram over all arms; Corrector against its twin; results per benchmark.

**Pass rule** (primary comparison, tuned defaults): a variant passes if its SGM ratio to the tuned-default `lstm` on
meta-test is below 1 and the upper end of its bootstrap CI is below 1. The two variants are two tests, so each CI is
the 97.5% interval (Bonferroni). The HPO comparison and the twin comparison are reported next to it and do not change
the verdict; if a passing variant does not beat its own twin, the docs say the gain is not shown to come from the
writes.

## Gate 5: decision

- The passing variant with the lowest SGM ratio becomes the package default (`CorrectorLSTM()`), with its tuned
  defaults.
- If no variant passes, the Corrector LSTM ships as a reference implementation; `docs/methods/corrector_lstm.md`
  shows the benchmark as it is, losses included.

## Compute

- The whole protocol (Gates 2 to 4) is capped at 24 hours of VM time.
- Before Gate 3, one run is timed on CPU and on GPU; the faster is used, and many series are batched per GPU job
  only if that is faster.
- If the estimate after Gate 1 is above the cap, the reductions are applied in this order, each recorded by
  addendum, until it fits: (1) the faster device and batching; (2) Gate 3 by successive halving: all 40
  configurations on a stratified third of meta-train, the best 8 on all of it; (3) per-series HPO 30 → 20
  configurations. Any further cut (fewer series, fewer seeds, shorter series) is the user's decision.
- Machines: heavy runs on the VM, detached. Nothing heavy on this PC on Wednesday 18:00 to 21:00 UTC and Thursday
  10:30 to 12:30 and 18:00 to 21:00 UTC.

## Addenda

### Addendum 1 (2026-11-25): meta-train / meta-test split frozen, NN5 Daily fixed as the new benchmark

Written before any tuning or meta-test run. Context: the user changed the goal on 2026-11-25. The package default
becomes the best working version of the idea, `variant="default"`, designed on synthetic data (Stage A,
`docs/protocol/corrector_lstm_default/STAGE_A_LOG.md`), selected on meta-train (Stage B, = Gate 3) and confirmed once
on meta-test (Stage C, = Gate 4). `variant="reference"` and `variant="paper"` stay for reproducibility.

**Split** (rule of Gate 3, split seed 20261124), made by `scripts/stageB_split.py` and frozen in
`docs/protocol/corrector_lstm_default/split.json` (sha256 `8d30be1fa63c06004303a25828c3e62aca397c4218e9dc1d92e9d3cb094dc1e5`).
The file lists every series by name; only names and lengths were read to make it.
- NAB: 57 series (art_flatline excluded), halves per category: 27 meta-train, 30 meta-test.
- M4 (all six frequencies, Monash versions on the VM): series with at least 150 values and no missing value are
  eligible (Yearly 109, Quarterly 2241, Monthly 32097, Weekly 294, Daily 4124, Hourly 414). Every frequency has at
  least 100 eligible series, so no shortfall rule applies: 50 per frequency per side, 300 meta-train, 300 meta-test,
  disjoint.
- NN5 Daily without missing values: all 111 series, meta-test only.
- Totals: 327 meta-train series, 441 meta-test series. Nothing in Stages A and B reads a meta-test series.

**New benchmark: NN5 Daily** (proposed in Gate 3, now fixed). Source: Monash Time Series Forecasting Archive, Zenodo
record 4656117 (https://zenodo.org/records/4656117), file `nn5_daily_dataset_without_missing_values.zip`
(289,779 bytes, md5 b208d822caac412a881b52452467a0bb), 111 series of 791 daily cash withdrawals from ATMs in the UK
(NN5 forecasting competition, 2008). Licence: CC BY 4.0 (Zenodo metadata), which allows research use and publishing
results with attribution (Godahewa et al., Monash Time Series Forecasting Archive, NeurIPS Datasets and Benchmarks
2021; Crone, NN5 competition). The copy on the VM matches the Zenodo checksum; no script of this project has read it
before (searched 2026-11-25). Seasonal period m = 7. The data are never committed.

### Addendum 2 (2026-11-25): Stage B, selection of the default on meta-train

Written before any Stage B run. Replaces Gate 3 for the new goal (addendum 1); Gate 3's data, per-series split,
metrics and budget apply unless changed here.

**Arms tuned** (each with the same budget): `lstm` and the five Stage A candidates approved by the user, D5, E1, E3,
C4 and D7 (`scripts/stageB.py`, `CANDIDATES`; definitions in STAGE_A_LOG.md). Common to the five: windows of one
value, cell state, Euclidean distance, kernel estimate (E1: recomputed without the flagged steps), relative threshold
z (D5, E1, E3: 3; C4, D7: 5), local bound, a write kept only if the loss of the two steps that use the value
decreases, correction once between two epochs (gradient on the input: D5, E1, C4; the paper's search: E3, D7).

**Comparison rows** (reported, not selectable): `reference` and `paper` at their published settings (Gate 3
configuration 0; paper with SARIMA orders by auto_arima once per series, as approved), fitted with seed 0 only (they
are fitted one series at a time with `rwml.CorrectorLSTM`, about 30 s or more per fit); they are not tuned (40
configurations of SARIMA-based fits on 327 series do not fit in the 24-hour cap). `twin(D5)`: D5's tuned
configuration with writing off. The tuned `lstm`.

**Search spaces** (Gate 3's shared space): hidden {12, 24, 48}, lr log-uniform [1e-3, 3e-2], dropout {0, 0.2},
100 epochs, Adam (0.9, 0.98, 1e-9), StepLR 40 / 0.1, batch 1, no shuffling. `lstm`: window k {1, 4, 12}. Candidates:
k = 1 (their design reads single values, as in Stage A), correction epoch {25, 50, 75}; everything else fixed by the
candidate. Configuration 0: hidden 12, lr 0.01, dropout 0.2, k 1, correction epoch 50. Configurations 1 to 39 are
drawn once (`configs()`, seeds 20261125 and 20261126) and are the same draws of the shared settings for every arm.

**Tuning**: every configuration fitted with seed 0 on all 327 meta-train series; score = geometric mean over series
of (validation MASE + 0.01); the best configuration is the arm's tuned default.

**Selection**: each arm's tuned default is fitted with seeds 0, 1, 2 on meta-train and scored on the test parts
(the last 20%) of the meta-train series, which tuning never reads. The selected version is the candidate with the
lowest SGM ratio of test MASE (seed mean per series) to the tuned `lstm`. Its tuned configuration becomes the frozen
default. Reported next to it for every arm: the bootstrap CI of the ratio over meta-train series (stratified by NAB
and M4), Diebold-Mariano better / tied / worse against the tuned `lstm`, the share of training values written, and
the same against `twin(D5)`. Nothing from meta-test is read.

**Implementation and device**: the models of all series that share one configuration are trained side by side in
one process (`scripts/stageB.py`): parameters stacked on a first axis, the sum of the one-sample losses, Adam element
by element with one step count per model. Checked against the one-series Stage A code
(`scripts/stageB_check.py`): the kernel estimate is identical; without dropout D5 writes the same positions on three
series and forecasts agree within 1e-3; the plain LSTM agrees within 3e-6 on two series and within 0.2 on the third,
where differences of 3e-7 after 10 epochs grow with training (perturbing that fit's own initial weights by 1e-6
moves it by 0.05). With dropout 0.2 on the Stage A suite, D5, E1, E3 and C4 pass again (far values 7, 7, 7, 6 of 8);
D7 does not (5.7 of 8; it passed Stage A with 7.0), so its Stage A pass depends on the dropout draws; it stays in
Stage B as approved. Timing, once, for this batched form (327 series, 2 epochs): hidden 12, k 1: CPU 1.1 s, GPU
1.9 s; hidden 48, k 1: CPU 26.8 s, GPU 1.0 s; hidden 48, k 12: CPU 113 s, GPU 6.8 s. The GPU is used for the batched
fits, the CPU for the package rows.

**Stage C** is not started before the user's go; its plan (best version against the tuned `lstm`, default against
default and per-series tuned against per-series tuned with the same budget, 5 seeds, Diebold-Mariano, bootstrap CI
over series, `twin` as control, `reference` and `paper` as rows) is fixed by addendum before it runs.

### Addendum 3 (2026-11-25): the paper row uses fixed SARIMA orders

Written before the comparison rows run. One fit of `variant="paper"` with orders chosen by auto_arima took more than
14 minutes on one meta-train series (stopped); with the fixed orders (1,0,1)(2,1,2,m), m = hidden size, it takes
32 s, as `variant="reference"` (33 s). The paper row of Stage B is therefore `CorrectorLSTM(variant="paper",
auto_order=False)`, as in Stage A, and the docs say so.

### Addendum 4 (2026-11-25): Stage B result

Outputs in `docs/protocol/corrector_lstm_default/stageB/` (`table.md`, `summary.json`, three figures). All 240
tuning runs, the 15 selection refits and the 654 comparison-row fits finished without error. The seed-0 tuning files
were written before the forecasts and written values were added to the output (the training code did not change);
for the six tuned configurations seed 0 was run again with the current code, and validation and test MASE and the
written positions are identical on all 327 series; the full files replace the older ones, which are kept in
`cache_s0_nofields/` on the VM.

**Selected by the rule of addendum 2: E1** (relative threshold z = 3, kernel estimate recomputed without the
flagged steps, gradient correction on the input), tuned configuration 33: hidden 24, lr 0.0023639, dropout 0.0,
window 1 value, correction after epoch 75 of 100. These are the frozen Stage B defaults of the default variant.
E1, D5 and E3 are within 0.002 of each other in SGM ratio; their intervals overlap almost completely.

| arm | test SGM ratio to tuned `lstm` [95% CI] | NAB / M4 | DM better / tied / worse | values written |
|---|---|---|---|---|
| E1 (selected) | 1.0685 [1.0279, 1.1118] | 0.921 / 1.083 | 106 / 114 / 107 | 4.5% |
| D5 | 1.0701 [1.0298, 1.1136] | 0.948 / 1.082 | 105 / 113 / 109 | 4.7% |
| E3 | 1.0700 [1.0295, 1.1133] | 0.939 / 1.083 | 105 / 114 / 108 | 4.2% |
| D7 | 1.0742 [1.0337, 1.1175] | 0.945 / 1.087 | 100 / 115 / 112 | 1.7% |
| C4 | 1.0748 [1.0345, 1.1179] | 0.954 / 1.086 | 100 / 115 / 112 | 1.9% |
| twin(D5), writing off | 1.0841 [1.0438, 1.1276] | 1.000 / 1.092 | 97 / 116 / 114 | 0.0% |
| paper, published settings | 1.1562 [1.1085, 1.2072] | 1.047 / 1.167 | 70 / 112 / 145 | 5.5% |
| reference, published settings | 1.1766 [1.1277, 1.2293] | 1.086 / 1.185 | 69 / 106 / 152 | 18.4% |

Tuned `lstm`: configuration 3, hidden 12, lr 0.0010406, dropout 0.0, window k = 4.

**Findings.** (1) The writing helps the model that does it: D5 against its writing-off twin, SGM ratio 0.987
[0.983, 0.991], DM 133 better / 51 worse. (2) Every candidate is about 7% worse than the tuned plain LSTM on the
meta-train test parts, with the interval above 1; on NAB the candidates are 5 to 8% better, on M4 8% worse. (3) The
gap comes from the window, not from the writing: the candidates are fixed to a window of one value (addendum 2),
the tuned `lstm` chose k = 4, and the twin (window 1, no writing) is 8.4% worse than the tuned `lstm`. In the tuning
curves (validation GM, D5 minus `lstm`, same hidden, lr and dropout): on the 14 configurations with k = 1 D5 is
better on average (-0.024) and the `lstm` is never ahead by more than 0.02; with k = 4 the `lstm` is ahead by more
than 0.02 on 14 of 14 (mean 0.131), with k = 12 on 7 of 12 (mean 0.032). (4) Both published settings
are 16 to 18% worse than the tuned `lstm`.

Stage C is not started; the user decides on the next step.

### Addendum 5 (2026-11-25): Stage B2, the candidates tune their window too

Written and committed before any Stage B2 code runs. Approved by the user on 2026-11-25.

**Reason.** Stage B (addendum 2) fixed the candidates at a window of one value, while the plain `lstm` tuned its
window from {1, 4, 12}. The tuned `lstm` chose k = 4 and every candidate lost to it by about 7%; the tuning curves
(addendum 4) show the gap comes from the window, not from the writing. Stage B2 removes this difference.

**What changes.**
1. Arms: E1, D5 and E3 (the three best of Stage B). C4 and D7 are not carried on.
2. Each arm tunes its window from {1, 4, 12} with the same budget as the `lstm`: the same 40 configurations of
   addendum 2 (configuration 0 = the published setting, k = 1; configurations 1 to 39 the same draws of hidden, lr,
   dropout, k and correction epoch, seeds 20261125 and 20261126), seed 0, scored by the GM of validation MASE + 0.01.
   The `lstm` already tuned on exactly these configurations with the same code; its Stage B tuning and its three
   seeds of configuration 3 are reused, not run again.
3. The method with a window of k values (k = 1 gives the Stage B method unchanged):
   - the state of step t is the cell state after the window that ends at the series value t, s[t-k+1..t]; states
     exist for t from k-1 to the second-last training value, so the first k-1 values are never flagged;
   - flagging (kernel estimate over these states, relative threshold z = 3, E1 recomputed without the flagged steps)
     and the local bound are as in Stage B;
   - the value written is the shared series value s[t] (one value, used by every window that contains it); the new
     value moves the state of the window ending at t towards its estimate, by gradient on the input (E1, D5) or the
     paper's search (E3), with the other k-1 values of that window fixed;
   - a write is kept only if the summed squared loss of all training steps that use s[t] decreases: the step whose
     target is s[t] and the k steps whose input windows contain s[t] (for k = 1: the two steps of Stage B);
     writes are taken in time order, each seeing the values written before it.
4. Writing-off twins: for each candidate, the same configuration (window included) with the correction switched
   off, seeds 0, 1 and 2. A twin trains exactly as the `lstm` at that configuration, so its seed 0 must equal the
   `lstm` tuning run of that configuration; this is checked.
5. Selection, unchanged rule: each arm's best configuration on validation is refit with seeds 0, 1 and 2 and scored
   on the test parts of the meta-train series; the candidate with the lowest SGM ratio of test MASE to the tuned
   `lstm` is selected. Reported: chosen version and frozen defaults, SGM ratio with 95% bootstrap CI (10,000
   resamples stratified by benchmark, seed 12345), NAB / M4 split, Diebold-Mariano better / tied / worse (HLN,
   horizon 1, squared error, 5%), share of training values written, and each candidate against its own twin.
6. Before the tuning runs: a check that the new code with k = 1 reproduces the Stage B results of D5 and E3 at their
   tuned configuration, and a sanity figure of writes with k = 4 and 12 on a few series.

**Unchanged.** Meta-test (addendum 1) stays untouched: no meta-test series is loaded in Stage B2. Stage A, the
split, the data protocol, the scores, and the Stage B results (kept as they are, addendum 4) do not change. Stage C
is not started before the user's go. Code: `scripts/stageB.py` (window option), outputs in
`docs/protocol/corrector_lstm_default/stageB2/`.

### Addendum 6 (2026-11-26): Stage B2 result

Outputs in `docs/protocol/corrector_lstm_default/stageB2/` (`table.md`, `summary.json`, `check.json`, four
figures), made by `scripts/stageB2_report.py`. The 120 tuning runs and the 9 selection runs finished without error.
No meta-test series was loaded.

**Tuning.** All three candidates reach their best validation score at configuration 3, the configuration the
`lstm` chose in Stage B (hidden 12, lr 0.0010406, dropout 0.0, window k = 4; its drawn correction epoch is 50).
Validation GM: E1 1.1140, E3 1.1221, D5 1.1234, `lstm` 1.1341. Across the 40 configurations the candidates are at
or below the `lstm` on almost every one.

**Twins.** Because all three candidates chose the `lstm`'s configuration, each twin is the tuned `lstm` itself:
seed 0 of every twin equals the `lstm` tuning run of configuration 3 exactly (largest differences of validation
and test MASE 0), and the three seeds give ratio 1.0000 with no Diebold-Mariano difference. So the comparison with
the tuned `lstm` and the comparison with the own twin are the same here.

| arm | test SGM ratio to tuned `lstm` = to own twin [95% CI] | NAB / M4 | DM better / tied / worse | values written |
|---|---|---|---|---|
| E1 (selected) | 0.9905 [0.9852, 0.9950] | 0.951 / 0.994 | 127 / 133 / 67 | 2.6% |
| E3 | 0.9915 [0.9877, 0.9949] | 0.967 / 0.994 | 127 / 158 / 42 | 2.1% |
| D5 | 0.9919 [0.9881, 0.9953] | 0.972 / 0.994 | 130 / 142 / 55 | 2.7% |

**Selected by the rule of addendum 2: E1.** The three candidates are within 0.15% of each other and their intervals
overlap; all three lower the test error of the tuned `lstm` by about 0.9%, with intervals below 1, on both NAB
(3 to 5%) and M4 (0.6%).

**Frozen defaults of the default variant (from Stage B2):** E1, that is: cell state of the window ending at each
value, Euclidean distance to the kernel estimate (window 4, sigma 0.3) recomputed without the flagged steps,
relative threshold z = 3 (median + 3 x 1.4826 x MAD), local bound median +/- 3 robust sd of the 5 neighbours on
each side (at least 0.05, within the training range), new value by gradient on the input (Adam, lr 0.05, 101
steps, best kept), a write kept only if the summed squared loss of all training steps that use the value
decreases, in time order, correction once after epoch 50; LSTM hidden 12, window 4, dropout 0.0, Adam lr 0.0010406
(betas 0.9, 0.98, eps 1e-9), learning rate x 0.1 every 40 epochs, 100 epochs, batch 1, no shuffling.

Stage C is not started before the user's go.

### Addendum 7 (2026-11-26): Stage C plan, the meta-test

Written and committed before any meta-test series is loaded. The user gave the go for Stage C on 2026-11-26 and
approved NN5 Daily as part of it (it is on the VM since addendum 1, checksum checked; no new download). Stage C
replaces Gate 4 for the default variant; Gate 4's data handling, metrics and seeds apply unless changed here. It
runs once. Nothing is tuned, changed or re-run after the meta-test results are seen, and they are reported as they
are.

**Data.** The 441 meta-test series of addendum 1: 30 NAB, 300 M4 (50 per frequency), 111 NN5 Daily. Per series as
in Gate 3: the last 500 values, 70 / 10 / 20, z-scored with the training part, MASE with the seasonal periods of the
shared definitions (NN5: 7).

**Arms.**
1. Default against default (the primary comparison): `default` = E1 with the frozen defaults of addendum 6
   (configuration 3: hidden 12, lr 0.0010406, dropout 0, window 4, correction once after epoch 50), against `lstm`
   at its tuned default from Stage B (configuration 3). Seeds 0 to 4. Both use the same configuration, so this
   `lstm` is also `twin(default)`.
2. Per-series tuning with the same budget: for each series and each of `default` (E1, window tuned as in Stage B2)
   and `lstm`, configurations 0 to 29 of the Stage B draws (`configs()`), fitted with seed 0; the configuration with
   the lowest validation MASE of that series is chosen (the first one on a tie); the chosen configuration is run with
   seeds 0 to 4 (seed 0 is the search run). `twin(default, per series)`: for each series, the `lstm` at the
   configuration `default` chose for it, seeds 0 to 4.
   Implementation: every needed configuration is fitted on all 441 series in one batch and each series takes its
   own result, so a twin is exactly the `lstm` run at that configuration (the same computation: same seed, same
   batch, writing off). This is checked once on meta-test with the `twin` arm at a configuration with dropout 0.2.
3. Rows, not tested: `reference` and `paper` at their published settings, seed 0 (addenda 2 and 3).

**Report** (`scripts/stageC_report.py`, outputs in `docs/protocol/corrector_lstm_default/stageC/`): SGM ratio of
test MASE to `lstm` in the same regime with the 95% bootstrap CI (10,000 resamples of series stratified by NAB, M4
and NN5, seed 12345), the same per benchmark; Diebold-Mariano better / tied / worse (HLN, horizon 1, squared error,
5%, loss differential = mean over seeds); share of training values written; `default` against its twin in both
regimes; the critical difference diagram (Friedman, then Nemenyi at 5%) over `default`, `lstm`, `default` per
series, `lstm` per series, `twin(default, per series)`, `reference` and `paper`, on the ranks of the seed-mean test
MASE; figures of the ratios, the per-benchmark split, the configurations chosen per series, and the series with the
most writes (data, values before and after, test forecasts against the observed values).

**Pass rule.** `default` passes if its SGM ratio to the tuned-default `lstm` on meta-test is below 1 and the upper
end of its 95% bootstrap CI is below 1. Only one variant is tested now, so the interval is 95% (Gate 4 used 97.5%
as the Bonferroni correction for two variants); the 97.5% interval is reported next to it. The per-series
comparison and the twin comparisons are reported and do not change the verdict.

**Decision (Gate 5).** If `default` passes, `variant="default"` with the frozen defaults of addendum 6 becomes the
package default, `CorrectorLSTM()`; `reference` and `paper` stay. If it does not pass, the Corrector LSTM ships as a
reference implementation and `docs/methods/corrector_lstm.md` shows the benchmark as it is, losses included.

**Compute.** From the Stage B and B2 timings (x 1.35 for 441 against 327 series): the defaults about 0.3 h, the
search about 1.2 h, the extra seeds of the chosen configurations at most about 4.6 h (if every configuration is
chosen somewhere), on the GPU with 4 to 6 jobs; the `reference` and `paper` rows about 1 h on 6 CPU cores, in
parallel. About 7 h at most, inside the 24-hour cap with what Gates 2, B and B2 used. Order: the defaults first, so
the primary result is known first. Code: `scripts/stageB.py`, mode `stageC`.

### Addendum 8 (2026-11-26): Stage D, a competent base forecaster

Written and committed before any Stage D tuning run. The user asked for Stage D on 2026-11-26 (calling this
addendum 7; that number was already taken by the Stage C plan). Reason: on the Stage C meta-test, repeating the last
value has 29% lower average error than both LSTMs (benchmark page), so CorrectorLSTM's gain was measured on a weak
base model. Stage D fixes the base model first.

**The Stage C meta-test is spent.** Its 441 series are not used for any choice from now on: no tuning, no selection,
no pass or fail. They stay in the published benchmark of Stage C, where the statistical baselines below are added as
extra rows (step 1); those rows change no Stage C result and no default.

**Step 1: statistical baselines** (`scripts/baselines.py`), on the meta-test (leaderboard) and on meta-train (the
reference for step 2). Same data handling as the LSTMs (last 500 values, 70 / 10 / 20, z-scored with the training
part, one-step forecasts over validation and test, parameters estimated on the training part only and not
refitted, MASE with the seasonal periods of the shared definitions): naive; seasonal naive (period m; equal to naive
where m = 1); ETS (statsmodels ETSModel, additive errors, trend none / additive / damped x seasonal none / additive,
chosen by AICc); Theta (theta = 2, SES with drift, additive seasonal adjustment when the lag-m autocorrelation is
significant at 90%); ARIMA (pmdarima auto_arima, stepwise, AIC, seasonal with period m when m > 1; forecasts by the
Kalman filter of the chosen SARIMAX with its estimated parameters). No package is installed (statsmodels 0.15.0 and
pmdarima 2.1.1 are on the VM).

**Step 2: input options and tuning on meta-train only** (`scripts/stageD.py`). New options for both the plain LSTM
and CorrectorLSTM:
- input: `raw` (Stage C), `diff` (the k first differences of the last k + 1 values; forecast = last value + output),
  `revin` (the last k values minus their mean, divided by sqrt(variance + 1e-5), RevIN without the learned affine
  part; forecast = mean + sd x output). The loss is always the squared error of the forecast of the scaled value.
- window: `4`, `P` (one seasonal period) or `2P` (two), with P = max(m, 4): NAB, M4 yearly, weekly, daily and
  quarterly 4 and 8; monthly 12 and 24; hourly 24 and 48; NN5 7 and 14 (so P and 4 coincide where m <= 4).
- CorrectorLSTM keeps the frozen method of addendum 6; with another input the state of value t is the cell state
  after the input span that ends at t, the new value is found by gradient through the input transform, and a write
  is kept only if the summed squared loss of every training step that uses the value (as target or inside an input
  span) decreases. With input `raw` the code reproduces the Stage B / C trainer exactly (checked: identical
  parameters and writes on 41 meta-train series, 3 epochs).

Grid and budget, the same for both arms (`configs()` of `scripts/stageD.py`, 46 configurations): configuration 0 =
the Stage C default (raw, window 4, hidden 12, lr 0.0010406, dropout 0, correction epoch 50); configurations 1 to 45
= 5 draws of hidden {12, 24, 48}, lr log-uniform [1e-3, 3e-2], dropout {0, 0.2}, correction epoch {25, 50, 75}
(seed 20261127) crossed with the 3 inputs and the 3 windows. 100 epochs, Adam (0.9, 0.98, 1e-9), lr x 0.1 every 40
epochs, batch 1, no shuffling. Each configuration fitted with seed 0 on the 327 meta-train series; score = GM over
series of (validation MASE + 0.01); the best configuration of each arm is its tuned default. Selection runs (seeds
0, 1, 2, scored on the test parts of the meta-train series, which tuning never reads): the tuned `lstm`; the tuned
E1; E1 at the tuned `lstm`'s configuration ("same base"); E1's own writing-off twin.

**Report after step 2, before any confirmation run** (the user decides then): the tuned configurations; SGM ratio
of test MASE with 95% bootstrap CI (10,000 resamples stratified by NAB and M4, seed 12345) and Diebold-Mariano
better / tied / worse for: tuned `lstm` against the Stage C `lstm` (configuration 0), against each baseline on M4
(and per M4 frequency) and on NAB; E1 on the same base against the tuned `lstm`; E1 tuned against its twin; share
written. Goal: the tuned `lstm` at least matches the naive and the statistical baselines on M4 (SGM ratio <= 1);
the report says plainly where it does not.

**Step 3: fresh test set.** The Stage D confirmation never reads a series used before:
- M4: series with at least 150 values and no missing value (as addendum 1) that are not in `split.json` and, for
  Monthly (the only frequency earlier experiments read), not in any earlier draw (a list of the names used earlier, the
  showcase series, the first 250 of the file, the draws 2027 to 2033 and the HSD pools). Stratified by frequency:
  all remaining Yearly series (9; addendum 1 used 100 of the 109 eligible) and 120 each of Quarterly, Monthly,
  Weekly, Daily and Hourly, drawn with seed 20261128: 609 series. Only names and lengths are read to draw them.
- One new Monash dataset, proposed: Melbourne Pedestrian Counts (Zenodo record 4656626, `pedestrian_counts_dataset.zip`,
  4,587,054 bytes, md5 420043b57ed8577564d299742e8acf97, CC BY 4.0 on the record; original source City of
  Melbourne open data), 66 hourly series of 576 to 96,424 values, no missing values, m = 24. Not downloaded; it
  is downloaded only after the user's go, its checksum checked, and fixed by addendum before the confirmation.
- Per series as before: last 500 values, 70 / 10 / 20, z-scored with the training part.

**Step 4: Stage D confirmation, once, after the user's go.** Arms: the tuned `lstm` (the improved base) and
CorrectorLSTM on the same base (E1 at the tuned `lstm`'s configuration), seeds 0 to 4; E1 at its own tuned
configuration and its twin, seeds 0 to 4 (reported); the Stage C `lstm` and E1 (configuration 0), seeds 0 to 4
(reported); the five baselines. Pass rule: CorrectorLSTM on the same base passes if its SGM ratio of test MASE to the
tuned `lstm` is below 1 and the upper end of its 95% bootstrap CI (stratified by M4 frequency and the Monash
dataset) is below 1. Reported as in Stage C: per benchmark and frequency, Diebold-Mariano, share written, the
leaderboard with all baselines, and the gain distribution of the Stage C post-hoc analysis (labelled as such).
Nothing is tuned or changed after the results are seen. The package defaults change only if the user decides so
after Stage D.

### Addendum 9 (2026-11-27, night): Stage D confirmation details

Written and committed before any confirmation run and before the step 2 result is known; the user was asleep and
had set the rules of the night (`docs/protocol/NIGHT_LOG_20261127.md`), which this addendum follows.

**Go condition (the user's).** The confirmation runs tonight only if (a) the Stage D plan is committed (addendum 8,
`35838dd`), (b) on meta-train validation the selected base LSTM beats naive and Theta (GM of validation MASE + 0.01
over the 327 meta-train series lower than each of theirs, seed 0 of the tuning), and (c) the fresh test set is
committed before it is loaded (`stageD/fresh_split.json`, commits `69dbf40` and `0d22a2a`). If (b) fails, Stage D
stops after step 2 and the report says so.

**Fresh test set.** 609 M4 series (addendum 8) and the 66 series of Melbourne Pedestrian Counts (Zenodo 4656626,
CC BY 4.0, checksum checked; hourly, m = 24, windows P = 24): 675 series, last 500 values each, 70 / 10 / 20, as
before.

**Write space.** With differenced input CorrectorLSTM can write the level value (the method so far) or the
difference (every later value moves with it). The choice is made on meta-train before the confirmation: on the
tuned LSTM's configuration, both, seeds 0 to 2; the lower GM of validation MASE + 0.01 (seed mean per series) is
used. If the tuned LSTM's input is not `diff`, level writes only.

**Arms on the fresh set**, seeds 0 to 4 (one batched fit per configuration and seed, as in Stage C): the tuned LSTM
(`lstm`); CorrectorLSTM on its configuration with the chosen write space (`corrector`, the primary arm); the Stage C
default pair (configuration 0, `lstm_c0` and `corrector_c0`); CorrectorLSTM at its own tuned configuration and its
twin, reported only; the five baselines (naive, seasonal naive, ETS, Theta, ARIMA; `scripts/baselines.py`).

**Pass rule** (addendum 8): `corrector` against `lstm`, SGM ratio of test MASE below 1 and the upper end of the 95%
bootstrap CI below 1 (10,000 resamples of series, stratified by M4 frequency and the pedestrian dataset, seed
12345). Reported with it: the same per stratum, Diebold-Mariano better / tied / worse, share written, `lstm`
against every baseline, the leaderboard of all entries, the post-hoc gain distribution (labelled post-hoc). Raw
results in Parquet (`stageD_confirm`, schema of `rwml.bench.results`) with a manifest. Nothing is tuned or changed
after the results are seen.

### Addendum 10 (2026-11-27): the user's decisions after Stage D; data terms

**Decisions of the user (2026-11-27, morning)** on the night log's list (`NIGHT_LOG_20261127.md`, "Decided for the
user, to confirm"): items 1 (addendum numbers), 2 (write space chosen after the base, on validation), 4 (all names
seen before excluded from M4 Monthly) confirmed. Item 5: the Stage D base becomes the default of `CorrectorLSTM()`
with the confirmed read and write: `input="diff"`, `window=None` (one seasonal period, max(`season`, 4), with the new
argument `season`; None = not seasonal, window 4), hidden 24, lr 0.002982753918930202, dropout 0.2, 100 epochs, lr /
10 every 40 epochs, correction before epoch 75, level writes, the read and write of addendum 6 unchanged. On this
base writing adds 0.17% on average (0.9983 [0.9973, 0.9991]; per series -2.3% worst, +24.5% best, post-hoc); most of
the accuracy gained since Stage C comes from the base. The confirmed numbers come from the batched trainer
(`scripts/stageD.py`); the package computes the same model (`tests/test_input_options.py`), with dropout masks
drawn from a different position of the random stream, as the batched trainer draws them for all series at once.

**Melbourne Pedestrian Counts, terms** (item 3, the user: OK, record the City of Melbourne terms). The Monash
archive's copy (Zenodo record 4656626, version 3, counts up to 2020-04-30) is licensed Creative Commons Attribution
4.0 International. Its source, the City of Melbourne's Pedestrian Counting System, is published on the City's open
data portal (data.melbourne.vic.gov.au, dataset `pedestrian-counting-system-monthly-counts-per-hour`) under the
licence "CC BY" with the licence URL of CC BY 4.0 (the portal's catalogue metadata, read 2026-11-27; no attribution
wording is set there, the publisher is data.melbourne.vic.gov.au, the owner the City of Melbourne Open Data Team).
The portal's data policy and disclaimer pages could not be read as text (they render in the browser only), so their
wording is not recorded here. Attribution used in this project: "Melbourne Pedestrian Counts, City of Melbourne
Pedestrian Counting System (CC BY 4.0), via the Monash Time Series Forecasting Archive (Godahewa et al., 2021;
Zenodo 4656626, CC BY 4.0)".
