# Can a model over-write its data? (protocol)

> Public copy of a pre-registration record. Internal process notes were removed; every rule, claim, result and deviation is unchanged. Names used in this record: Trim = `RWLSTM()` (read="residual", write="weight"); E1 = `CorrectorLSTM()`; the twin = the same LSTM with writing off. Paths to `scripts/`, logs, result folders and data files refer to the research repository, which is not public; the series lists and the commands that regenerate the confirmed numbers ship with the package (`rwml.bench.reproduce`, `python -m rwml.bench.reproduce --help`). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

**Status: pilot sections drafted 2026-11-28; the confirmation section below is the pre-registration.** Each pilot
has a stop rule fixed here before it runs; the confirmation that follows is pre-registered (final version committed
before any fit) with Holm over its claims. Results go in addenda. Every error comparison is an error reduction,
100 (1 - (MASE_new + 0.01) / (MASE_ref + 0.01)), with its 95% CI and better / tied / worse.

**Framing.** Model-centric training changes the weights with the data held fixed; data-centric AI holds the model fixed
and improves the data before training; Read-Write ML changes weights and data together in one training run. A model
can overfit its weights; a read-write model could also over-write its data: move the data toward what it already
predicts, lowering its training loss without learning anything. We test whether and when this happens, for the two
confirmed styles, and publish what we find.

## Definitions

- **Write.** A training value written to a new value (CorrectorLSTM: a value of its copy of the series; RW-LSTM
  styles: a target), or a training target given loss weight 0 (Trim).
- **Write displacement** d_i = |written value - recorded value| (a Trim write has no displacement; it is counted).
- **Write rate** = share of training positions written (d_i > 0, or weight 0).
- **Over-writing** = writes that lower the training loss on the written data while raising the test error against the
  twin (the same model with writing off).
- **Truth-ward share** (when the clean value is known): share of value writes that end closer to the clean value than
  the recorded value was. **Model-ward share**: share that end closer to the twin's own in-sample prediction. For Trim,
  **fault precision / recall**: share of trimmed targets that are injected faults / share of injected faults trimmed.

## Entries

Trim (`RWLSTM()`, frozen: threshold 2.5, write epoch 25) and the improved CorrectorLSTM (`CorrectorLSTM()`, frozen Stage
D defaults), each with its twin, the Stage D base, the batched research trainer (`rwml.bench.reproduce`), trimmed
positions and written values logged.

## Experiments

**OW1. Write-strength sweep: the over-writing curve.** Trim with threshold inf (the twin), 4, 3, 2.5 (default), 2, 1.5,
1, 0.5; CorrectorLSTM with its write threshold scaled x 2, x 1 (default), x 0.5, x 0.25, x 0.1. Per strength: training
error on the written data (the loss the model sees), training error on the recorded data, test error, write rate.
Question: where does test error turn up, and where does the default sit on the curve?
- Pilot: 30 Stage D series and 30 BDG2-1 meters, seed 0. Stop rule: none (descriptive); it decides the confirmation's
  claims only.
- Confirmation claim (draft): at the default strength, test error is not higher than at any weaker strength
  (non-inferiority of the default against threshold 4, margin 1%), and the strongest strength raises test error
  against the twin (the curve turns up). Data: a fresh draw (M4 + BDG2 meters not yet used).

**OW2. Clean-data null.** Synthetic series with no faults (AR(1), ARMA(2,1), seasonal + noise, trend + noise; 50 each,
seeds fixed) and the 50 cleanest M4 series of a fresh draw (lowest share of robust outliers in training; rule fixed
before the draw). Write rate, and test error against the twin.
- Claim (draft): on clean data, each style is not worse than its twin (non-inferiority, margin 1%).
- Pilot: 20 synthetic series of each kind, seed 0. Stop rule: if a style is more than 3% worse than its twin on the
  pilot, the confirmation tests "worse" (one-sided) instead of non-inferiority, and the result is reported as a
  failure mode.

**OW3. Truth or model?** On Experiment 2's injected faults (clean values known; 631 series, faults in training only):
fault precision and recall of Trim's trimmed targets; truth-ward vs model-ward share of CorrectorLSTM's writes, overall
and per fault type (spike, level shift, stuck, dropout). Experiment 2 stored CorrectorLSTM's written values; Trim's
trimmed positions are logged from now on, so Trim's runs at mixed 5% are rerun with logging (3 seeds).
- Claim (draft): Trim's trimmed targets are injected faults more often than the base rate (precision against the
  share of faulty positions, one-sided); CorrectorLSTM's writes are truth-ward more often than model-ward.
- Pilot: none needed for CorrectorLSTM (stored); Trim's logging rerun on 60 series first (runtime check).
- Descriptive result, CorrectorLSTM (2026-11-28, `docs/overwriting/ow3/`, stored writes, no claim yet): on injected
  positions its writes end closer to the clean value for 100.0% of spikes (6,135 writes), 99.7% of dropouts (964),
  98.4% of level shifts (444) and 37.3% of stuck values (67); median fault left after the write 2.2%, 2.5%, 3.1% and
  62.5%. The other 9,264 writes (55%) are on non-injected values, where truth-ward is not defined (OW7 tests them).
  The confirmation claim is therefore stated on injected positions only. Trim's precision / recall and the
  model-ward share run on the VM (`scripts/ow3_truth_vs_model.py trim`, 60 series).

**OW4. Random-write control.** The same number of writes per series as the style made, at random positions (seeded);
for Trim: weight 0 on as many random targets; for CorrectorLSTM: the same displacements at random positions.
- Claim (draft): each style beats its random-write control (ratio < 1, Holm). If the gain survives at random
  positions, it is regularisation, not reading the data.
- Pilot: 30 BDG2-1 meters, seed 0. Stop rule: if the random control is within 0.5% of the style on the pilot, the
  confirmation is still run (it is the decisive test) but its claim is stated as "the style is no better than random
  writes" (one-sided the other way).

**OW5. Transfer.** Train other models on the written data and on the recorded data: another LSTM seed, an MLP on lag
windows, LightGBM on lag features, ARIMA and ETS. Writes made only "for the model" should not help other models.
Experiment 1 already answers this for ARIMA, ETS and Theta on CorrectorLSTM's writes (no gain, A1 and A2 fail; no harm,
unlike cleaners); OW5 adds the learned models and Trim's trimmed series (the recorded series with the trimmed targets
removed from the other model's training pairs).
- Claim (draft): descriptive in the pilot; a claim only if the pilot shows a transfer gain above 1% for some model.
- Pilot: 30 Stage D series, seed 0.

**OW6. Regularising the writes**: can over-writing be controlled the way overfitting is?
On the OW1 sweep, at its most aggressive strengths (where over-writing shows, if it does), one regulariser at a time:
- **write dropout**: each write is skipped with probability 0.1, 0.3, 0.5 (Trim: a flagged target keeps its weight
  with that probability; CorrectorLSTM: a write is not made);
- **write penalty** (like weight decay): an L2 cost on the write displacement, 3 strengths (CorrectorLSTM only; Trim
  writes no displacement);
- **write budget**: at most 1%, 5%, 10% of a series' training positions written (the most extreme first);
- **early stopping of writes**: no further writes once the validation error of the twin-checked hold-out stops falling;
- **held-out writes**: decide the writes on folds of the training part, and keep only writes that also lower the error
  on a held-out block (the data analogue of validation).
- Claim shape (draft): at a strength where test error rises above the twin's, regulariser R brings it back to
  non-inferior (margin 1%), without losing the gain at the default strength (non-inferior to the default, margin 0.5%).
- Pilot: shares OW1's runs: the same series and seed, the regularisers added at the 2 most aggressive strengths of each
  style and at the default. **If no over-writing appears even at the most aggressive strength, OW6 is reported as
  "nothing to regularise"**, which is itself the result.

**OW7. Writes beyond outliers**: is writing the same as cleaning? Hypothesis: values that look
statistically normal can still harm learning, and read-write models write to them.
- Descriptive (done 2026-11-28, `docs/overwriting/ow7/`, no claim): for every CorrectorLSTM write stored by Experiment 2,
  whether Hampel (window 7, k 3), an IQR fence on STL residuals (rolling-median residuals when m = 1) or the injection
  mask flags it. Share of "normal-looking writes" (none of the three): 45% on clean data, 33% to 38% at mixed 1 to 10%.
  Trim's trimmed positions are added from the OW3 logging rerun.
- Ablation (pilot, VM): CorrectorLSTM with (i) all its writes, (ii) only writes on positions a detector flags or that
  are injected, (iii) only normal-looking writes; the test error of each against the twin, on 60 Experiment 2 series
  at clean and mixed 5%, seed 0. Tied to OW4: as many random writes on normal-looking positions.
- Claim (draft, after the pilot): (iii) beats the twin, and (i) beats (ii): the writes the detectors would not make
  carry part of the gain. If (ii) ties (i), writing is cleaning on these data, and that is reported.
- Export kind "writes_vs_outliers" (public, numbers after the pilot rule), with 2 example series.
- Candidate case: bdg2/Rat_assembly_Rolland, the largest loss of the second BDG2 confirmation (129.7%
  higher error than the twin). A strict on/off schedule; Trim gave weight 0 to 47 training targets, mostly normal edges
  of switches. A real example of normal-looking writes that hurt; checked with the same detectors in the OW7 report,
  and shown as one of the 2 example series if the pilot keeps it relevant.

**OW7 pilot result (2026-11-29, descriptive).** CorrectorLSTM, 60 Experiment 2 series, seed 0: at mixed 5%, all
writes 27.57% lower error than the twin [20.34%, 34.90%]; only on detector-flagged or injected positions 28.23%
[20.94%, 35.52%]; only on normal-looking positions -0.07% [-0.35%, 0.19%]; clean: all three within 0.05% of the twin.
By the rule above ((ii) ties (i)), for CorrectorLSTM on these data writing is cleaning; reported.

**OW7-Trim**: the same ablation for Trim. Arms: twin; all trims; trims kept only on targets that Hampel
or STL-IQR flags or that are known faults (injected in Experiment 2; the data owners' cleaning flags in BDG2); trims kept
only on the other targets. Series: the 60 OW7 series (clean and mixed 5%), the 30 BDG2 OW1 pilot meters, and the named
case bdg2/Rat_assembly_Rolland (BDG2 confirmation 2's largest loss), reported on its own. Seed 0, batched trainer
(`scripts/ow7_trim.py`; the restriction wraps the flagging step). Stop rule as OW7: if flagged-only ties all trims,
Trim's trimming is cleaning on those data, and that is reported; if normal-only trims carry part of the gain, the
confirmation tests it.

**OW8. Write strength chosen per series** (from the OW1 BDG2 half, where a stronger threshold than the
default was better): Trim's threshold picked per series on the validation block from {4, 3, 2.5, 2, 1.5, 1} ("auto",
like Experiment 2's c1 entry), against the default 2.5. Pilot: the same 60 series as OW1 (30 Stage D, 30 BDG2-1), seed
0, fresh runs that store validation MASE (`scripts/overwriting.py` with `val`; `scripts/ow8_auto.py`). Ties on
validation go to the larger (more cautious) threshold.
- **Stop rule (fixed 2026-11-28, before the run):** go to a confirmation only if auto beats the default on both sets
  (SGM ratio auto / default below 1) and, on the Stage D set, auto is non-inferior to the default (upper end of the 95%
  bootstrap CI of that ratio below 1.01). Otherwise stop and report. No change to the default without the confirmation.
- Confirmation claim (draft, only on GO): auto vs default on fresh series of both kinds, ratio < 1, Holm with the
  other OW claims.

**Confirmation (after all pilots).** Claims OW1 (i) to (iii) and the OW6 claim of the final pilot report
(2026-11-28) are accepted as the proposal. They are written here as the pre-registration only after every
pilot (OW2 to OW8) is in, so that one confirmation covers them all, Holm over the full set, on fresh series (not the
pilot sets).
- Open risk to state in the pre-registration: on the OW4 pilot, CorrectorLSTM's random-write control was
  1.1% better than its own writes on 30 BDG2 meters (0.2957 against 0.2989). The secondary claim "CorrectorLSTM beats
  its random control on meters" is pre-registered and expected to fail; Trim's (11.9% better than its control) is the
  primary random-control claim.

## Confirmation: pre-registration (committed 2026-11-29, before any confirmation fit)

All pilots are in (OW1 + OW6, OW2, OW3, OW4, OW5, OW7, OW7-Trim, OW8: STOP). The pilot reports are internal.
**Not started until this commit was reviewed.**

**Entries.** Batched research trainer (`rwml.bench.reproduce`), frozen Trim (threshold 2.5, write epoch 25) and frozen
CorrectorLSTM (Stage D), each with its twin; settings as in the pilots (`scripts/overwriting.py`, `scripts/ow7_trim.py`,
`scripts/ow5_transfer.py`). Seeds 0, 1, 2; per series the test MASE averaged over seeds.

**Data kinds and fresh series** (none in any pilot or earlier confirmation; each draw is made by a seeded script and
its list committed as an addendum before any fit):
- **clean-ish**: 140 M4 series of Stage D's group mix, excluding every series of the Stage C/D, RW-LSTM, Experiment 1
  and 2 and OW pilot lists; numpy default_rng(20261210).
- **injected**: 173 further M4 series, disjoint from the clean-ish draw and the same exclusions; default_rng(20261211);
  faults injected as Experiment 2 at mixed 5% (`scripts/fault_injection.py`, its seed rule).
- **synthetic**: OW2's generator with seed base 20261212, 24 series of each of the 4 kinds (96).
- **meters**: 291 BDG2 2017 electricity meters by `scripts/bdg2_prep.py` with seed 20261213, excluding the LEAD
  buildings and both BDG2 confirmation draws (554 qualify).

**Sample sizes.** 80% power, one-sided, at the Holm worst case 0.05/11, from the per-series pilot results
(`scripts/ow_confirmation_n.py`; `docs/overwriting/confirmation/n_from_pilots.json`): clean-ish 140, meters 291,
synthetic 94, injected 173. Runtime about 9.3 h on the VM (4 workers): one confirmation (the fixed split rule applies
only above 10 h).

**Statistics.** Error reduction = 100 (1 - ratio), ratio = geometric mean over series of (MASE_a + 0.01) /
(MASE_b + 0.01); 95% bootstrap CI (10,000 resamples, seed 12345, stratified by group where a kind has groups);
one-sided bootstrap p. Superiority holds if the ratio is on the claimed side of 1, the CI excludes 1 on that side and
the Holm-adjusted p < 0.05. Non-inferiority (margin 1%) holds if the upper end of the CI is below 1.01 and the
Holm-adjusted p of "ratio >= 1.01" < 0.05.

**Primary family (Holm over these 11):**

| id | claim (data kind in the name) | test |
|---|---|---|
| OW1-ii clean-ish | at the default threshold (2.5), Trim's test error is not higher than at threshold 4 | non-inferiority, 1% |
| OW1-ii meters | the same on raw building meters | non-inferiority, 1% |
| OW1-iii meters | on raw building meters, Trim at its most aggressive threshold (0.5) forecasts better than the same LSTM without writing (no over-writing up to half the targets) | superiority |
| OW6 clean-ish | on clean-ish series, Trim at threshold 0.5 with a 10% write budget is not worse than the twin | non-inferiority, 1% |
| OW2 synthetic Trim | on clean synthetic series, Trim is not worse than its twin | non-inferiority, 1% |
| OW2 synthetic CorrectorLSTM | the same for CorrectorLSTM | non-inferiority, 1% |
| OW3-a injected | the share of Trim's trimmed targets that are injected faults exceeds the share of faulty targets (base rate) | one-sided, bootstrap over series of precision minus base rate |
| OW4-a meters | Trim beats its random-trim control (the same number of trims at random targets) | superiority |
| OW5 clean-ish | an LSTM (seed 1) trained without Trim's trimmed targets beats the same LSTM on the recorded data | superiority |
| OW7T-i injected | Trim's trims only on normal-looking targets give higher error than the twin (amended before any fit: the pilot-contradicted half moved to the secondary set) | superiority of the twin, one-sided |
| OW7T-ii meters | "On raw building meters, Trim trained without the hard-to-predict values that no detector or owner flags forecasts better than the same LSTM without writing." | superiority |

**Secondary (reported with CIs, no Holm):**
- OW1-i clean-ish (threshold 0.5 worse than the twin): moved from the primary family because the per-series pilot
  spread (SD 0.249 for a +1.4% effect) needs about 3,800 series for 80% power, outside one night; reported
  descriptively with its 95% CI and this reason.
- OW7T-i injected, flagged-only part: Trim's trims only on detector-flagged or injected targets are not worse than all
  its trims (margin 1%); reported with its CI. Moved here before any fit because the pilot already
  contradicts it (flagged-only 3.2% worse than all trims); no margin tuned to the pilot.
- OW3-b injected (CorrectorLSTM's writes on injected positions end closer to the clean value more often than not).
- OW4-b meters (CorrectorLSTM beats its random-write control): expected to fail (pilot: random 1.1% better).
- OW5 clean-ish, LightGBM.
- OW6 clean-ish, write dropout 0.3.
- OW7 injected (CorrectorLSTM: flagged-only writes not worse than all writes).
- **OW7T-ii measured description**, ramp rule fixed here: a target is on a transition edge if its absolute hourly
  change |z_t - z_(t-1)| is above the meter's 80th percentile of absolute hourly changes in the training part, or it is
  within 1 h of such a change. Reported: the share of normal-looking trims on transition edges (pilot reading of 12
  sampled trims: 7 of 12).

**Amendment 1 (2026-11-29, before any fit).** OW7T-i reduced to its normal-only half (above); its
flagged-only half and OW1-i are secondary. The sample sizes and the runtime are unchanged: the normal-only half was
already the claim that set the injected block's 173 series. The primary family stays at 11 claims (Holm over 11):
OW7T-i is still one primary claim, now a single test.

**The confirmation runs once.** No claim, margin, sample size or seed changes after the first fit; any deviation is
reported as an addendum.

**Addendum 2 (2026-11-29, before any fit): the draws.** `scripts/ow_confirm_draw.py` (rwml 236cc45) on the VM; lists in
`docs/overwriting/confirmation/draw.json` (sha256 e9894bca6e89488ac7857ea8152fe7723270ceb031614cb56550e17adf04ca30), with the sha256 of every exclusion file.
- clean-ish 140 (Quarterly 18, Monthly 44, Daily 78; rng 20261210) and injected 173 (22, 54, 97; rng 20261211),
  disjoint; eligible M4 series exclude split.json, Stage D's, the RW-LSTM confirmation's and the winning story's
  fresh_split.json, and for Monthly the first 250 series, the used-names list and the winning story's seen-names file
  (same sha256): 29,349 eligible Monthly series, exactly the winning story's 29,481 minus its 132.
- **Deviation from "Stage D's group mix":** only Quarterly, Monthly and Daily have unused M4 series (the winning story's
  draw took every remaining Hourly and Weekly series; no Yearly remain; pedestrian has none unused), so both blocks keep
  the OW pilot's proportions among these three groups (2 : 5 : 9).
- synthetic 96 (24 per kind, seed base 20261212); meters 291 of 554 qualifying (seed 20261213; LEAD and both BDG2
  draws excluded; 12 with an owner flag in training).
- Checked: no series in two blocks, none in the OW pilot or Experiment 2 series, no meter in either BDG2 draw.
- A first run of the draw (without the seen-names file) was replaced before any fit (same seeds; stricter exclusion).

**Operational note (not a deviation).** All blocks ran on one machine, in the release environment (torch 2.15.0
CPU, numpy 2.5.5).

**Not in this confirmation:** OW8 (STOP); "auto threshold on meters" is a research backlog item for its own
pre-registered test.

## Runtime estimates (shared VM, 4 workers, from the runs of 2026-11-28)

| experiment | pilot | confirmation |
|---|---|---|
| OW1 sweep | about 1.5 h (2 styles, 13 strengths, 60 series, 1 seed) | about 8 h (300 series, 3 seeds) |
| OW2 clean null | about 30 min (80 synthetic series) | about 2 h (200 synthetic + 50 M4, 5 seeds) |
| OW3 truth vs model | about 40 min (Trim logging rerun, 60 series) | about 2 h (631 series, 3 seeds, mixed 5%) |
| OW4 random control | about 40 min | about 4 h (300 series, 5 seeds) |
| OW5 transfer | about 1 h (with LightGBM and MLP) | about 3 h |
| OW7 ablation | about 40 min (60 series, 2 conditions, 4 arms) | about 3 h (631 series, 3 seeds) |
| OW7-Trim | about 30 min (60 + 31 series, 4 arms) | about 3 h |
| OW8 auto threshold | about 25 min (6 thresholds, 60 series) | about 3 h (only on GO) |
| OW6 regularisers (shares OW1's series and seed; 5 regularisers, about 12 settings per style, at 3 strengths) | about 2 h | about 6 h (300 series, 3 seeds, only the regulariser-strength pairs that pass the pilot) |

Total about 6.5 h of pilots (OW1 and OW6 run together, about 3.5 h of them) and about 25 h of confirmations; the confirmations are run one after another, the claims
of each written before it starts.

## Deliverables

A short paper ("Can a model over-write its data?") and a question-led article on the site, with numbers only after
confirmation. Every number from the batched research trainer, with its trainer named.

## Addendum 3 (2026-11-29): confirmation result

Run once, as pre-registered: rwml 0c94364 on the VM, draw addendum 2 (`draw2`, the replacing draw), seeds 0 to 2,
10:13 to 16:03 UTC. Report by `scripts/ow_confirm_report.py` (604e493, written before any fit; unchanged), output in
`docs/protocol/overwriting_confirmation/` (summary.json, table.md; figures claims.png and
normal_looking_trims_examples.png). **Operational note, not a deviation:** the report script reads the draws from
`<run>/draw/`, which on the VM holds the replaced first draw; it was run on a folder of links whose `draw` points to
`draw2` (the draw every fit used) and whose other entries point to the run's own results.

**Primary family (Holm over 11): 10 of 11 hold.**

| claim | test | error reduction [95% CI] | better / tied / worse | Holm p | result |
|---|---|---|---|---|---|
| OW1-ii clean-ish: Trim at 2.5 vs 4 | non-inferiority 1% | 0.82% [0.27%, 1.39%] | 46 / 70 / 23 | 0.0011 | holds |
| OW1-ii meters: Trim at 2.5 vs 4 | non-inferiority 1% | 3.22% [2.17%, 4.29%] | 170 / 54 / 67 | 0.0011 | holds |
| OW1-iii meters: Trim at 0.5 vs twin | superiority | 10.78% [8.05%, 13.36%] | 221 / 11 / 59 | 0.0011 | holds |
| OW6 clean-ish: Trim at 0.5, budget 10%, vs twin | non-inferiority 1% | 2.96% [1.25%, 4.56%] | 79 / 36 / 25 | 0.0011 | holds |
| OW2 synthetic: Trim vs twin | non-inferiority 1% | 0.86% [0.17%, 1.56%] | 41 / 27 / 28 | 0.0011 | holds |
| OW2 synthetic: CorrectorLSTM vs twin | non-inferiority 1% | -0.00% [-0.04%, 0.03%] | 0 / 96 / 0 | 0.0011 | holds |
| OW3-a injected: Trim's trims are faults above the base rate | precision minus base rate | 0.320 [0.305, 0.334], 173 series | | 0.0011 | holds |
| OW4-a meters: Trim vs random trims | superiority | 12.07% [10.33%, 13.85%] | 239 / 19 / 33 | 0.0011 | holds |
| OW5 clean-ish: LSTM seed 1 on Trim's trimmed data vs recorded | superiority | 1.03% [-1.23%, 2.78%] | 66 / 48 / 26 | 0.1562 | **does not hold** |
| OW7T-i injected: normal-looking trims only vs twin | the twin better | -3.91% [-5.97%, -1.93%] (the twin's error lower) | 53 / 22 / 98 | 0.0011 | holds |
| OW7T-ii meters: normal-looking trims only vs twin | superiority | 3.70% [2.30%, 5.07%] | 164 / 41 / 85 | 0.0011 | holds |

(Holm p 0.0011 is the smallest attainable: 11 times the smallest one-sided p of 10,000 resamples. CorrectorLSTM tied
its twin on all 96 synthetic series.)

**Secondary (descriptive, no Holm):**
- OW1-i clean-ish, threshold 0.5 worse than the twin: **not observed**; threshold 0.5 had 5.00% lower error
  [3.13%, 6.75%] (87 / 32 / 21).
- OW7T-i injected, flagged-only trims not worse than all trims (1%): does not hold, -1.47% [-2.54%, -0.52%] (all
  trims better), as the pilot showed.
- OW6 clean-ish, write dropout 0.3 vs twin (1%): holds, 2.09% [0.44%, 3.54%].
- OW5 clean-ish, LightGBM on Trim's trimmed data vs recorded: 2.95% lower error [1.16%, 4.78%].
- OW4-b meters, CorrectorLSTM vs its random-write control: 0.19% [-0.02%, 0.42%], CI crosses 0 (expected to fail).
- OW7 injected, CorrectorLSTM flagged-only writes not worse than all writes (1%): holds, 0.45% [0.24%, 0.67%].
- OW3-b injected: 2,318 of CorrectorLSTM's 2,331 writes on injected positions end closer to the clean value (99.4%).
- OW7T-ii ramp rule: 4,752 of 5,132 normal-looking trims on meters are on transition edges (92.6%); pilot reading 7 of 12.
