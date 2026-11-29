# Second BDG2 confirmation: replication, and the trimming guard

> Public copy of a pre-registration record. Internal process notes were removed; every rule, claim, result and deviation is unchanged. Names used in this record: Trim = `RWLSTM()` (read="residual", write="weight"); E1 = `CorrectorLSTM()`; the twin = the same LSTM with writing off. Paths to `scripts/`, logs, result folders and data files refer to the research repository, which is not public; the series lists and the commands that regenerate the confirmed numbers ship with the package (`rwml.bench.reproduce`, `python -m rwml.bench.reproduce --help`). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

**Status: FINAL (2026-11-28, committed before any fit).** Finalised after the draw (addendum 1). Not run before Experiment 2 has finished. Results go in addenda, never into this text.
Every result is an error reduction, 100 (1 - (MASE_new + 0.01) / (MASE_ref + 0.01)), with its 95% CI and better / tied /
worse.

**Why.** The first BDG2 confirmation (`bdg2_confirm.md`) confirmed Trim against its twin (10.32%) and the average of
Trim and ARIMA (C1) against ARIMA (3.99%; 3.18% without 4 zero-scale meters). An analysis of stored results (ops report
`2026-11-28-1210-trim-weakness-report.md`) found that Trim's largest losses include series that repeat almost exactly,
and proposed a guard: no trimming when the training part's seasonal naive error is below 0.08 of its standard
deviation. The guard was found on confirmation data, so it is tested here on data never used, as a secondary claim.

**Data.** The same files as `bdg2_confirm.md` (sha256 in its addendum 1). Electricity meters of 2017, the 200 LEAD
buildings excluded, and the 300 meters of the first confirmation excluded (`bdg2_confirm/draw.json`). The same
qualification rules (last 500 hourly values complete, consecutive, training part not constant), plus: **a meter whose
training seasonal naive error is 0 is skipped** (the zero-scale case of the first run). Expected: about 860 qualify.
**Sample, fixed now:** a draw of 300 with seed 20261201 from the sorted names of the qualifying meters (names only).

**Entries,** all frozen as in the first confirmation: twin, Trim (`RWLSTM(style="trim")` settings, threshold 2.5,
write epoch 25, the Stage D base), ARIMA (auto, uncapped), ETS, Theta, naive, seasonal naive; C1 = mean of Trim's and
ARIMA's one-step forecasts, C2 = mean of the twin's and ARIMA's; 5 seeds. **Guarded Trim (G)**: on a meter whose
training seasonal naive error is below 0.08 of the training sd (computed on the z-scored training part: the MASE scale
below 0.08), G is the twin (no trimming); elsewhere G is Trim. G needs no extra fit. Trimmed positions are stored per
meter and seed.

**Claims.**

| claim | comparison | series | passes if |
|---|---|---|---|
| P1 | Trim vs twin | all | ratio < 1, upper end of the 95% CI < 1, Holm-adjusted p < 0.05 (Holm over P1, P2) |
| P2 | C1 vs ARIMA | all | as P1 |
| S1 | G vs Trim, non-inferiority | all | upper end of the 95% CI of the ratio < 1.005 (G not worse than Trim by more than 0.5%) |
| S2 | G vs Trim on the meters G skips | the skipped meters | ratio < 1 and upper end of the 95% CI < 1; if fewer than 10 meters are skipped, S2 is reported as not testable |

The guard is adopted as a default only if S1 and S2 both pass. Ratios, CIs (10,000 resamples, seed 12345), one-sided
bootstrap p and Diebold-Mariano (HLN, 5%) as in the first confirmation.

**Reported, not claims.** C1 vs C2, ETS, Theta and naive; Trim vs ARIMA; a leaderboard; the share trimmed; the
positions trimmed on the meters with Trim's largest losses (are they regular peaks?); the largest per-series gains
first, with what went wrong in each meter's data.

**Runtime.** As the first confirmation: about 3 h on the shared VM (ARIMA the slowest), after Experiment 2.

### Addendum 1 (2026-11-28, before any fit): the draw

`scripts/bdg2_prep.py` with seed 20261201 and the first draw as exclusions (`bdg2_confirm2/draw.json`): 1,578 meters
in 2017; skipped 200 LEAD buildings, the first confirmation's 300, 133 with a missing value, 83 with a constant
training part, 8 with a zero training seasonal naive error; **854 qualify, 300 drawn**, none in the first draw.
Fault proxy: 1.55% of positions, 1.48% of training positions; 18 meters have it in training.

**The guard is rarely triggered on this data.** Only 5 of the 854 qualifying meters have a MASE scale below 0.08, and
2 of them are in the draw. S2 needs at least 10 skipped meters, so it is expected to be **not testable**, and S1 differs
from Trim on 2 meters only. This is recorded before any fit; the claims are unchanged. A real test of the guard needs
data with many near-periodic series (to choose later); on BDG2 the guard stays a documented candidate.

### Addendum 2 (2026-11-28, 19:57 UTC): result

Run `bdg2b/run.sh` (rwml 9493de9), 17:25 to 19:57 UTC; report `docs/protocol/bdg2_confirm2_results/` (summary.json,
table.md, bdg2b_claims.png, bdg2b_examples.png from `scripts/bdg2_figures.py`). 300 meters, 5 seeds.

**Largest gains first** (Trim vs twin, mean of seeds): Bull_office_Marco 78.6%, Panther_office_Graham 69.9%,
Moose_education_Diane 52.9%, Lamb_education_Domitila 47.4%, Bear_education_Clint 41.4%. Largest losses:
Rat_assembly_Rolland -129.7% (a regular on/off schedule; Trim trims the edges of normal transitions; it is one of the
2 meters the guard skips), Cockatoo_office_Paige -37.8%, Hog_office_Lizzie -35.5%, Rat_office_Jamal -34.0%,
Fox_office_Molly -27.1%.

| claim | comparison | error reduction [95% CI] | better / tied / worse | Holm p | result |
|---|---|---|---|---|---|
| P1 | Trim vs twin | 9.74% [7.96%, 11.61%] | 123 / 166 / 11 | 0.0002 | holds |
| P2 | C1 (Trim + ARIMA) vs ARIMA | 3.16% [1.63%, 4.74%] | 43 / 214 / 43 | 0.0002 | holds |
| S1 | G vs Trim, non-inferiority (margin 1.005) | 0.34% [0.00%, 0.95%] | 1 / 299 / 0 | | holds |
| S2 | G vs Trim on the meters G skips | not testable (2 meters) | | | not testable |

Reported, not claims: C1 vs C2 4.58% [3.39%, 5.92%] (76 / 216 / 8); C1 vs ETS 22.35%; C1 vs Theta 25.41%; C1 vs
naive 7.19%; Trim vs ARIMA -7.11% [-10.59%, -3.34%] (ARIMA ahead); C2 vs ARIMA -1.48% [-3.38%, 0.34%].
Leaderboard (SGM of MASE + 0.01): C1 0.3026, ARIMA 0.3124, C2 0.3171, naive 0.3260, G 0.3335, Trim 0.3347,
twin 0.3708, ETS 0.3896, Theta 0.4057, seasonal naive 0.6441.

**Decision by the rule above:** P1 and P2 replicate the first BDG2 confirmation on 300 fresh meters (10.32% and 3.99%
there). The guard is **not** adopted as a default: S1 holds but S2 is not testable, as addendum 1 expected. It stays a
documented candidate; descriptively it skips the meter with this run's largest loss.

