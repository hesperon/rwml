# Confirmation on BDG2 meters with faults: read-write learning and its combination with ARIMA

> Public copy of a pre-registration record. Internal process notes were removed; every rule, claim, result and deviation is unchanged. Names used in this record: Trim = `RWLSTM()` (read="residual", write="weight"); E1 = `CorrectorLSTM()`; the twin = the same LSTM with writing off. Paths to `scripts/`, logs, result folders and data files refer to the research repository, which is not public; the series lists and the commands that regenerate the confirmed numbers ship with the package (`rwml.bench.reproduce`, `python -m rwml.bench.reproduce --help`). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

**Status: FINAL (2026-11-28, committed before any fit).** The data was checked and the series drawn by the rule below before this commit (addendum 1). Results go in addenda, never into
this text. Every result is reported as an error reduction, 100 (1 - (MASE_new + 0.01) / (MASE_ref + 0.01)), with its
95% CI and better / tied / worse.

**Why.** On LEAD 1.0 (`lead_confirm.md`), Trim lowered the error of the same LSTM by 8.4% and, averaged with ARIMA,
beat ARIMA by 4.5% (design pilot; the twin + ARIMA control did not). On clean M4 series the combination
only tied ARIMA. The claim to confirm: on fault-rich meter data never used by us, read-write learning
helps, and its combination with ARIMA beats ARIMA.

**Data.** Building Data Genome Project 2 (github.com/buds-lab/building-data-genome-project-2, CC BY-SA 4.0):
`data/meters/raw/electricity.csv` and `data/meters/cleaned/electricity_cleaned.csv` (hourly, 2016 and 2017). Source,
commit and sha256 are recorded at download.

**Series.**
- Electricity meters, year 2017 only (LEAD is 2016).
- Exclude every building in the LEAD public subset (all 200 building ids in `lead1.0-small.csv`, not only our 164).
  LEAD's `building_id` is the GEPIII (Kaggle) building id; BDG2's metadata (`data/metadata/metadata.csv`) carries
  it per building (`building_id_kaggle`), which gives the mapping (checked: all 200 map). If it cannot be made exactly, the exclusion is widened to every BDG2 building at the LEAD sites, and this is said
  in an addendum before any fit.
- Each meter's last 500 hourly values of 2017 in the raw file. Skip the meter if any of them is missing (NaN) in the
  raw file, if the timestamps are not 500 consecutive hours, or if the training part is constant.
- **Sample size, fixed now:** all qualifying meters if there are 300 or fewer; otherwise a draw of 300 with seed
  20261129, made from the list of qualifying meter names only (no values looked at).
- Protocol handling as on LEAD: 70 / 10 / 20, z-scored with the training part, one-step forecasts, MASE with the
  training part's 24-hour seasonal naive scale.

**Training data.** The raw file, faults left in (as observed), as on LEAD.

**Fault proxy, defined before any fit.** A position is a fault if the cleaned file differs from the raw file there
(a different value, or NaN in the cleaned file where the raw file has a value). The data owners' cleaning marks it,
not us. Reported: the share of fault positions overall and in the training parts, and the number of meters with at
least one fault position in training (the series of claim S1).

**Entries, all frozen as on LEAD** (`docs/protocol/rw_lstm/styles/stageB/frozen.json`, the Stage D base, 5 seeds;
no tuning on BDG2):
- `twin`: the LSTM with writing off;
- `Trim`: `RWLSTM(style="trim")` (threshold 2.5, write epoch 25);
- ARIMA (auto, `scripts/baselines.py`, the settings of the LEAD run: uncapped search), ETS (AICc), Theta, naive,
  seasonal naive;
- `C1` = mean of Trim's and ARIMA's one-step forecasts; `C2` = mean of the twin's and ARIMA's (control). Per LSTM
  seed; MASE averaged over the 5 seeds (as `scripts/lead_combo.py`).

**Claims** (Holm over the 4; ratio = geometric mean over the series of (MASE + 0.01) ratios; 95% bootstrap CI over
series, 10,000 resamples, seed 12345; p = one-sided bootstrap p of "ratio below 1"; per-series Diebold-Mariano, HLN,
5%):

| claim | comparison | series | passes if |
|---|---|---|---|
| P1 | Trim vs twin | all | ratio < 1, upper end of the 95% CI < 1, Holm-adjusted p < 0.05 |
| P2 | C1 vs ARIMA | all | as P1 |
| P3 | C1 vs C2 | all | as P1 |
| S1 | C1 vs ARIMA | meters with at least one fault-proxy position in training | as P1 |

**Reported, not claims.** C1 vs ETS and Theta; Trim and the twin vs ETS, ARIMA and Theta; a leaderboard; the test
error on test steps that are not fault positions; the share of training values Trim trims; 10 examples by the rule of
the LEAD export (5 largest reductions of C1 vs ARIMA, the median, 2 largest increases, 2 largest among meters with
faults in training not already shown).

**Runtime estimate** (from LEAD: 164 meters took 1 h 48 min on the shared VM, 4 jobs: LSTMs 3 arms x 5 seeds, then
the baselines, ARIMA the slowest): about 3 h 20 min for 300 meters; under 2 h if fewer meters qualify. The combinations
and the report use the stored forecasts (minutes). Disk: about 350 MB of data plus about 40 MB of caches.

**Website export.** `site_export/web/bdg2/` in the method-folder layout, with the attribution, `public: false`
until the publication decision.

### Addendum 1 (2026-11-28, before any fit): data and series

Downloaded from the GitHub LFS media of buds-lab/building-data-genome-project-2
(master at commit 9b97ccbe90096aff42ed4fd6493bf7ae692d7118). sha256, equal to the repository's LFS object ids:
`electricity.csv` 039d909d...66418 (174,239,039 bytes), `electricity_cleaned.csv` b6ffc9b4...630a3 (174,977,911),
`metadata.csv` 992d0b29...ddca02 (272,024). `scripts/bdg2_prep.py`: 1,578 electricity meters in 2017; 200 excluded as
LEAD buildings (all 200 LEAD ids map through `building_id_kaggle`), 133 for a missing value in the last 500 hours, 83
for a constant training part; 1,162 qualify, so 300 are drawn (seed 20261129; names in `bdg2_confirm/draw.json`). Fault
proxy: 1.99% of all positions, 2.09% of training positions; **21** of the 300 meters have at least one fault-proxy
position in training (the series of claim S1; fewer than LEAD's 44, so S1 has less power). Entries run: twin and Trim
(CorrectorLSTM is not an entry here), 5 seeds; ARIMA, ETS, Theta, naive, seasonal naive.

### Addendum 2 (2026-11-28): result

Run on the VM 08:44 to 11:37 UTC (code ab3d706; report `scripts/bdg2_report.py`, ccf84f9). 300 meters, 21 with the
fault proxy in training; Trim trimmed 8.7% of training targets.

| claim | comparison | error reduction [95% CI] | better / tied / worse | Holm p | result |
|---|---|---|---|---|---|
| P1 | Trim vs twin | 10.32% [7.99%, 12.72%] | 114 / 176 / 10 | 0.0004 | holds |
| P2 | C1 vs ARIMA | 3.99% [2.03%, 5.87%] | 52 / 214 / 34 | 0.0004 | holds |
| P3 | C1 vs C2 | 4.12% [2.74%, 5.31%] | 71 / 219 / 10 | 0.0004 | holds |
| S1 | C1 vs ARIMA, 21 meters with the fault proxy in training | 10.92% [2.84%, 18.98%] | 4 / 17 / 0 | 0.0031 | holds |

**Data note found after the run (not a change of the claims).** On 4 meters (Eagle_food_Jennifer, Lamb_assembly_Tawana,
Lamb_education_Lazaro, Lamb_warehouse_Allan) the training part repeats exactly every 24 hours, so the MASE scale (the
training part's seasonal naive error) is 0 and the code floors it at 1e-8. Their MASE values are meaningless (ARIMA
up to 1e8). This flatters P2 (C1 halves ARIMA's huge error) and does not affect P1 or P3. Sensitivity without the 4
(descriptive): P1 10.45% [8.10%, 13.00%], P2 3.18% [1.35%, 4.89%], P3 4.18% [2.77%, 5.42%], S1 unchanged; all four
still hold. Without them, C1 has the lowest error of every entry (SGM of MASE + 0.01: C1 0.304, ARIMA 0.314, C2 0.318,
naive 0.329, Trim 0.335, twin 0.374, ETS 0.411, Theta 0.443, seasonal naive 0.579); C1 vs ETS 25.96% [21.63%,
30.39%], vs naive 7.48% [3.85%, 10.82%]; Trim alone vs ARIMA -6.66% [-10.67%, -2.45%], vs naive -1.93% (tie). Checked:
no other confirmation is affected (LEAD 164, Experiment 2 631, Stage D 675 and the RW-LSTM confirmation 709 series
have no series with a floored scale). Every future series preparation skips a series whose training seasonal naive
error is 0.
