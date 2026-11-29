# Package check: RWLSTM (one series at a time) against the batched research trainer (pre-registration)

> Public copy of a pre-registration record. Internal process notes were removed; every rule, claim, result and deviation is unchanged. Names used in this record: Trim = `RWLSTM()` (read="residual", write="weight"); E1 = `CorrectorLSTM()`; the twin = the same LSTM with writing off. Paths to `scripts/`, logs, result folders and data files refer to the research repository, which is not public; the series lists and the commands that regenerate the confirmed numbers ship with the package (`rwml.bench.reproduce`, `python -m rwml.bench.reproduce --help`). Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

Written and committed 2026-11-28 before any run. To run after the second BDG2 confirmation.

**Question.** The confirmed numbers come from the batched research trainer (`rwml.bench.reproduce`). Does the package
class `RWLSTM`, fitting one series at a time, give the same aggregate result?

**Series.** 60 meters of the first BDG2 confirmation's draw, chosen now by index with seed 20261202
(`package_check_draw.json`), with that confirmation's data handling.

**Runs.** `RWLSTM(season=24, seed=s)` (Trim) and `RWLSTM(season=24, seed=s, threshold=float("inf"))` (its twin), seeds 0
to 4, release environment (`requirements-release.txt`), one-step forecasts and MASE as in the confirmation.

**Comparison.** The error reduction of Trim against its twin over the 60 meters (geometric mean of (MASE + 0.01)
ratios, MASE averaged over the 5 seeds), computed for the package and for the batched trainer's stored runs on the same
60 meters; the batched result's 95% bootstrap CI (10,000 resamples, seed 12345).

**Pass rule.** The package's reduction lies inside the batched result's 95% CI. Reported either way. If it fails,
the confirmations are rerun with the package class before the release.

### Addendum 1 (2026-11-28, 21:20 UTC): result

Run `package_check/run.sh` (rwml ea1e3cd), 19:57 to 21:08 UTC; `docs/protocol/package_check_results/` (report.json,
package_check.png from `scripts/package_check_figure.py`).

| | error reduction of Trim vs its twin, 60 meters [95% CI] |
|---|---|
| batched research trainer (stored runs of the first BDG2 confirmation) | 9.80% [6.86%, 12.82%] |
| `RWLSTM()`, one series at a time | 9.24% [6.25%, 12.19%] |

**PASSES**: the package's 9.24% lies inside the batched CI. Per meter the two agree in sign on 50 of 60 meters
(correlation 0.76, median absolute difference 4.0 points): single meters differ, the aggregate agrees.

**Deviation, reported:** the run used another Python environment on the same machine (torch 2.15.0, CUDA build, run on the CPU as `RWLSTM` defaults
to `device="cpu"`; numpy 2.5.4), not the release environment (torch 2.15.0 CPU build, numpy 2.5.5). A rerun in the
release environment is queued after the over-writing pilots (`run_release_env.sh`); its result is added here. The
pass above stands as the pre-registered check, with this deviation stated.

### Addendum 2 (2026-11-28, 23:42 UTC): release-environment rerun

`run_release_env.sh` in the exact release environment (torch 2.15.0 CPU build, numpy 2.5.5; logged), 22:37 to 23:41
UTC: package 9.24% [6.25%, 12.19%], **PASSES**. All 600 fits (60 meters, 2 arms, 5 seeds) give exactly the same test
MASE as the first run (0 of 600 differ), so the environment deviation of addendum 1 had no effect. The check is closed.

