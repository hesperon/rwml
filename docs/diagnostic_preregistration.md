# Can the plain model tell where rwml will gain? Pre-registration

Written and committed while the M4 showcase run (`docs/showcase_preregistration.md`) was still running and before
any of its results had been looked at. Nothing in this file is changed after results exist; a new design gets a new
section below.

## Question

rwml is meant for the case where the plain model is held back by its training data. Can that be read from the plain
model alone, before rwml is run? If yes, the measure becomes a diagnostic function of the package.

## Measures (from the plain model and the training part only)

The series are the ones of the showcase: the last 300 observations, standardised, the first 240 for training. For
the measures the training part is split again: the first 192 values to fit, the last 48 to validate. The 60 test
values are never used for a measure.

Two plain models: W = `RWLSTM(data_lr=0)` on windows of 8, C = `CorrectorLSTM(delta_detect=float("inf"))`.

- **Error spread across seeds.** The plain model is fitted on the fit part with seeds 0 to 4. e = its one-step mean
  squared error on the validation part. Spread = standard deviation of e over the seeds divided by its mean.
- **Excess error.** Mean of e over the seeds, divided by the error of the naive forecast (the last value) on the
  validation part.
- **State disagreement** (C only). C is fitted on the whole training part with seed 0. H = its states for the 240
  training values, H' = their kernel-smoothed estimate (`rwml.estimators.kernel`, defaults). Disagreement = the mean
  over the time steps of the distance DTW(H'_i, H_i), the distance Corrector LSTM itself uses.

Spread and excess error are computed with W for RW-LSTM and with C for Corrector LSTM and Kernel Corrector LSTM.
State disagreement is computed with C and tested against all three methods.

## Stage 1: does a measure predict the gain on the showcase series?

Outcome: for each of the 89 showcase series and each method (RW-LSTM, Corrector LSTM, Kernel Corrector LSTM), the
error ratio of the showcase run (method / plain, 5 seeds). No rwml run is repeated.

For every measure and method:

- the Spearman rank correlation between the measure and the gain (minus the logarithm of the ratio; a failed fit
  ranks last);
- the median ratio of the 30 series with the highest measure and of the 30 with the lowest.

A measure **predicts the gain of a method** if the correlation is at least 0.30 and the median ratio of the top 30
is lower than that of the bottom 30 by at least 0.05. A measure **passes stage 1** if it predicts the gain of at
least two of the three methods.

Nine correlations are computed, so one of them can look good by chance. That is why a pass is only a candidate, and
stage 2 decides.

## Stage 2: confirmation on fresh series (only if a measure passes stage 1)

The measure with the highest mean correlation among those that pass is taken.

- 150 M4 Monthly candidates are drawn at random (numpy `default_rng(2027)`) from the candidates of the showcase,
  excluding the 89 showcase series. The measure is computed for all 150.
- **Selected:** the 30 with the highest measure. **Reference:** 30 drawn at random from the same 150.
- rwml is run on both sets with package defaults and seeds 0 to 4, for the methods whose gain the measure predicted
  in stage 1.

The measure is **confirmed** for a method if, on the selected set, the method wins on at least 20 of the 30 series,
its median ratio is at most 0.95, and that median is lower than the median on the reference set.

## What follows

- Confirmed: the measure is proposed as a diagnostic function (its design is shown before it is built), and the
  README may say for which methods it is confirmed.
- Not confirmed, or no measure passes stage 1: reported as such. The README keeps saying that reading the regime
  from the plain model is not established.
