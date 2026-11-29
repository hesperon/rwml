# Showcase on M4 Monthly: pre-registration

> Calls are written as they were at the time (before 1.0); in 1.0: `RWLSTM(style="trim")` is `RWLSTM()`, `RWLSTM(preset="icdm2025")` is `RWLSTM(read="gradient", settings="icdm2025")`, `CorrectorLSTM(preset=...)` and `variant=` are `CorrectorLSTM(estimator=..., settings=...)` (docs/parameters.md).

Written and committed before any M4 series was loaded. Nothing in this file is changed after results exist; a new
design gets a new section below.

## Question

Does rwml help on real series that are in the regime where it helped on synthetic data, and what does it do on
typical series and on outlier-heavy series?

## The regime (from the review of all experiments so far)

Gains were large and consistent only with dense noise on every point, about half the size of the periodic signal, on
a stationary periodic series of 240 to 480 training points, where the plain LSTM is visibly hurt by the noise.
Sparse large outliers (spikes) and level shifts made the forecast worse. A clean trending series was left alone.

## Data

M4 Monthly from the Monash repository on Zenodo (doi 10.5281/zenodo.4656480, CC BY 4.0), fetched by
`scripts/download_m4.py` into `data/m4/`, never committed.

Candidates: series with at least 300 observations and no missing values, excluding the first 250 series of the file.
The papers used the first 199 Monthly series; 250 leaves a margin. (Assumption: the Monash file keeps the M4 order.)

Each series is cut to its last 300 observations: 240 for training, 60 for testing. It is standardised with the mean
and standard deviation of the training part. Series with a constant training part are not candidates.

## Regime measures (computed on the training part only)

Classical additive decomposition with period 12: trend = centred 2 x 12 moving average, seasonal = mean of the
detrended values per calendar position, remainder = the rest (the 6 points at each end have no trend and are left out).

- noise share = var(remainder) / (var(seasonal) + var(remainder))
- outlier share = share of remainder points flagged by a Hampel filter (window of 13, 3 scaled MADs)
- trend share = var(trend) / var(training series)

## Three sets of 30 series, drawn with numpy `default_rng(2026)`, in this order

- **Noisy (the showcase):** noise share between 0.25 and 0.60, outlier share at most 2%, trend share at most 0.5.
  If fewer than 30 candidates match, the trend condition is relaxed first (the 30 lowest trend shares among those
  matching the other two), then the outlier condition in the same way.
- **Outlier-heavy:** outlier share at least 5%. If fewer than 30 match, the 30 highest outlier shares.
- **Typical:** 30 candidates at random, with no condition. It may overlap the other two sets by chance.

No series is removed or replaced after the draw.

## Models and settings

Package defaults, nothing tuned on M4. Seeds 0 to 4 for every series.

- RW-LSTM: `RWLSTM()` against `RWLSTM(data_lr=0)`, windows of 8 values. Inputs and targets both come from the series
  as it is; the synthetic result with clean targets cannot be set up on real data.
- Corrector LSTM: `CorrectorLSTM()` (seasonal ARIMA), `KernelCorrectorLSTM()`, `CorrectorLSTM(estimator="median")`
  (experimental, reported only), against `CorrectorLSTM(delta_detect=float("inf"))`.

A fit that raises an error is recorded as a failure, listed, and counted as a loss.

## What is reported

Error: mean squared error of one-step forecasts on the 60 test values (standardised units, original data, never the
corrected data). For every series and method: the mean over the 5 seeds of the method's error divided by the mean
over the 5 seeds of the plain LSTM's error (the ratio).

For each set and method: wins (ratio below 1), losses, median ratio, worst ratio, and the full list of series with
their measures and ratios. All 90 series are reported.

## Bar for the showcase set

A method "helps on noisy series" if it wins on at least 20 of the 30 series and its median ratio is at most 0.95.
Otherwise the result is "not confirmed", and that is what the README says. The other two sets have no bar.

## Figures

- (a) One example series from the showcase set per method (RW-LSTM, Corrector LSTM with the default estimator): the
  series whose ratio is the median, taken as the 16th of 30 (the worse of the two middle ones), and of its 5 seeds the
  one with the median ratio.
- (b) Ratio (log scale) against noise share and against outlier share, one point per series, all three sets, one
  panel per method, with the line ratio = 1.

## README wording

Results are labelled "on noisy series", "on outlier-heavy series" and "on typical series", never mixed.
