# Choosing an estimator

In 1.0 the estimator is a choice of the method: `CorrectorLSTM(estimator=...)`. The method flags with a robust
threshold (`threshold`, in MADs of the distances); only its default (`"kernel"`, flagged steps left out of the second
pass) was benchmarked: [methods/corrector_lstm.md](methods/corrector_lstm.md).

The measurements on this page were made in 0.2.x with the code that is now the published Kernel Corrector LSTM
(`CorrectorLSTM(estimator="kernel", settings="ida2024")`; the default `CorrectorLSTM()` until 0.2.0), with its absolute
thresholds `delta_detect` and `delta_correct`, run with each estimator. They are kept as a record. In 1.0 the
published settings run with their paper's estimator only (settings never change the method); the research scripts
rerun the other combinations through the legacy `variant="package"` path.

The published version records the LSTM state of every time step, asks an **estimator** which states were expected,
flags the time steps where the two are far apart (`delta_detect`), and moves their inputs until the states agree
(`delta_correct`). Detection and correction are the same for every estimator; only the expected states differ.

```python
from rwml import CorrectorLSTM

CorrectorLSTM(estimator="kernel", settings="ida2024")   # Kernel Corrector LSTM as published (IDA 2024)
CorrectorLSTM(estimator="sarima")                       # the method with the original estimator (needs statsmodels)
CorrectorLSTM(estimator="median")                       # beta
CorrectorLSTM(estimator="kernel", estimator_params=dict(window=8, sigma=0.2))
CorrectorLSTM(estimator=lambda H: my_smoother(H))       # any callable: H (steps, units) -> H'
```

## The estimators

| `estimator` | expected state of time step i | parameters (`estimator_params`) | thresholds detect / correct | extra dependency |
|---|---|---|---|---|
| `"sarima"` | one-step prediction of a seasonal ARIMA fitted to all states joined into one signal (period = LSTM size) | `order=(1, 0, 1)`, `seasonal_order=(2, 1, 2)` | 0.6 / 0.2 (paper) | statsmodels |
| `"kernel"` | Gaussian-weighted mean of the states in a window around i, without i | `window=4`, `sigma=0.3` | 0.6 / 0.5 (paper) | none |
| `"median"` (beta) | median of the states in a window around i, without i | `window=4` | 0.6 / 0.2 (not tuned) | none |
| callable | whatever it returns | passed through | 0.6 / 0.2 unless set | |

`sarima` predicts a state from the states before it. `kernel` and `median` estimate it from both sides, so they are
for training data that is complete before training starts, which is how Corrector LSTM is used.

**`kernel` is the default** since 0.2.0. It is the only estimator that met the bar set beforehand on real series
(see "Measured on real series" below). `sarima` is the estimator of the original Corrector LSTM paper and was the
default until 0.1.2.

**`median` is beta.** It is not from a paper and its thresholds are borrowed from `sarima` and not tuned. It has been
measured on the synthetic example and on the M4 Monthly series below, where it had the largest gain, but no bar was
set for it beforehand. Its defaults may still change.

**Other estimators.** Anything that maps the states H (time steps, units) to expected states of the same shape can
be passed as a callable. Exponential smoothing and a non-seasonal ARIMA of each unit were tried with the `sarima`
thresholds and are not built in: on the example below exponential smoothing moved the series away from the untouched one
on every seed (forecast error 4% below the plain LSTM, worst seed 2.3 times worse), and the ARIMA made the forecast
6% worse on average.

## When a search runs out of iterations: `on_max_iter`

The search for one input stops when the distance is below `delta_correct`, when it no longer makes progress (it then
keeps the last value it tried, which is near the closest point it found), or after `max_steps` iterations (200).
`on_max_iter` says what happens in the last case:

| `on_max_iter` | the input becomes | default for |
|---|---|---|
| `"keep_last"` | the last value tried | `sarima` (what the Corrector LSTM reference code trains on), `median`, callables |
| `"restore"` | the original value | `kernel` (the rule of the Kernel Corrector LSTM paper) |

`model.n_max_iter_` counts the searches that reached the limit. On the example below no search reached it for
`kernel` on any of the 20 seeds, so both settings give the same result there.

**Kernel defaults.** The Kernel Corrector LSTM paper gives neither the window nor sigma. `window=4, sigma=0.3` were
chosen on a small calibration: a 3 x 3 grid (window 4, 10, 20; sigma 0.1, 0.3, 1.0) on five seeds of setup A
that are not used by the behaviour test. That setting had the lowest mean error (10% below the plain LSTM, no seed
worse). Sigma 1.0 flagged two to four times as many time steps and was unstable (one seed 2 to 11 times worse than
the plain LSTM at every window).

**Eq. (3) of the paper.** The PDF prints the kernel as exp(||h_i - h_j||^2 / (2 sigma^2)), without a minus sign.
The package uses the negative exponent (a Gaussian kernel).

## Measured on the synthetic example

Setup A of [benchmarks.md](benchmarks.md), 20 seeds, default settings of every
estimator, against the same LSTM without correction (`tests/test_behaviour_corrector.py`, `pytest -m slow`).
Times are for one fit; timings are approximate (single CPU thread).

| estimator | test MSE | against plain | better on | closer to the untouched series on | time steps flagged | seconds |
|---|---|---|---|---|---|---|
| plain LSTM | 0.0691 | | | | | 19 |
| `sarima` | 0.0484 | -30% | 19 of 20 | 18 of 20 | 158 of 240 | 30 |
| `kernel` | 0.0562 | -19% | 20 of 20 | 20 of 20 | 52 of 240 | 21 |
| `median` (beta) | 0.0490 | -29% | 19 of 20 | 20 of 20 | 135 of 240 | 20 |

Only `sarima` and `kernel` are held to a bar in the tests. `median` runs with thresholds borrowed from `sarima` and
is reported as it came out.

## Measured on real series

M4 Monthly, pre-registered: the selection rule, the settings and the bar were committed before any series was
loaded (details and every series in [benchmarks.md](benchmarks.md)). Package defaults, 5 seeds per series. The ratio
is the error of the method divided by the error of the plain LSTM; below 1 the method helps.

| estimator | pre-registered set: better on | median ratio | best | worst | random set: better on | median ratio | worst |
|---|---|---|---|---|---|---|---|
| `kernel` | 24 of 30 | 0.95 | 0.74 | 1.12 | 13 of 30 | 1.00 | 1.03 |
| `sarima` | 12 of 30 | 1.03 | 0.52 | 1.21 | 14 of 30 | 1.00 | 1.12 |
| `median` (beta) | 24 of 30 | 0.86 | 0.51 | 1.17 | 16 of 30 | 1.00 | 1.15 |

The bar (better on at least 20 of 30, median ratio at most 0.95) applied to `kernel` and `sarima`: `kernel` met it,
`sarima` did not. `median` was reported only.

## Which one to use

- **`kernel`** (the default): the published Kernel Corrector LSTM. No extra dependency, almost the cost of a plain
  LSTM, and it changes the fewest values (about a fifth of the series on the synthetic example, against two thirds
  for `sarima`). Its gain is small but consistent: it met the bar on the real series, was never worse than the plain
  LSTM on the 20 synthetic seeds, and its worst real series was 12% worse than the plain LSTM.
- **`sarima`**: the original Corrector LSTM. It had the largest gain on the synthetic example but did not meet the
  bar on the real series (better on 12 of 30). It is the slowest, needs statsmodels, and its cost grows with the
  length of the series times the LSTM size. Use it to work with the method of the paper.
- **`median`** (beta): not from a paper. It did as well as `sarima` on the synthetic example at the cost of `kernel`,
  and had the largest gain on the real series (median ratio 0.86), with untuned thresholds and no bar set
  beforehand. Its worst synthetic seed was 29% worse than the plain LSTM, its worst real series 17% worse.

## What the Kernel Corrector LSTM paper found

On 199 monthly series of the M4 competition (Tuna et al., arXiv:2404.18273):

- **Faster than Corrector LSTM:** 48.8 s against 56.2 s per series on average (plain LSTM 20.5 s). The gain is
  smaller than expected because the kernel estimates are farther from the real states than the SARIMA predictions,
  so more points are flagged and corrected.
- **More significant wins than LSTM:** with the Diebold-Mariano test at 0.05, 102 wins for KcLSTM, 50 for LSTM,
  47 draws. Against Corrector LSTM: 111 wins, 40 losses, 48 draws, but only KcLSTM had its learning rate and batch
  size tuned, so that comparison is not on equal terms.
- **More volatile:** when KcLSTM loses, it loses by more. Its mean MASE was worse than the LSTM's (4.64 against
  3.48; median 0.83 against 0.74).

## When it does not help

- **Series with a trend.** The paper shows a series on which KcLSTM changed the data and the model then failed to
  capture the series. Every estimator here flags a time step when its state is far from the states around or before
  it; on a trending series that can be most of the series. Check `model.detected_.mean()` after fitting: if a large
  share of the series was flagged, raise `delta_detect` or do not write. In setup C of the benchmarks this did not
  happen: few values were changed and the error stayed the same.
- **Setup B.** With `sarima` the forecast got worse on all five seeds at three detection thresholds. The other
  estimators were not run on it.
- **Wide kernels.** `sigma=1.0` made single seeds 2 to 11 times worse than the plain LSTM in the calibration.
- **Thresholds are scale-dependent.** They are distances between LSTM states and assume a standardised series and
  the default LSTM size; change either and they need to be set again.
