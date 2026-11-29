# Getting started: forecasting a meter whose training data has faults

This tutorial runs `examples/faulty_meter.py`. It takes about a minute on a recent CPU (about 6 minutes on an older
laptop), or under 2 minutes anywhere with `--quick` (fewer epochs and a fixed-order ARIMA: a first look, not the
confirmed settings).

```bash
pip install ".[sarima]" pmdarima matplotlib    # from the source repository (no public release yet)
python examples/faulty_meter.py
```

## 1. The data

A synthetic hourly electricity meter, 500 hours: a daytime peak, quieter weekends, noise, and the faults real meters
have: a two-day outage that reads zero (hours 150 to 197) and three spikes. The first 400 hours are for training, the
last 100 are forecast one step ahead. The series is z-scored with the training part only:

```python
from rwml import RWLSTM, standardize

series, mu, sd = standardize(meter, n_fit=400)
```

## 2. Read-write learning, and its twin

`RWLSTM()` = `RWLSTM(read="residual", write="weight")` is the confirmed read-write method. During training (at epoch 25) the model reads its own residual for
every training target, and gives the targets far from the rest (more than 2.5 robust standard deviations) loss weight 0
for the rest of training. It writes loss weights, not data: the series you pass is never changed. Its twin is the same
model with nothing trimmed, which is how you check what read-write learning does on your data:

```python
trim = RWLSTM(season=24, seed=0).fit(series[:400])                          # = RWLSTM(read="residual")
twin = RWLSTM(season=24, seed=0, threshold=float("inf")).fit(series[:400])  # nothing trimmed

f_trim = trim.predict(series[399:-1]) * sd + mu   # element t forecasts the value after series[399 + t]
trim.written_                                     # the training targets given loss weight 0
```

## 3. Output

Release environment (`requirements-release.txt`: Python 3.12.3, torch 2.15.0; seed 0):

```text
targets trimmed: 19 of 376
test MAE, twin (nothing trimmed): 2.81 kWh
test MAE, RWLSTM():               2.75 kWh  (2.2% lower)
test MAE, ARIMA:                  2.93 kWh
test MAE, RWLSTM() + ARIMA (avg): 2.58 kWh
```

![The training data with the targets RWLSTM() gave loss weight 0 (top); the test forecasts (bottom).](tutorial_faulty_meter.png)

What the plot shows:
- RWLSTM() gave weight 0 to the spikes, to the first hour of the outage (the drop to zero) and to a few ordinary points
  around the weekend changes. Inside the outage the zeros are easy to predict from the zeros before them, so they are
  not far from the model's forecast and are kept.
- On this single series and seed, RWLSTM()'s error is 2.2% lower than its twin's. Other seeds and torch versions give
  other digits (13.4% on an older laptop with torch 2.6). Per-series gains vary widely: in our confirmations, from
  large losses to gains above 90%.
- **Average with ARIMA.** Averaging RWLSTM()'s one-step forecasts with auto-ARIMA's gives the lowest error here (2.58 kWh,
  12% below ARIMA alone). This is the recipe confirmed on 300 building meters never used (BDG2): the average had
  3.2% to 4.0% lower error than ARIMA, while averaging the same LSTM without writing with ARIMA did not beat ARIMA
  (`docs/protocol/bdg2_confirm.md`).

```python
import pmdarima as pm
res = pm.auto_arima(meter[:400], seasonal=True, m=24, suppress_warnings=True).arima_res_
f_arima = res.apply(meter).fittedvalues[400:]      # one-step forecasts with the training parameters
f_avg = combine(f_trim, f_arima)                   # from rwml import combine
```

## 4. What to expect, and one warning

- Confirmed results (pre-registered, data never used in design, each against the twin): 1.66% lower error on 709 M4
  and FRED-MD series, 8.38% on 164 building meters with labelled faults (LEAD 1.0), 10.32% on 300 further building
  meters (BDG2). The gain is larger where the training data has more faults. RWLSTM() alone is still behind ARIMA on all
  three sets; its average with ARIMA beat ARIMA on the meter data.
- **Warning.** On series that repeat almost exactly (a near-perfect daily pattern), RWLSTM() can drop targets it should
  keep; its worst case in our confirmations had a much higher error than its twin. Always compare with
  `RWLSTM(threshold=float("inf"))` on data held out from training before you rely on it.

## 5. A real meter: the median of our confirmation

`examples/real_meter.py` runs the same comparison on a real building electricity meter: **bdg2/Rat_public_Leta, the
median meter of our 300-meter confirmation; half the meters gained more.** rwml ships no data: the script downloads the
Building Data Genome 2 raw electricity file (174 MB, once, cached in `~/.cache/rwml`), or reads a local copy with
`--data`. If the download fails it prints the URL and stops.

```bash
python examples/real_meter.py --seeds 5
```

It uses the confirmation's exact split (the last 500 hours of 2017; 350 training, 50 validation, 100 test hours) and
its error measure (MASE with the training part's 24-hour seasonal naive error). Release environment, 5 seeds:

```text
seed 0: targets given weight 0 13; test MASE twin 0.6533, RWLSTM() 0.5577
seed 1: targets given weight 0 14; test MASE twin 0.5954, RWLSTM() 0.5513
seed 2: targets given weight 0 14; test MASE twin 0.6608, RWLSTM() 0.5925
seed 3: targets given weight 0 16; test MASE twin 0.7363, RWLSTM() 0.6642
seed 4: targets given weight 0 16; test MASE twin 0.6663, RWLSTM() 0.5455
mean over 5 seed(s): twin 0.6624, RWLSTM() 0.5822: 11.9% lower error
```

The confirmation itself reported 8.4% for this meter (twin 0.6846, RWLSTM() 0.6266, mean of 5 seeds). The difference comes
from the trainer: the confirmations ran a batched research trainer that fits many series at once (shipped as
`rwml.bench.reproduce`, which regenerates the confirmation's exact numbers); `RWLSTM` fits one series and gives close but
not identical numbers. Single seeds vary more (seed 0 alone: 14.4%).

Data: Building Data Genome 2 (Miller et al., Scientific Data 2020), CC BY-SA 4.0,
github.com/buds-lab/building-data-genome-project-2.

## 6. Next

- Every setting: `docs/parameters.md`.
- The published methods, for reproducing the papers: `CorrectorLSTM(estimator="sarima", settings="nca2024")`,
  `CorrectorLSTM(estimator="kernel", settings="ida2024")`, `RWLSTM(read="gradient", settings="icdm2025")`,
  `PastPropLSTM(...)` (see the README's tables).
