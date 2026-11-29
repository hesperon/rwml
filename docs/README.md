# rwml documentation

## User documentation

- [Getting started: forecasting a meter whose training data has faults](tutorial.md)
- [Parameters](parameters.md): every argument of every model
- [Choosing an estimator](choosing_an_estimator.md) for `CorrectorLSTM`
- [How CorrectorLSTM works](methods/corrector_lstm.md)
- [Release notes 1.0](release_notes_1.0.md), with the [known limits](release_notes_1.0.md#known-limits) of each method

## Evidence

The records behind the results in the [README](../README.md#results). Each confirmation was pre-registered: rules and
claims committed before any fit, run once on data never used to design the methods. These are research records, not
user guides; they keep the names used at the time (each says how they map to the 1.0 calls).

Confirmations of the 1.0 methods:

- [5% injected faults in training, 631 series](protocol/winning_story.md) (also `CorrectorLSTM()`)
- [BDG2 building meters, 300 meters](protocol/bdg2_confirm.md)
- [BDG2 building meters, second fresh draw, 300 meters](protocol/bdg2_confirm2.md)
- [LEAD 1.0 building meters with labelled faults, 164 meters](protocol/lead_confirm.md)
- [M4 + FRED-MD, 709 series: the `RWLSTM()` protocol](protocol/rw_lstm.md)
- [M4 + pedestrian counts, 675 series: the `CorrectorLSTM()` protocol](protocol/corrector_lstm.md)
- [Package check: `RWLSTM` against the batched trainer of the confirmations](protocol/package_check.md)
- [Can a model over-write its data? 700 fresh series, 11 claims, 10 hold](protocol/overwriting.md)

Benchmark pages and earlier pre-registrations:

- [Results, setup and differences from the papers](benchmarks.md)
- [CorrectorLSTM benchmark (before the Stage D refinement)](benchmarks/corrector_lstm.md)
- [Showcase on M4 Monthly: pre-registration](showcase_preregistration.md) and [results](showcase/results.md)
- [Can the plain model tell where rwml will gain? Pre-registration](diagnostic_preregistration.md) and
  [stage 1 results](diagnostic/stage1.md)
