"""Exact reproduction of the RW-LSTM style confirmations with the batched research trainer that produced their numbers.

    python -m rwml.bench.reproduce staged --data <monash dir> --out <dir>    # Stage D: 675 series, CorrectorLSTM (E1)
    python -m rwml.bench.reproduce rwlstm --data <monash dir> --out <dir>    # 709 M4 + FRED-MD series, 9 arms
    python -m rwml.bench.reproduce lead   --data <lead1.0-small.csv> --out <dir>
    python -m rwml.bench.reproduce bdg2   --data <BDG2 meters dir> --lead <lead1.0-small.csv> --out <dir>
    python -m rwml.bench.reproduce bdg2b  --data <BDG2 meters dir> --lead <lead1.0-small.csv> --out <dir>

Each command loads the raw data, rebuilds the pre-registered series (lists in ``data/``), fits every arm with 5 seeds
(``trainer``: the research code, copied verbatim) and prints the pre-registered claims (``stats``). Results are cached in
``--out`` per arm and seed, so an interrupted run resumes. ``--jobs`` runs arm-seed fits in parallel processes.

Data (not shipped): M4 and FRED-MD from the Monash archive (tsf files ``m4_<frequency>_dataset.tsf`` and
``fred_md_dataset.tsf`` in one folder); LEAD 1.0 public subset (``lead1.0-small.csv``); Building Data Genome 2
(``electricity.csv``, ``electricity_cleaned.csv``, ``metadata.csv`` in one folder).

The improved CorrectorLSTM's (E1) batched trainer is in ``e1_trainer`` (public with rwml 1.0).
"""
