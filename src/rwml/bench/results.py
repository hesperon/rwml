"""Raw results of the Corrector LSTM protocol (Stages A, B, B2, C): the Parquet schema, writing, the manifest and the
loader. Columns are described in docs/protocol/corrector_lstm_default/results/SCHEMA.md.

    from load_results import load
    runs = load("stageC")                       # one row per run: stage x arm x series x seed x configuration
    steps = load("stageC", view="steps")        # one row per forecast step (validation and test)
    writes = load("stageC", view="writes")      # one row per flagged value (accepted, rejected or unchanged)
    loss = load("stageB", view="loss")          # one row per training epoch

    python -m rwml.bench.results <stage> [root]       prints a summary and checks the manifest
    (also: python scripts/load_results.py <stage> [root])

Needs pandas and pyarrow (pip install "rwml[bench]").
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

f32, f64, i64, s = pa.float32(), pa.float64(), pa.int64(), pa.string()
L = pa.list_
SCHEMA = pa.schema([
    # identifiers
    ("stage", s), ("arm", s), ("series_id", s), ("dataset", s), ("group", s), ("side", s), ("seed", i64),
    ("config_index", i64), ("config_json", s), ("hidden", i64), ("lr", f64), ("dropout", f64), ("window_k", i64),
    ("correction_epoch", i64),
    # environment
    ("commit", s), ("code_sha256", s), ("versions_json", s), ("host", s), ("device", s), ("device_name", s),
    ("started_utc", s), ("runtime_sec", f64), ("runtime_scope", s), ("batch_size", i64),
    # data split (indices into the last-500 series; train [0, train_end), validation [train_end, val_end),
    # test [val_end, n))
    ("n", i64), ("train_end", i64), ("val_end", i64), ("mu", f64), ("sd", f64), ("season", i64), ("mase_scale", f64),
    # scores
    ("val_mase", f64), ("test_mase", f64), ("test_mse", f64),
    # forecasts per step
    ("t", L(i64)), ("part", L(s)), ("actual", L(f32)), ("forecast", L(f32)),
    # training
    ("loss_epoch", L(f64)), ("loss_kind", s),
    # writes: detection
    ("dist_t0", i64), ("distances", L(f32)), ("threshold", f64), ("flagged", L(i64)), ("flagged_state", L(L(f32))),
    ("flagged_expected", L(L(f32))), ("bound_lo", L(f64)), ("bound_hi", L(f64)), ("value_old", L(f64)),
    ("value_new", L(f64)), ("loss_old", L(f64)), ("loss_new", L(f64)), ("outcome", L(s)),
    # writes: result
    ("written", L(i64)), ("written_old", L(f64)), ("written_new", L(f64)), ("n_written", i64),
    # what this row does not have
    ("missing", s),
])
STEP_COLS = ["t", "part", "actual", "forecast"]
WRITE_COLS = ["flagged", "flagged_state", "flagged_expected", "bound_lo", "bound_hi", "value_old", "value_new",
              "loss_old", "loss_new", "outcome"]
KEYS = ["stage", "arm", "series_id", "dataset", "group", "side", "seed", "config_index", "window_k"]


def default_root():
    """RWML_RESULTS if set, else ~/rwml_results/results (where rwml.bench.release unpacks a downloaded release
    asset)."""
    if os.environ.get("RWML_RESULTS"):
        return Path(os.environ["RWML_RESULTS"])
    return Path.home() / "rwml_results" / "results"


# ------------------------------------------------------------------------------------------------------- writing
def write_table(rows, path):
    """rows: list of dicts with any subset of the SCHEMA columns (the others are null). Returns the row count."""
    cols = {f.name: [r.get(f.name) for r in rows] for f in SCHEMA}
    tab = pa.table(cols, schema=SCHEMA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tab, path, compression="zstd")
    return tab.num_rows


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_manifest(stage_dir):
    """manifest.csv in a stage directory: every Parquet file below it with rows, bytes and SHA-256"""
    stage_dir = Path(stage_dir)
    out = []
    for f in sorted(stage_dir.rglob("*.parquet")):
        out.append(dict(file=f.relative_to(stage_dir).as_posix(), rows=pq.ParquetFile(f).metadata.num_rows,
                        bytes=f.stat().st_size, sha256=sha256(f)))
    with open(stage_dir / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["file", "rows", "bytes", "sha256"])
        w.writeheader()
        w.writerows(out)
    return out


def verify(stage_dir):
    """checks every file of the manifest (rows and SHA-256); returns the list of problems (empty if all is well)"""
    stage_dir = Path(stage_dir)
    bad = []
    with open(stage_dir / "manifest.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            f = stage_dir / r["file"]
            if not f.exists():
                bad.append(f"{r['file']}: missing")
            elif sha256(f) != r["sha256"]:
                bad.append(f"{r['file']}: checksum")
            elif pq.ParquetFile(f).metadata.num_rows != int(r["rows"]):
                bad.append(f"{r['file']}: rows")
    return bad


# ------------------------------------------------------------------------------------------------------- loading
def load(stage, root=None, arms=None, view="runs", columns=None):
    """All runs of one stage in one table.
    view: "runs" (one row per run), "steps" (one row per forecast step), "writes" (one row per flagged value),
    "loss" (one row per epoch). arms: optional list of arm names to keep."""
    root = Path(root) if root else default_root()
    files = sorted((root / stage).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no Parquet files under {root / stage}")
    keep = {"steps": KEYS + STEP_COLS, "writes": KEYS + WRITE_COLS, "loss": KEYS + ["loss_epoch", "loss_kind"]}
    cols = columns or keep.get(view)
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    if arms is not None:
        df = df[df["arm"].isin(arms)].reset_index(drop=True)
    if view == "runs":
        return df
    if view == "steps":
        return _explode(df, STEP_COLS)
    if view == "writes":
        return _explode(df, WRITE_COLS)
    if view == "loss":
        df = df[df["loss_epoch"].notna()].copy()
        df["epoch"] = df["loss_epoch"].map(lambda v: list(range(len(v))))
        return _explode(df.rename(columns={"loss_epoch": "loss"}), ["epoch", "loss"])
    raise ValueError(f"unknown view {view!r}")


def _explode(df, cols):
    df = df[df[cols[0]].map(lambda v: v is not None and len(v) > 0)].copy()
    for c in cols:
        df[c] = df[c].map(lambda v: list(v) if v is not None else [])
    return df.explode(cols, ignore_index=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    stage = argv[0]
    root = Path(argv[1]) if len(argv) > 1 else default_root()
    runs = load(stage, root, columns=KEYS + ["val_mase", "test_mase", "n_written", "missing"])
    print(runs.groupby(["arm"]).agg(runs=("series_id", "size"), series=("series_id", "nunique"),
                                    seeds=("seed", "nunique"), configs=("config_index", "nunique")))
    print("missing fields:", runs["missing"].value_counts().to_dict())
    print("manifest problems:", verify(root / stage) or "none")


if __name__ == "__main__":
    main()
