"""The raw-results loader: write a small stage, read it back in every view, check the manifest."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
LR = pytest.importorskip("load_results")


def run(arm, seed, written):
    return dict(stage="stageX", arm=arm, series_id="m4/monthly/M1", dataset="m4", group="monthly", side="meta_test",
                seed=seed, config_index=3, window_k=4, val_mase=1.0, test_mase=1.1, t=[7, 8, 9],
                part=["val", "test", "test"], actual=[0.1, 0.2, 0.3], forecast=[0.0, 0.25, 0.3],
                loss_epoch=[0.5, 0.4], loss_kind="train_online_mean", flagged=[2, 5], flagged_state=[[0.1, 0.2]] * 2,
                flagged_expected=[[0.0, 0.1]] * 2, bound_lo=[-1.0, -1.0], bound_hi=[1.0, 1.0], value_old=[3.0, 2.0],
                value_new=[0.5, 0.4], loss_old=[2.0, 1.0], loss_new=[1.0, 1.5],
                outcome=["written", "rejected"] if written else ["rejected", "rejected"],
                written=[2] if written else [], n_written=int(written))


def test_roundtrip(tmp_path):
    day = tmp_path / "stageX" / "2026-11-26"
    assert LR.write_table([run("E1", 0, True), run("E1", 1, False)], day / "stageX_E1.parquet") == 2
    assert LR.write_table([run("lstm", 0, False)], day / "stageX_lstm.parquet") == 1
    man = LR.write_manifest(tmp_path / "stageX")
    assert [m["rows"] for m in man] == [2, 1]
    assert LR.verify(tmp_path / "stageX") == []

    runs = LR.load("stageX", tmp_path)
    assert len(runs) == 3 and set(runs.columns) == set(LR.SCHEMA.names)
    assert runs["missing"].isna().all() and runs["commit"].isna().all()  # absent columns are null

    steps = LR.load("stageX", tmp_path, view="steps")
    assert len(steps) == 9 and steps.groupby("part").size().to_dict() == {"test": 6, "val": 3}
    e1 = steps[(steps.arm == "E1") & (steps.seed == 0)]
    assert e1["forecast"].tolist() == pytest.approx([0.0, 0.25, 0.3])

    writes = LR.load("stageX", tmp_path, view="writes", arms=["E1"])
    assert len(writes) == 4 and writes["outcome"].tolist().count("written") == 1
    assert len(writes["flagged_state"].iloc[0]) == 2

    loss = LR.load("stageX", tmp_path, view="loss")
    assert len(loss) == 6 and loss["epoch"].tolist()[:2] == [0, 1]


def test_verify_detects_change(tmp_path):
    f = tmp_path / "stageX" / "d" / "stageX_E1.parquet"
    LR.write_table([run("E1", 0, True)], f)
    LR.write_manifest(tmp_path / "stageX")
    f.write_bytes(f.read_bytes() + b"x")
    assert LR.verify(tmp_path / "stageX") == ["d/stageX_E1.parquet: checksum"]
