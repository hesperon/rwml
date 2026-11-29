"""rwml.bench: the leaderboard, the release asset and the figure style."""
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest

from rwml.bench import leaderboard as LB



def scores(M, names):
    return [dict(series_id=f"m4/x/S{i}", dataset="m4", entry=e, kind="method", test_mase=str(M[i, j]), seeds="1")
            for i in range(len(M)) for j, e in enumerate(names)]


def test_leaderboard_orders_a_dominant_entry_first():
    r = np.random.default_rng(0)
    base = r.uniform(0.5, 2, 200)
    M = np.c_[base * 0.9, base, base * r.uniform(0.8, 1.25, 200)]
    L = LB.build(scores(M, ["good", "lstm", "noisy"]))
    first = L["entries"][0]
    assert first["entry"] == "good" and first["mean_rank"] < 1.6 and first["win_rate"] > 0.7
    assert L["pairwise_win_rate"]["good"]["lstm"] == 1.0
    by = {e["entry"]: e for e in L["entries"]}
    assert by["lstm"]["rating"] == pytest.approx(1000)
    assert by["good"]["rating"] > by["noisy"]["rating"] > by["lstm"]["rating"] - 100
    assert by["good"]["rating_ci"][0] <= by["good"]["rating"] <= by["good"]["rating_ci"][1]


def test_bradley_terry_equal_players_get_equal_ratings():
    W = np.array([[5.0, 10], [10, 5]])
    p = LB.bradley_terry(W)
    assert p[0] == pytest.approx(p[1])


def test_leaderboard_uses_only_series_every_entry_has():
    rows = scores(np.ones((3, 2)), ["a", "lstm"])
    rows = [r for r in rows if not (r["series_id"] == "m4/x/S2" and r["entry"] == "a")]
    assert LB.build(rows)["n_series"] == 2


def make_asset(tmp_path, members):
    f = tmp_path / "asset.tar.gz"
    with tarfile.open(f, "w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return f


def test_release_unpack_checks_the_checksum(tmp_path):
    from rwml.bench import release
    f = make_asset(tmp_path, {"results/stageX/manifest.csv": b"file,rows,bytes,sha256\n"})
    out = release.unpack(f, tmp_path / "dest", expected=release.sha256(f))
    assert (out / "stageX" / "manifest.csv").exists()
    with pytest.raises(ValueError, match="differs"):
        release.unpack(f, tmp_path / "dest2", expected="0" * 64)
    with pytest.raises(ValueError, match="not a listed"):
        release.unpack(f, tmp_path / "dest3")


def test_release_refuses_unsafe_members(tmp_path):
    from rwml.bench import release
    f = make_asset(tmp_path, {"../evil.txt": b"x"})
    with pytest.raises(ValueError, match="unsafe"):
        release.unpack(f, tmp_path / "dest", expected=release.sha256(f))


def test_style_saves_svg_and_png(tmp_path):
    pytest.importorskip("matplotlib")
    from rwml.bench import style
    plt = style.use()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color=style.ACCENT)
    png, svg = style.save(fig, tmp_path, "x")
    assert png.stat().st_size > 0 and svg.read_text().lstrip().startswith("<?xml")
