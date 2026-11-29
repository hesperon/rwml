"""rwml.bench.reproduce.trainer is the research trainer of the confirmations, copied verbatim: same results, bit for bit."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.mark.parametrize("style", [None, "Trim"])
def test_trainer_matches_the_research_scripts(style):
    rw_styles = pytest.importorskip("rw_styles")
    import stageD as D
    from rwml.bench.reproduce import trainer as T
    cfg = json.loads((ROOT / "docs/protocol/rw_lstm/styles/stageB/frozen.json").read_text())["arms"]["Trim" if style else "twin"]
    r = np.random.default_rng(0)
    t = np.arange(120)
    trains = [(np.sin(2 * np.pi * t / 12) + 0.2 * r.normal(size=120) + (np.isin(t, [40, 80]) * 5)).astype(np.float32)
              for _ in range(3)]
    k = 12
    a = rw_styles.fit_style(trains, cfg, k, 0, style, epochs=30)
    b = T.fit_style(trains, cfg, k, 0, style, epochs=30)
    assert torch.equal(a[0]["Win"], b[0]["Win"]) and torch.equal(a[0]["Wout"], b[0]["Wout"])
    assert torch.equal(a[2], b[2])  # loss weights (the trimmed targets)
    series = [dict(z=np.r_[s, s[:20]].astype(float), Tt=120, T=130, n=140, scale=1.0) for s in trains]
    fa = D.forecasts(a[0], series, k, cfg["inp"])
    fb = T.forecasts(b[0], series, k, cfg["inp"])
    assert np.array_equal(fa, fb)


def test_e1_trainer_matches_the_research_scripts():
    pytest.importorskip("stageD")
    import stageD as D
    from rwml.bench.reproduce import e1_trainer as E
    from rwml.bench.reproduce import trainer as T
    cfg = json.loads((ROOT / "docs/protocol/rw_lstm/styles/stageB/frozen.json").read_text())["arms"]["E1"]
    r = np.random.default_rng(1)
    t = np.arange(120)
    trains = [(np.sin(2 * np.pi * t / 12) + 0.2 * r.normal(size=120) + (np.isin(t, [40, 80]) * 5)).astype(np.float32)
              for _ in range(3)]
    k = 12
    a = D.fit_batch(trains, "E1", cfg, k, 0, epochs=80)
    b = E.fit_batch(trains, "E1", cfg, k, 0, epochs=80)
    assert a[2] == b[2]  # the written positions
    assert all(np.array_equal(x, y) for x, y in zip(a[1], b[1]))  # the written series
    assert torch.equal(a[0]["Win"], b[0]["Win"])
    series = [dict(z=np.r_[s, s[:20]].astype(float), Tt=120, T=130, n=140, scale=1.0) for s in trains]
    assert np.array_equal(D.forecasts(a[0], series, k, cfg["inp"]), T.forecasts(b[0], series, k, cfg["inp"]))
