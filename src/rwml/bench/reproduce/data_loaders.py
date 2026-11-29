"""The series of the confirmations, rebuilt from the raw data with the confirmations' handling (protocol: the last 500
values, training / validation / test 70 / 10 / 20, z-scored with the training part, MASE with the training part's
seasonal naive scale). The logic follows scripts/stageD.py (load_fresh), scripts/lead_confirm.py (prep) and
scripts/bdg2_prep.py, in the same series order, so that batches and results match.
"""
import json
from pathlib import Path

import numpy as np

from rwml.bench.reproduce.trainer import SEASON

DATA = Path(__file__).resolve().parent / "data"
LAST, F_TRAIN, F_VAL = 500, 0.7, 0.8
SEASON.setdefault("pedestrian", 24)
SEASON.setdefault("fred_md", 12)
SEASON.setdefault("lead", 24)
SEASON.setdefault("bdg2", 24)


def _tsf(path, names):  # scripts/stageB.py
    out, data, want = {}, False, set(names)
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if line.strip().lower() == "@data":
            data = True
        elif data and line.strip():
            parts = line.strip().split(":")
            if parts[0] in want:
                out[parts[0]] = np.array(parts[-1].split(","), dtype=float)
    return out


def _protocol(name, group, v, m):
    v = v[-LAST:]
    n = len(v)
    Tt, T = int(F_TRAIN * n), int(F_VAL * n)
    mu, sd = v[:Tt].mean(), v[:Tt].std()
    z = (v - mu) / (sd if sd > 0 else 1.0)
    scale = np.mean(np.abs(z[m:Tt] - z[:Tt - m]))
    return dict(name=name, bench=name.split("/")[0], group=group, z=z, n=n, Tt=Tt, T=T, m=m, mu=float(mu),
                sd=float(sd), scale=float(scale) if scale > 0 else 1e-8)


def rwlstm(data_dir, split="rwlstm_split.json"):
    """the 709 series of the RW-LSTM confirmation (scripts/stageD.load_fresh with its fresh_split.json); with
    split="staged_split.json", the 675 series of the Stage D confirmation (M4 and Melbourne pedestrian counts)"""
    sp = json.loads((DATA / split).read_text())["fresh_test"]
    raw = []
    for fq, names in sp["m4"].items():
        v = _tsf(Path(data_dir) / f"m4_{fq}_dataset.tsf", names)
        raw += [(f"m4/{fq}/{nm}", fq, v[nm]) for nm in names]
    for ds, (fname, names) in sp.get("monash", {}).items():
        v = _tsf(Path(data_dir) / fname, names)
        raw += [(f"{ds}/{nm}", ds, v[nm]) for nm in names]
    return [_protocol(name, group, v, SEASON[group]) for name, group, v in raw]


def lead(csv):
    """the 164 LEAD 1.0 buildings (scripts/lead_confirm.py prep)"""
    import pandas as pd
    d = pd.read_csv(csv, parse_dates=["timestamp"])
    S = []
    for b, s in d.groupby("building_id"):
        s = s.sort_values("timestamp").tail(LAST)
        v, a, ts = s.meter_reading.to_numpy(float), s.anomaly.to_numpy(int), s.timestamp
        if len(v) < LAST or not np.isfinite(v).all() or not (ts.diff().dropna() == pd.Timedelta(hours=1)).all():
            continue
        Tt = int(F_TRAIN * len(v))
        if not v[:Tt].std() > 0:
            continue
        x = _protocol(f"lead/{b}", "lead", v, 24)
        S.append(dict(x, anomaly=a, train_has_anomaly=bool(a[:Tt].any())))
    return S


def bdg2(meters_dir, draw):
    """the drawn BDG2 meters (scripts/bdg2_prep.py; the draw lists are in data/), raw readings, with the fault proxy"""
    import pandas as pd
    names = [n.split("/", 1)[1] for n in json.loads((DATA / draw).read_text())["series"]]
    d = Path(meters_dir)
    raw = pd.read_csv(d / "electricity.csv", usecols=["timestamp", *names], parse_dates=["timestamp"])
    cln = pd.read_csv(d / "electricity_cleaned.csv", usecols=["timestamp", *names], parse_dates=["timestamp"])
    raw = raw[raw.timestamp.dt.year == 2017].set_index("timestamp")
    cln = cln[cln.timestamp.dt.year == 2017].set_index("timestamp").reindex(raw.index)
    S = []
    for b in names:
        v = raw[b].tail(LAST).to_numpy(float)
        c = cln[b].tail(LAST).to_numpy(float)
        fault = ~np.isclose(c, v, rtol=0, atol=1e-9) | ~np.isfinite(c)
        x = _protocol(f"bdg2/{b}", "bdg2", v, 24)
        S.append(dict(x, anomaly=fault.astype(int), train_has_anomaly=bool(fault[:x["Tt"]].any())))
    return S
