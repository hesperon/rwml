"""A real building meter: the median meter of the BDG2 confirmation (docs/tutorial.md, section 6).

    python examples/real_meter.py                      # seed 0; downloads the BDG2 raw electricity file once (174 MB)
    python examples/real_meter.py --seeds 5            # the 5 seeds of the confirmation (5 times longer)
    python examples/real_meter.py --data electricity.csv   # a local copy of the file instead of the download

Data: Building Data Genome 2 (Miller et al., Scientific Data 2020), electricity meters, CC BY-SA 4.0,
github.com/buds-lab/building-data-genome-project-2. rwml ships no data: the file is downloaded at run time into
~/.cache/rwml and reused.

The meter is bdg2/Rat_public_Leta, the median meter of our 300-meter confirmation (docs/protocol/bdg2_confirm.md):
half the meters gained more. The split and settings are the confirmation's: the last 500 hours of 2017, training /
validation / test 350 / 50 / 100, z-scored with the training part, one-step forecasts, MASE with the training part's
24-hour seasonal naive error. In the confirmation (5 seeds, mean test MASE): twin 0.6846, RWLSTM() 0.6266, 8.35% lower.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np

from rwml import RWLSTM

URL = ("https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/meters/raw/"
       "electricity.csv")
METER = "Rat_public_Leta"
CACHE = Path.home() / ".cache" / "rwml" / "bdg2_electricity.csv"


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load():
    path = Path(arg("--data", CACHE))
    if not path.exists():
        print(f"downloading the BDG2 raw electricity file (174 MB, once) to {path} ...")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL, path.with_suffix(".part"))
            path.with_suffix(".part").rename(path)
        except Exception as e:  # no network, moved file: say where the data is and stop cleanly
            print(f"download failed ({e}). Get the file from {URL} and run with --data <path>.")
            sys.exit(0)
    import pandas as pd
    d = pd.read_csv(path, usecols=["timestamp", METER], parse_dates=["timestamp"])
    return d[d.timestamp.dt.year == 2017][METER].to_numpy(float)[-500:]


meter = load()
n_train, n_fit, m = 350, 400, 24  # training, training + validation, season
mu, sd = meter[:n_train].mean(), meter[:n_train].std()
z = (meter - mu) / sd
scale = np.mean(np.abs(z[m:n_train] - z[:n_train - m]))  # the MASE scale


def test_mase(model):
    f = model.predict(z[n_train - 1:-1])  # one-step forecasts of z[350:500]
    return float(np.mean(np.abs(f[n_fit - n_train:] - z[n_fit:])) / scale)


seeds = range(int(arg("--seeds", 1)))
trim, twin = [], []
for s in seeds:
    t = RWLSTM(season=m, seed=s).fit(z[:n_train])
    w = RWLSTM(season=m, seed=s, threshold=float("inf")).fit(z[:n_train])
    trim.append(test_mase(t))
    twin.append(test_mase(w))
    print(f"seed {s}: targets given weight 0 {len(t.written_)}; test MASE twin {twin[-1]:.4f}, RWLSTM() {trim[-1]:.4f}")
a, b = np.mean(trim), np.mean(twin)
print(f"mean over {len(trim)} seed(s): twin {b:.4f}, RWLSTM() {a:.4f}: {100 * (1 - (a + 0.01) / (b + 0.01)):.1f}% lower error")
print("confirmation (5 seeds, docs/protocol/bdg2_confirm.md): twin 0.6846, RWLSTM() 0.6266: 8.4% lower error")
print("Data: Building Data Genome 2 (Miller et al., Scientific Data 2020), CC BY-SA 4.0.")
