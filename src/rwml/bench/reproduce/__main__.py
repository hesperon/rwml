"""python -m rwml.bench.reproduce <rwlstm | lead | bdg2 | bdg2b> --data <path> [--lead <csv>] --out <dir> [--jobs N]

See rwml.bench.reproduce. Fits are cached in --out (one JSON per arm and seed, one per baseline and series), so an
interrupted run resumes. The claim table is printed and written to --out/claims.json.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rwml.bench.reproduce import data_loaders as DL
from rwml.bench.reproduce import stats as ST
from rwml.bench.reproduce import trainer as T

SEEDS = range(5)
FROZEN = json.loads((DL.DATA / "frozen.json").read_text())["arms"]
ARMS = {"rwlstm": ("twin", "C4", "R_tgt", "S_epoch", "S_instance", "Trim", "huber", "trimC4", "E1"),
        "staged": ("lstm", "E1"), "lead": ("twin", "E1", "Trim"), "bdg2": ("twin", "Trim"), "bdg2b": ("twin", "Trim")}
BASE = {"rwlstm": (), "staged": (), "lead": (), "bdg2": ("arima",), "bdg2b": ("arima",)}
E1_ARMS = ("lstm", "E1")  # fit with the E1 trainer (scripts/stageD.fit_batch): "lstm" is its arm with writing off


def series(which, a):
    if which == "rwlstm":
        return DL.rwlstm(a.data)
    if which == "staged":
        return DL.rwlstm(a.data, "staged_split.json")
    if which == "lead":
        return DL.lead(a.data)
    return DL.bdg2(a.data, "bdg2_draw.json" if which == "bdg2" else "bdg2b_draw.json")


def lstm_job(args):
    """one arm and seed over all series, batched by window length in loader order (as the confirmations' jobs)"""
    which, a, arm, seed, out = args
    f = Path(out) / "lstm" / f"{arm}_s{seed}.json"
    if f.exists():
        return str(f)
    S = series(which, a)
    cfg = FROZEN["twin" if arm == "lstm" else arm]
    style = None if arm in T.LIVE or arm == "twin" else arm
    ks = [T.window_k(cfg, d["group"]) for d in S]
    res = [None] * len(S)
    for k in sorted(set(ks)):
        idx = [i for i, kk in enumerate(ks) if kk == k]
        sub = [S[i] for i in idx]
        tr = [d["z"][:d["Tt"]] for d in sub]
        K = T.span(k, cfg["inp"])
        if arm in E1_ARMS:
            from rwml.bench.reproduce import e1_trainer as E
            P, _, written = E.fit_batch(tr, arm, cfg, k, seed)
            extra = [dict(written=len(w)) for w in written]
        else:
            P, _, W, _ = T.fit_style(tr, cfg, k, seed, style)
            extra = [dict(trimmed=int((W[j, :d["Tt"] - K] == 0).sum())) for j, d in enumerate(sub)]
        F = T.forecasts(P, sub, k, cfg["inp"])
        for j, (i, d, sc) in enumerate(zip(idx, sub, T.scores(sub, F))):
            res[i] = dict(name=d["name"], **extra[j], **sc)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(arm=arm, seed=seed, series=res)))
    return str(f)


def base_job(args):
    """one baseline on one series (scripts/baselines.one: the naive forecast replaces a failed or non-finite fit)"""
    from rwml.bench.reproduce import baselines as BL
    which, a, arm, i, out = args
    d = series(which, a)[i]
    f = Path(out) / "base" / arm / (d["name"].replace("/", "__") + ".json")
    if f.exists():
        return str(f)
    z = np.asarray(d["z"], float)
    try:
        fc = np.asarray(BL.FIT[arm](z, d["Tt"], d["m"])[0], float)
    except Exception:
        fc = BL.naive(z, d["Tt"], d["m"])[0]
    bad = ~np.isfinite(fc)
    fc[bad] = z[d["Tt"] - 1:-1][bad]
    e = fc - z[d["Tt"]:]
    v = d["T"] - d["Tt"]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(test=float(np.mean(np.abs(e[v:])) / d["scale"]), f=fc.tolist())))
    return str(f)


def load(which, a, out):
    S = series(which, a)
    names = [d["name"] for d in S]
    E = {}
    for arm in ARMS[which]:
        runs = [{x["name"]: x for x in json.loads((Path(out) / "lstm" / f"{arm}_s{s}.json").read_text())["series"]}
                for s in SEEDS]
        E[arm] = {n: dict(test=[r[n]["test"] for r in runs], se=[np.asarray(r[n]["se"]) for r in runs],
                          f=[np.asarray(r[n]["f"]) for r in runs]) for n in names}
    for arm in BASE[which]:
        E[arm] = {}
        for d in S:
            r = json.loads((Path(out) / "base" / arm / (d["name"].replace("/", "__") + ".json")).read_text())
            fa = np.asarray(r["f"])
            e = fa[d["T"] - d["Tt"]:] - d["z"][d["T"]:]
            E[arm][d["name"]] = dict(test=[r["test"]], se=[e ** 2], f=[fa])
    if "arima" in E:  # the averages with ARIMA, per LSTM seed (scripts/lead_combo.py)
        for c, a_ in (("C1", "Trim"), ("C2", "twin")):
            E[c] = {}
            for d in S:
                n, v = d["name"], d["T"] - d["Tt"]
                y = d["z"][d["T"]:]
                fa = E["arima"][n]["f"][0]
                es = [(0.5 * (f + fa))[v:v + len(y)] - y for f in E[a_][n]["f"]]
                E[c][n] = dict(test=[float(np.mean(np.abs(e)) / d["scale"]) for e in es], se=[e ** 2 for e in es])
    return S, E


def claims(which, S, E):
    info = {d["name"]: d for d in S}
    names = [d["name"] for d in S]
    faulty = [d["name"] for d in S if d.get("train_has_anomaly")]
    C = {}

    def cmp(cid, a, b, nm, family=True):
        r = ST.compare(E[a], E[b], nm, info)
        r.pop("logratio", None)
        C[cid] = dict(comparison=f"{a} vs {b}", family=family, **r)  # r carries n

    if which == "staged":
        cmp("primary", "E1", "lstm", names, family=False)
    elif which == "rwlstm":
        cmp("E1_vs_twin", "E1", "twin", names, family=False)
        cmp("C4_vs_twin", "C4", "twin", names, family=False)
        for b in ("huber", "trimC4"):
            cmp(f"C4_vs_{b}", "C4", b, names)
        for a in ("R_tgt", "S_epoch", "S_instance", "Trim"):
            for b in ("twin", "huber", "trimC4"):
                cmp(f"{a}_vs_{b}", a, b, names)
    elif which == "lead":
        cmp("P1", "Trim", "twin", names)
        cmp("P2", "E1", "twin", names)
        cmp("S1", "Trim", "twin", faulty)
        cmp("S2", "E1", "twin", faulty)
    else:
        cmp("P1", "Trim", "twin", names)
        cmp("P2", "C1", "arima", names)
        if which == "bdg2":
            cmp("P3", "C1", "C2", names)
            cmp("S1", "C1", "arima", faulty)
    fam = [k for k, c in C.items() if c["family"]]
    for k, q in zip(fam, ST.holm([C[k]["p_one_sided"] for k in fam])):
        C[k]["p_holm"] = q
    for k, c in C.items():
        c["reduction_pct"] = 100 * (1 - c["ratio"])
        c["holds"] = bool(c["ratio"] < 1 and c["ci95"][1] < 1 and c.get("p_holm", c["p_one_sided"]) < 0.05)
    return C


def main():
    p = argparse.ArgumentParser(prog="python -m rwml.bench.reproduce")
    p.add_argument("which", choices=sorted(ARMS))
    p.add_argument("--data", required=True)
    p.add_argument("--lead", help="lead1.0-small.csv (for bdg2 and bdg2b: unused, the draw lists are shipped)")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    S = series(a.which, a)
    tasks = [(a.which, a, arm, s, a.out) for arm in ARMS[a.which] for s in SEEDS]
    btasks = [(a.which, a, arm, i, a.out) for arm in BASE[a.which] for i in range(len(S))]
    with ProcessPoolExecutor(a.jobs) as ex:
        for f in ex.map(lstm_job, tasks):
            print(f, flush=True)
        list(ex.map(base_job, btasks))
    S, E = load(a.which, a, a.out)
    C = claims(a.which, S, E)
    Path(a.out, "claims.json").write_text(json.dumps(C, indent=1))
    print(f"{a.which}: {len(S)} series")
    for k, c in C.items():
        print(f"{k:22s} {c['reduction_pct']:7.2f}% [{100 * (1 - c['ci95'][1]):.2f}%, {100 * (1 - c['ci95'][0]):.2f}%] "
              f"{c['better']}/{c['tied']}/{c['worse']}  {'holds' if c['holds'] else 'does not hold'}")


if __name__ == "__main__":
    main()
