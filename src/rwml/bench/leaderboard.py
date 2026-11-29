"""Leaderboard of the rwml methods and baselines on the same series.

    python -m rwml.bench.leaderboard <site_export dir> <docs out .md>

Reads <site_export>/<method>/scores.csv of every method whose protocol is finished (rwml/bench/methods.json): one row
per series and entry (columns series_id, dataset, entry, kind, test_mase, seeds). Entries of different methods are
compared on the series they share. Per entry:
  mean rank      rank of its test MASE among all entries on each series (1 = lowest error), averaged; 95% CI by
                 resampling series (2,000 resamples, seed 12345)
  win rate       share of the pairwise comparisons it wins (lower test MASE; ties count half), against every other
                 entry on every series
  rating         Bradley-Terry strength fitted to all pairwise outcomes, on the Elo scale (400 log10), anchored so
                 that the plain LSTM ("lstm") is 1000; 95% CI by resampling series (200 resamples)
  SGM MASE       geometric mean of (test MASE + 0.01) - 0.01
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from rwml.bench import style

ANCHOR, NB_RANK, NB_ELO, SEED = "lstm", 2000, 200, 12345


def read_scores(site):
    reg = json.loads(Path(__file__).with_name("methods.json").read_text(encoding="utf-8"))
    rows = []
    for method, r in reg.items():
        f = Path(site) / method / "scores.csv"
        if r.get("status") == "finished" and f.exists():
            with open(f, newline="") as fh:
                rows += [dict(x, method=method) for x in csv.DictReader(fh)]
    return rows


def matrix(rows):
    """-> entries, kinds, series, M (series x entries) test MASE, only series every entry has"""
    entries = sorted({r["entry"] for r in rows}, key=lambda e: [r["entry"] for r in rows].index(e))
    kinds = {r["entry"]: r["kind"] for r in rows}
    by = {}
    for r in rows:
        by.setdefault(r["series_id"], {})[r["entry"]] = float(r["test_mase"])
    series = sorted(s for s, v in by.items() if len(v) == len(entries))
    M = np.array([[by[s][e] for e in entries] for s in series])
    return entries, kinds, series, M


def ranks(M):
    from scipy.stats import rankdata
    return np.array([rankdata(row) for row in M])


def wins(M):
    """W[i, j]: series where i beats j (ties half)"""
    i_lt = (M[:, :, None] < M[:, None, :]).sum(0)
    eq = (M[:, :, None] == M[:, None, :]).sum(0)
    return i_lt + 0.5 * eq


def bradley_terry(W, iters=2000):
    p = np.ones(len(W))
    N = W + W.T
    for _ in range(iters):  # minorisation-maximisation (Hunter 2004)
        num = W.sum(1) - np.diag(W)  # wins against the others (the diagonal is each entry tied with itself)
        Q = N / (p[:, None] + p[None, :])
        np.fill_diagonal(Q, 0.0)
        den = Q.sum(1)
        p_new = num / den
        p_new /= np.exp(np.log(p_new).mean())
        if np.max(np.abs(p_new - p)) < 1e-10:
            p = p_new
            break
        p = p_new
    return p


def elo(W, entries):
    p = bradley_terry(W)
    r = 400 * np.log10(p)
    return r - r[entries.index(ANCHOR)] + 1000 if ANCHOR in entries else r + 1000


def build(rows):
    entries, kinds, series, M = matrix(rows)
    n, k = M.shape
    R = ranks(M)
    W = wins(M)
    rng = np.random.default_rng(SEED)
    rank_bs = np.array([R[rng.integers(0, n, n)].mean(0) for _ in range(NB_RANK)])
    elo_bs = np.array([elo(wins(M[idx]), entries) for idx in (rng.integers(0, n, n) for _ in range(NB_ELO))])
    rating = elo(W, entries)
    out = []
    for j, e in enumerate(entries):
        out.append(dict(entry=e, kind=kinds[e], mean_rank=float(R[:, j].mean()),
                        mean_rank_ci=np.percentile(rank_bs[:, j], [2.5, 97.5]).tolist(),
                        win_rate=float((W[j].sum() - W[j, j]) / (n * (k - 1))), rating=float(rating[j]),
                        rating_ci=np.percentile(elo_bs[:, j], [2.5, 97.5]).tolist(),
                        sgm_mase=float(np.exp(np.log(M[:, j] + 0.01).mean()) - 0.01)))
    out.sort(key=lambda x: x["mean_rank"])
    pair = {a: {b: float(W[i, j] / n) for j, b in enumerate(entries) if j != i} for i, a in enumerate(entries)}
    return dict(n_series=n, entries=out, pairwise_win_rate=pair, series_by_dataset={
        d: sum(1 for s in series if s.split("/")[0] == d) for d in sorted({s.split("/")[0] for s in series})})


def write(L, site, md, labels):
    site = Path(site)
    (site / "leaderboard.json").write_text(json.dumps(L, indent=1))
    with open(site / "leaderboard.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "entry", "label", "kind", "mean_rank", "mean_rank_lo", "mean_rank_hi", "win_rate", "rating",
                    "rating_lo", "rating_hi", "sgm_mase"])
        for i, e in enumerate(L["entries"], 1):
            w.writerow([i, e["entry"], labels.get(e["entry"], e["entry"]), e["kind"], f"{e['mean_rank']:.3f}",
                        f"{e['mean_rank_ci'][0]:.3f}", f"{e['mean_rank_ci'][1]:.3f}", f"{e['win_rate']:.4f}",
                        f"{e['rating']:.1f}", f"{e['rating_ci'][0]:.1f}", f"{e['rating_ci'][1]:.1f}",
                        f"{e['sgm_mase']:.4f}"])
    ds = ", ".join(f"{v} {k.upper()}" for k, v in L["series_by_dataset"].items())
    T = ["# rwml leaderboard", "",
         f"All rwml methods whose benchmark protocol is finished, and their baselines, on the same {L['n_series']} "
         f"series ({ds}; the meta-test of the CorrectorLSTM protocol). Generated by `python -m rwml.bench.leaderboard` "
         "from `site_export/<method>/scores.csv`; it is rebuilt each time a method finishes its protocol.", "",
         "Test MASE per series is the mean over the seeds each entry was run with (column `seeds` of scores.csv).", "",
         "| # | entry | kind | mean rank [95% CI] | win rate | rating [95% CI] | SGM MASE |",
         "|---|---|---|---|---|---|---|"]
    for i, e in enumerate(L["entries"], 1):
        T.append(f"| {i} | {labels.get(e['entry'], e['entry'])} | {e['kind']} | {e['mean_rank']:.2f} "
                 f"[{e['mean_rank_ci'][0]:.2f}, {e['mean_rank_ci'][1]:.2f}] | {100 * e['win_rate']:.1f}% | "
                 f"{e['rating']:.0f} [{e['rating_ci'][0]:.0f}, {e['rating_ci'][1]:.0f}] | {e['sgm_mase']:.4f} |")
    names = [e["entry"] for e in L["entries"]]
    T += ["", "Mean rank: 1 = lowest test MASE on a series. Win rate: share of pairwise comparisons won (ties half). "
          "Rating: Bradley-Terry on the Elo scale, the plain LSTM at 1000. SGM MASE: geometric mean of (MASE + 0.01), "
          "minus 0.01.", "", "## Pairwise win rate (row beats column, share of series; ties half)", "",
          "| | " + " | ".join(labels.get(b, b) for b in names) + " |", "|---" * (len(names) + 1) + "|"]
    for a in names:
        T.append(f"| {labels.get(a, a)} | " + " | ".join("" if a == b else f"{100 * L['pairwise_win_rate'][a][b]:.0f}%"
                                                        for b in names) + " |")
    Path(md).parent.mkdir(parents=True, exist_ok=True)
    Path(md).write_text("\n".join(T) + "\n", encoding="utf-8")
    figure(L, site, labels)


def figure(L, site, labels):
    plt = style.use()
    E = L["entries"]
    names = [e["entry"] for e in E]
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.42 * len(E) + 1.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    y = np.arange(len(E))[::-1]
    for yy, e in zip(y, E):
        c = style.ACCENT if e["kind"] == "method" else (style.BASE if e["entry"] == ANCHOR else style.NEUTRAL)
        ax[0].errorbar(e["rating"], yy, xerr=[[e["rating"] - e["rating_ci"][0]], [e["rating_ci"][1] - e["rating"]]],
                       fmt="o", color=c, capsize=3)
        ax[0].text(e["rating_ci"][1] + 6, yy, f"{e['rating']:.0f}", va="center", fontsize=8)
    ax[0].axvline(1000, color=style.NEUTRAL, lw=0.8, ls="--")
    ax[0].set_yticks(y, [labels.get(e["entry"], e["entry"]) for e in E])
    ax[0].set_xlabel("rating (Bradley-Terry, Elo scale; plain LSTM = 1000), 95% CI")
    k = len(names)
    P = np.full((k, k), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a != b:
                P[i, j] = L["pairwise_win_rate"][a][b]
    im = ax[1].imshow(P, cmap="RdBu", vmin=0.2, vmax=0.8)
    for i in range(k):
        for j in range(k):
            if i != j:
                ax[1].text(j, i, f"{100 * P[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                           color="white" if abs(P[i, j] - 0.5) > 0.2 else "black")
    ax[1].set_xticks(range(k), [labels.get(n, n) for n in names], rotation=40, ha="right")
    ax[1].set_yticks(range(k), [labels.get(n, n) for n in names])
    ax[1].grid(False)
    ax[1].set_title("pairwise win rate, % of series (row beats column)")
    fig.colorbar(im, ax=ax[1], fraction=0.04)
    fig.suptitle(f"rwml leaderboard: {L['n_series']} series", x=0.01, ha="left")
    fig.tight_layout()
    style.save(fig, site, "leaderboard")
    plt.close(fig)


def labels_from(site):
    out = {}
    for f in Path(site).glob("*/labels.json"):
        out.update(json.loads(f.read_text(encoding="utf-8")))
    return out


if __name__ == "__main__":
    site, md = sys.argv[1], sys.argv[2]
    L = build(read_scores(site))
    write(L, site, md, labels_from(site))
    print(Path(md).read_text(encoding="utf-8"))
