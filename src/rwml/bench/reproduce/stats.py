"""Statistics of the confirmations, copied verbatim (scripts/build_reproduce.py) from scripts/stageB_report.py (dm)
and scripts/rwlstm_confirm_report.py (boot, compare, holm)."""
import numpy as np
from scipy import stats

NB, SEED = 10000, 12345
STRATA = ("quarterly", "monthly", "weekly", "daily", "hourly", "fred_md")


def dm(se_a, se_b):
    """Diebold-Mariano, HLN correction, horizon 1, squared-error loss differential d = se_a - se_b (seed means).
    -> +1 (a better), -1 (a worse), 0 (tied)"""
    d = np.asarray(se_a) - np.asarray(se_b)
    T = len(d)
    v = d.var()
    if not v > 0:
        return 0
    s = d.mean() / np.sqrt(v / T) * np.sqrt((T - 1) / T)
    p = 2 * stats.t.sf(abs(s), T - 1)
    return 0 if p >= 0.05 else (1 if d.mean() < 0 else -1)


def boot(lr, strata):
    """95% CI of the ratio and the one-sided p of 'ratio below 1': (1 + #resampled mean log ratio >= 0) / (NB + 1)"""
    r = np.random.default_rng(SEED)
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    m = np.array([lr[np.concatenate([g[r.integers(0, len(g), len(g))] for g in groups])].mean() for _ in range(NB)])
    return np.exp(np.percentile(m, [2.5, 97.5])).tolist(), float((1 + (m >= 0).sum()) / (NB + 1))


def compare(A, Bb, names, info):
    a = np.array([np.mean(A[n]["test"]) for n in names])
    b = np.array([np.mean(Bb[n]["test"]) for n in names])
    lr = np.log((a + 0.01) / (b + 0.01))
    st = np.array([info[n]["group"] for n in names])
    d = np.array([dm(np.mean(A[n]["se"], 0), np.mean(Bb[n]["se"], 0)) for n in names])
    ci, p = boot(lr, st)
    res = dict(n=len(names), ratio=float(np.exp(lr.mean())), ci95=ci, p_one_sided=p, better=int((d == 1).sum()),
               tied=int((d == 0).sum()), worse=int((d == -1).sum()), logratio=lr.tolist(), per={})
    for g in (*STRATA, "m4"):
        m = (st != "fred_md") if g == "m4" else (st == g)
        if m.any():
            res["per"][g] = dict(n=int(m.sum()), ratio=float(np.exp(lr[m].mean())), better=int((d[m] == 1).sum()),
                                 tied=int((d[m] == 0).sum()), worse=int((d[m] == -1).sum()))
    return res


def holm(ps, alpha=0.05):
    """Holm-adjusted p-values (step-down, monotone), in the input order"""
    order = np.argsort(ps)
    k = len(ps)
    adj, run = np.empty(k), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (k - i) * ps[j]))
        adj[j] = run
    return adj.tolist()
