"""The claim table of every reproduce command builds from cached fits (the step after the fits; a key clash here was
found by the first end-to-end run of `python -m rwml.bench.reproduce bdg2b`, 2026-11-29)."""
import numpy as np
import pytest

from rwml.bench.reproduce import __main__ as R


@pytest.mark.parametrize("which", ["staged", "rwlstm", "lead", "bdg2", "bdg2b"])
def test_claims_build_for_every_command(which):
    rng = np.random.default_rng(0)
    groups = ["m4_monthly", "pedestrian", "fred_md"] if which in ("staged", "rwlstm") else ["bdg2"]
    S = [dict(name=f"s{i}", group=groups[i % len(groups)], train_has_anomaly=bool(i % 2)) for i in range(12)]
    arms = set(R.ARMS[which]) | set(R.BASE[which]) | {"C1", "C2"}
    E = {a: {d["name"]: dict(test=[float(rng.uniform(0.5, 1.5))], se=[rng.uniform(0, 1, 20).tolist()]) for d in S}
         for a in arms}
    C = R.claims(which, S, E)
    assert C
    for c in C.values():
        assert c["n"] in (6, 12) and 0 < c["ratio"] and "reduction_pct" in c and "holds" in c
