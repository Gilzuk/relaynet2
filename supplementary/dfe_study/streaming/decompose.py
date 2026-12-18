"""Separate detection from timing in the streaming FR1/FR2 traces, on two hosts.

Reads the author's traces (this directory) and a rerun of the same code on the
session container (rerun_container/). Writes decompose_summary.csv and
decompose_paired.csv here. Pure post-processing: no simulation is run.

Checks, which fail loudly:
  * per-frame bit errors and lock symbols are identical on both hosts, so the
    two runs differ only in wall-clock time;
  * the one-slot and pipelined pass counts recomputed here equal the ones in
    each host's nr_summary.csv and pipeline_*.csv.

Definitions follow README.md and nr_budget.py: 10 Msymbol/s synthetic rate,
4096 pilots, 38 frames of 404 coded symbols, 12 look-ahead symbols, quarter-
coherence limit 0.423/(4 fD), deadline 2 ms + one slot - one average OFDM symbol.
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HOSTS = {"author": HERE, "container": HERE / "rerun_container"}
P, F, FRAME, LOOK, RATE = 4096, 38, 404, 12, 1e4      # RATE: symbols per ms
SCS = {"FR1_30kHz": 30, "FR2_120kHz": 120}
SEED, DRAWS = 20261218, 20000


def deadline(scs):
    slot = 15 / scs
    return 2 + slot - slot / 14


def load(host):
    d = pd.read_csv(HOSTS[host] / "stream_results.csv")
    f = pd.read_csv(HOSTS[host] / "stream_frames.csv")
    f["arrived_ms"] = (P + FRAME * f.frame + LOOK) / RATE
    f["lag_ms"] = f.ready_ms - f.arrived_ms
    f["limit_ms"] = 0.423e3 / (4 * f.hz)
    f["correct"] = f.errors == 0
    f["in_time"] = f.ready_ms <= f.limit_ms
    f["residual"] = f.ready_ms - (P + FRAME * (f.frame - 1)) / RATE
    return d, f


data = {h: load(h) for h in HOSTS}

# Detection is host independent: same bits wrong, same locks.
key = ["trial", "hz", "method", "frame"]
fa, fb = (data[h][1].sort_values(key).reset_index(drop=True) for h in HOSTS)
assert fa[key].equals(fb[key]) and np.array_equal(fa.errors, fb.errors), "frame errors differ"
ka = ["trial", "hz", "method"]
ra, rb = (data[h][0].sort_values(ka).reset_index(drop=True) for h in HOSTS)
assert ra[ka].equals(rb[ka])
assert np.array_equal(ra.lock_symbols.fillna(-1), rb.lock_symbols.fillna(-1)), "locks differ"

rows, paired = [], []
for host, (d, f) in data.items():
    nr = pd.read_csv(HOSTS[host] / "nr_summary.csv")
    last = f[f.frame == F]
    worst = f.groupby(["hz", "method", "trial"]).residual.max()
    for (hz, m), g in f.groupby(["hz", "method"]):
        r = d[(d.hz == hz) & (d.method == m)]
        lf = last[(last.hz == hz) & (last.method == m)]
        row = dict(host=host, hz=hz, method=m, trials=len(r), locked=int(r.lock_ms.count()),
                   lock_symbols_median=r.lock_symbols.median(),
                   lock_at_512=int((r.lock_symbols == 512).sum()),
                   lock_us_median=1e3 * r.lock_ms.median(),
                   first_ms_median=r.first_ms.median(), last_ms_median=r.last_ms.median(),
                   last_ms_p90=r.last_ms.quantile(.9), last_ms_max=r.last_ms.max(),
                   last_lag_us_median=1e3 * lf.lag_ms.median(),
                   ns_per_symbol=1e6 * r.last_ms.median() / (P + FRAME * F + LOOK),
                   bit_errors=int(r.errors.sum()), frames=len(g),
                   correct_any_time=int(g.correct.sum()),
                   frames_air_feasible=int((g.arrived_ms <= g.limit_ms).sum()),
                   in_time=int(g.in_time.sum()),
                   correct_in_time=int((g.correct & g.in_time).sum()))
        for name, scs in SCS.items():
            ok = int((r.last_ms <= deadline(scs)).sum())
            ref = nr.query("hz==@hz and method==@m and scs_khz==@scs and guard_symbols==1 and gap_slots==1")
            assert len(ref) == 1 and int(ref.on_time.iloc[0]) == ok, (host, hz, m, scs)
            row[f"one_slot_{name}"] = ok
            w = worst.loc[(hz, m)]
            pok = int((w <= deadline(scs)).sum())
            pref = pd.read_csv(HOSTS[host] / f"pipeline_{scs}.csv").query("hz==@hz and method==@m")
            assert int(pref.ok.sum()) == pok, (host, hz, m, scs, "pipeline")
            row[f"pipelined_{name}"] = pok
            row[f"pipelined_fail_residual_ms_{name}"] = " ".join(f"{x:.2f}" for x in sorted(w[w > deadline(scs)]))
        rows.append(row)
    # Paired NN2 - DFE, percentage points of the 38 frames, per trial.
    per = f.assign(both=f.correct & f.in_time).groupby(["hz", "trial", "method"])[["correct", "both"]].sum().unstack("method")
    for hz, g in per.groupby(level="hz"):
        for i, (metric, label) in enumerate([("correct", "correct frames, any time"), ("both", "correct frames ready by quarter coherence")]):
            rng = np.random.default_rng([SEED, int(hz), i])   # same draws on both hosts
            x = (g[(metric, "NN2")] - g[(metric, "DFE")]).to_numpy() / F * 100
            boot = rng.choice(x, (DRAWS, len(x))).mean(1)
            lo, hi = np.quantile(boot, [.025, .975])
            paired.append(dict(host=host, hz=hz, metric=label, trials=len(x),
                               nn2_minus_dfe_pp=x.mean(), ci95_low=lo, ci95_high=hi))

pd.DataFrame(rows).to_csv(HERE / "decompose_summary.csv", index=False, float_format="%.6g")
pd.DataFrame(paired).to_csv(HERE / "decompose_paired.csv", index=False, float_format="%.6g")
with pd.option_context("display.width", 200, "display.max_columns", 40):
    print(pd.DataFrame(rows).drop(columns=[c for c in rows[0] if c.startswith("pipelined_fail")]).to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))
print("checks passed: identical errors and locks on both hosts; pass counts match nr_budget.py outputs")
