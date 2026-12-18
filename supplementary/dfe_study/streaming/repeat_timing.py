"""Repeat the streaming benchmark N times on one host: is the timing spread chance or systematic?

Usage: python repeat_timing.py WORKDIR [N=10]

WORKDIR is a transfer200 working copy at ca42e5e0 with this archive's files copied in and
built (README.md; VERIFY.md says how the container copy was made). Each repetition runs
run_stream.py in a fresh process on the same 1,200 trials with the same seeds. Bit errors are
deterministic and are asserted equal to the author's run, so only wall-clock times can differ.

Writes beside this script:
  repeat_timing_trials.csv.gz  per run and trial: lock, first and last frame times, worst
                               pipelined residual
  repeat_timing_runs.csv       per run, Doppler and receiver: one-slot and pipelined pass counts
                               (30 kHz FR1, 120 kHz FR2, one OFDM symbol margin), latency quantiles
  repeat_timing_summary.csv    across runs: min, median, max of those, the author's value, and
                               whether it lies inside the range of the N runs
"""
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
work = Path(sys.argv[1]).resolve()
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
P, F, FRAME, LOOK, RATE = 4096, 38, 404, 12, 1e4      # RATE: symbols per ms
SCS = {"FR1_30kHz": 30, "FR2_120kHz": 120}
KEY = ["trial", "hz", "method", "frame"]


def deadline(scs):
    slot = 15 / scs
    return 2 + slot - slot / 14


def per_trial(d, f):
    f = f.assign(residual=f.ready_ms - (P + FRAME * (f.frame - 1)) / RATE)
    worst = f.groupby(["trial", "hz", "method"]).residual.max().rename("worst_residual_ms")
    return d.set_index(["trial", "hz", "method"])[["lock_ms", "first_ms", "last_ms"]].join(worst).reset_index()


def per_cell(t):
    rows = []
    for (hz, m), g in t.groupby(["hz", "method"]):
        row = dict(hz=hz, method=m, last_ms_median=g.last_ms.median(), last_ms_p90=g.last_ms.quantile(.9),
                   last_ms_max=g.last_ms.max(),
                   ns_per_symbol=1e6 * g.last_ms.median() / (P + FRAME * F + LOOK))
        for name, scs in SCS.items():
            row[f"one_slot_{name}"] = int((g.last_ms <= deadline(scs)).sum())
            row[f"pipelined_{name}"] = int((g.worst_residual_ms <= deadline(scs)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


ref = pd.read_csv(HERE / "stream_frames.csv").sort_values(KEY).reset_index(drop=True)
author = per_cell(per_trial(pd.read_csv(HERE / "stream_results.csv"), ref))

trials, runs = [], []
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
           platform.machine())
host = f"{cpu}, {os.cpu_count()} CPUs"
for run in range(1, N + 1):
    subprocess.run([sys.executable, "run_stream.py"], cwd=work, env=env, check=True,
                   stdout=subprocess.DEVNULL)
    d = pd.read_csv(work / "stream_results.csv")
    f = pd.read_csv(work / "stream_frames.csv").sort_values(KEY).reset_index(drop=True)
    assert f[KEY].equals(ref[KEY]) and np.array_equal(f.errors, ref.errors), f"run {run}: bit errors changed"
    t = per_trial(d, f)
    t.insert(0, "run", run)
    trials.append(t)
    c = per_cell(t)
    c.insert(0, "run", run)
    runs.append(c)
    print(run, c[["hz", "method", "one_slot_FR1_30kHz", "one_slot_FR2_120kHz", "pipelined_FR1_30kHz",
                  "pipelined_FR2_120kHz", "ns_per_symbol"]].to_string(index=False), flush=True)

T = pd.concat(trials, ignore_index=True)
R = pd.concat(runs, ignore_index=True)
T.to_csv(HERE / "repeat_timing_trials.csv.gz", index=False, float_format="%.6f")
R.to_csv(HERE / "repeat_timing_runs.csv", index=False, float_format="%.6g")

metrics = [c for c in R.columns if c.startswith(("one_slot", "pipelined"))] + ["ns_per_symbol", "last_ms_max"]
rows = []
for (hz, m), g in R.groupby(["hz", "method"]):
    a = author.query("hz==@hz and method==@m").iloc[0]
    for k in metrics:
        lo, md, hi = g[k].min(), g[k].median(), g[k].max()
        rows.append(dict(hz=hz, method=m, metric=k, runs=len(g), min=lo, median=md, max=hi,
                         author=a[k], author_inside_range=bool(lo <= a[k] <= hi)))
S = pd.DataFrame(rows)
S.insert(0, "host", host)
S.to_csv(HERE / "repeat_timing_summary.csv", index=False, float_format="%.6g")

# Per-trial consistency: does the same trial miss in every run (systematic) or in some (chance)?
for name, scs in SCS.items():
    miss = (T.last_ms > deadline(scs)).groupby([T.hz, T.method, T.trial]).sum()
    tab = miss.groupby(level=["hz", "method"]).agg(
        never=lambda x: int((x == 0).sum()), some=lambda x: int(((x > 0) & (x < N)).sum()),
        always=lambda x: int((x == N).sum()))
    print("\none-slot misses per trial over", N, "runs,", name)
    print(tab.to_string())
with pd.option_context("display.width", 200):
    print(S.to_string(index=False))
