"""Replication of the streaming detection result on new channels, bits and noise.

Usage: python new_seeds.py WORKDIR

WORKDIR is the transfer200 working copy at ca42e5e0 with the streaming archive copied in and
built (VERIFY.md). Outputs are written beside this script.

PROTOCOL (fixed and committed before the first run)
  Trials 600-2599: ten runs of 200 consecutive trial IDs. Every earlier factory or streaming run
  used IDs <= 599, so channels (seed [61724, b]), bits and noise ([732414, b]) and information
  bits ([77010, b]) are all new. Same 120 x 60 m hall, 14 dB, Doppler 5, 20 and 70 Hz, same two
  receivers, streaming kernel and decoder as run_stream.py.
  Primary metric, per Doppler: paired difference NN2 - DFE in correct relay frames, as a percentage
  of the 38 frames of each trial, pooled over all 2000 trials. 95% paired bootstrap interval,
  20,000 resamples, generator seed [20261219, hz].
  Original result, trials 400-599 (decompose_paired.csv): +0.28 [0.01, 0.58] at 5 Hz,
  +0.08 [-0.42, 0.54] at 20 Hz, -1.22 [-2.34, -0.38] at 70 Hz.
  Verdict per Doppler: "replicated" if the pooled interval excludes zero with the original sign,
  "reversed" if it excludes zero with the opposite sign, otherwise "not resolved". At 20 Hz the
  original interval contains zero; there "consistent" means the pooled interval contains zero too.
  Secondary, reported without a verdict: each run's difference and interval, how many runs share
  the pooled sign, relay bit errors, and correct frames ready by the quarter-coherence limit.
  That last one depends on host timing (repeat_timing.py).
Checks: transmitted symbols equal a re-encoding of the decoded bits in every trial, and the first
trial of each run decodes identically in streaming and batch form.
"""
import ctypes as ct
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
work = Path(sys.argv[1]).resolve()
os.chdir(work)
sys.path.insert(0, str(work))
from factory_link import pair, c, np, pd      # noqa: E402  (working-copy modules)
from compact_factory import switch            # noqa: E402
import service as sv                          # noqa: E402

RUNS, PER_RUN, FIRST_ID = 10, 200, 600
ORIGINAL = {5: 0.276316, 20: 0.078947, 70: -1.223684}
P, F = 4096, 38

switch()
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
fn = ct.CDLL("./stream.so").stream
fn.argtypes = [ct.c_int, c.C, c.D, c.D, c.D, np.ctypeslib.ndpointer(np.int32), c.D, c.D, c.D]
fn.restype = None
perm = c.perm.astype(np.int32)
d, q, tx = [np.empty(20000) for _ in range(3)]
times = np.empty(70)
r = np.empty((F, 200))


def one(b, hz, k):
    H = pair(b, 120, 60, hz)[0]
    g = np.random.default_rng([732414, b])
    x = g.choice([-1., 1.], 20000)
    noise = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    pil = x[:P]; fill = x[P + 404 * F:]; t = c.source(info, pil, fill)
    p = np.r_[t[:P], np.zeros(len(t) - P)]
    y = c.forward(t, H, noise * 10 ** (-14 / 20))
    fn(k, y, p, d, q, perm, r, tx, times)
    assert np.array_equal(tx[:19448], c.source(r, pil, fill)[:19448])
    return y, p, info


# Warm-up as in run_stream.py (trials 390-399, not recorded).
for b in range(390, 400):
    for k in (0, 1):
        one(b, 20, k)

rows = []
for run in range(1, RUNS + 1):
    order = np.random.default_rng([5021, run])
    ids = range(FIRST_ID + PER_RUN * (run - 1), FIRST_ID + PER_RUN * run)
    for b in ids:
        for hz in order.permutation([5, 20, 70]):
            for k in order.permutation([0, 1]):
                y, p, info = one(b, hz, k)
                if b == ids[0]:
                    assert np.array_equal(r, sv.rx(y, p, k, None, P, F)), "streaming != batch"
                misses = (p[:P] != d[:P]).reshape(32, 128).sum(1)
                hits = np.flatnonzero(np.convolve((misses <= 1).astype(int), [1, 1, 1], "valid") == 3)
                j = hits[0] + 2 if len(hits) else None
                errors = (r != info).sum(1)
                stamps = times[32:] / 1e6
                limit = .423e3 / (4 * hz)
                rows.append(dict(run=run, trial=b, hz=int(hz), method=["DFE", "NN2"][k],
                                 lock_symbols=(j + 1) * 128 if j is not None else None,
                                 first_ms=stamps[0], last_ms=stamps[-1], bit_errors=int(errors.sum()),
                                 correct=int((errors == 0).sum()),
                                 correct_in_time=int(((errors == 0) & (stamps <= limit)).sum())))
    print("run", run, "done", flush=True)

T = pd.DataFrame(rows)
T.to_csv(HERE / "new_seeds_trials.csv.gz", index=False, float_format="%.6f")


def paired(g, metric, seed):
    w = g.pivot(index="trial", columns="method", values=metric)
    x = (w.NN2 - w.DFE).to_numpy() / F * 100
    boot = np.random.default_rng(seed).choice(x, (20000, len(x))).mean(1)
    lo, hi = np.quantile(boot, [.025, .975])
    return x.mean(), lo, hi


per_run, summary = [], []
for hz, g in T.groupby("hz"):
    for run, h in g.groupby("run"):
        m, lo, hi = paired(h, "correct", [20261219, hz, run])
        ber = h.groupby("method").bit_errors.sum() / (len(h) / 2 * F * 200)
        per_run.append(dict(hz=hz, run=run, trials=len(h) // 2, nn2_minus_dfe_pp=m, ci95_low=lo, ci95_high=hi,
                            ber_dfe=ber.DFE, ber_nn2=ber.NN2))
    m, lo, hi = paired(g, "correct", [20261219, hz])
    mt, lot, hit = paired(g, "correct_in_time", [20261219, hz, 99])
    o = ORIGINAL[hz]
    if hz == 20:
        verdict = "consistent" if lo <= 0 <= hi else f"resolved, {'positive' if lo > 0 else 'negative'}"
    elif lo > 0 or hi < 0:
        verdict = "replicated" if np.sign(m) == np.sign(o) else "reversed"
    else:
        verdict = "not resolved"
    runs = pd.DataFrame([x for x in per_run if x["hz"] == hz])
    ber = g.groupby("method").bit_errors.sum() / (len(g) / 2 * F * 200)
    summary.append(dict(hz=hz, trials=len(g) // 2, original_pp=o, pooled_pp=m, ci95_low=lo, ci95_high=hi,
                        verdict=verdict, runs_positive=int((runs.nn2_minus_dfe_pp > 0).sum()),
                        runs_negative=int((runs.nn2_minus_dfe_pp < 0).sum()),
                        runs_excluding_zero=int(((runs.ci95_low > 0) | (runs.ci95_high < 0)).sum()),
                        ber_dfe=ber.DFE, ber_nn2=ber.NN2,
                        in_time_pp=mt, in_time_ci95_low=lot, in_time_ci95_high=hit))
pd.DataFrame(per_run).to_csv(HERE / "new_seeds_runs.csv", index=False, float_format="%.6g")
S = pd.DataFrame(summary)
S.to_csv(HERE / "new_seeds_summary.csv", index=False, float_format="%.6g")
with pd.option_context("display.width", 220):
    print(pd.DataFrame(per_run).to_string(index=False))
    print(S.to_string(index=False))
