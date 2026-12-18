"""Why does the DFE do better with fewer inputs? Protocol and analysis.

Usage: python dfe_inputs.py WORKDIR

Background (small_net_posthoc.py, trials 600-2599, not planned): a linear DFE with 22 inputs
(8 samples y[t-1..t+6] and 6 past decisions) had 0.66 [0.50, 0.84] points more correct relay frames
than the 46-input DFE (17 samples y[t-4..t+12], 12 decisions) at 70 Hz, and the same at 5 and
20 Hz. This script replicates that on new trials and tests three explanations.

Receiver: the DFE of implementation.cpp (online<1>, k=0): NLMS on pilots (step 0.5) and then
decision-directed (step mu = 0.05), weights updated by mu (target - q) x / E, where
E = 0.01 + sum x^2 over all inputs. Only the inputs, mu, or the source of past decisions and
training targets change between variants; everything else is the kernel as committed.

Trials 2600-4599 (10 runs of 200; never used with factory_link before), 14 dB, 5/20/70 Hz,
same channel, noise and information-bit generators as new_seeds.py.

Explanations and their tests (all at 70 Hz, where the gap is; the same numbers are reported at
5 and 20 Hz):
 M1 adaptation speed. NLMS divides the step by E, which is about twice as large with 46 inputs,
    so with the same mu each weight moves about half as far per symbol and the 46-input DFE
    follows the fading more slowly. Test: closure fraction
      f = [DFE46(mu 0.1) - DFE46(mu 0.05)] / [DFE22(mu 0.05) - DFE46(mu 0.05)]
    (correct frames; paired bootstrap of the ratio of means). Reading: CI lower bound >= 0.5:
    mostly adaptation speed; CI upper bound < 0.5: not mainly adaptation speed; otherwise partly.
 M2 decision errors. More past decisions and wrong decision-directed targets can feed errors back.
    Test: both DFEs with genie decisions (past decisions and training targets are the true symbols,
    same steps). G = DFE22genie - DFE46genie. Reading: CI excludes zero on the positive side: the gap
    exists without decision errors; CI includes zero: the gap needs decision errors.
 M3 which inputs. 2x2 at mu 0.05: samples 17 or 8, decisions 12 or 6. Effect of the shorter sample
    window = mean of [S8D12 - S17D12, S8D6 - S17D6]; effect of fewer decisions = mean of
    [S17D6 - S17D12, S8D6 - S8D12]. Reported with CIs, no pass/fail rule.
Replication (primary): DFE22 - DFE46 at 70 Hz, CI excludes zero on the positive side.

Descriptive, no rule:
  - correct frames against input count, 6 windows centred on the channel energy (mu 0.05):
    D = 11 (y[t..t+3], 3 decisions), 16 (y[t-1..t+4], 4), 22, 30 (y[t-2..t+8], 8),
    38 (y[t-3..t+10], 10), 46;
  - step curves mu in {0.0125, 0.025, 0.05, 0.1, 0.2} for D = 46 and 22;
  - mean E and mu/E, MSE of the soft output against the transmitted symbol, BER, and the gap by
    frame position in the burst.
Metrics: correct relay frames (percent of 38), relay BER, soft-output MSE over the payload.
Bootstrap: 20000 resamples over trials, seed [20261222, doppler index, comparison index].
Cost in the slot model of sim_timing.py: 3D + 9 slots per symbol.

Checks: the base 46- and 22-input builds reproduce frames_600_2599.npz (DFE) and
small_net_frames_600_2599.npz (DFE22) on trials 600-699, frame by frame.

Outputs: dfe_inputs_frames.npz, dfe_inputs_variants.csv, dfe_inputs_tests.csv,
dfe_inputs_position.csv.
"""
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P, F, HZ = 4096, 38, (5, 20, 70)
TEST, CHECK = range(2600, 4600), range(600, 700)
# name: (pre, samples, decisions, mu, genie)
V = {"S17D12": (4, 17, 12, .05, 0), "S8D6": (1, 8, 6, .05, 0),
     "S17D6": (4, 17, 6, .05, 0), "S8D12": (1, 8, 12, .05, 0),
     "S4D3": (0, 4, 3, .05, 0), "S6D4": (1, 6, 4, .05, 0), "S11D8": (2, 11, 8, .05, 0), "S14D10": (3, 14, 10, .05, 0),
     **{f"S17D12_mu{m:g}": (4, 17, 12, m, 0) for m in (.0125, .025, .1, .2)},
     **{f"S8D6_mu{m:g}": (1, 8, 6, m, 0) for m in (.0125, .025, .1, .2)},
     "S17D12_genie": (4, 17, 12, .05, 1), "S8D6_genie": (1, 8, 6, .05, 1)}
NAMES = list(V)

work = Path(sys.argv[1]).resolve()
os.chdir(work)
sys.path.insert(0, str(work))
from factory_link import pair, c              # noqa: E402
import service as sv                          # noqa: E402

LIB = {}


def build(name):
    pre, ns, nd, mu, genie = V[name]
    src = Path("implementation.cpp").read_text()
    reps = [("D=358", f"D={2 * ns + nd}"), ("i<129", f"i<{ns}"), ("t+i-16", f"t+i-{pre}"),
            ("i<100", f"i<{nd}"), ("x[258+i]", f"x[{2 * ns}+i]"), ("step=.05;", f"step={mu!r};")]
    if genie:   # every position is labelled; keep the pilot step on pilots and mu afterwards
        reps.append(("double target=pilot[t],step=.5;", f"double target=pilot[t],step=t<{P}?.5:{mu!r};"))
    for old, new in reps:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    Path(f"dfein_{name}.cpp").write_text(src)
    subprocess.run(f"g++ -O3 -std=c++17 -march=native -ffast-math -shared -fPIC dfein_{name}.cpp "
                   f"-o dfein_{name}.so".split(), check=True)
    fn = sv.ct.CDLL(f"./dfein_{name}.so").run
    fn.argtypes = sv.run.argtypes
    fn.restype = None
    LIB[name] = fn


def decode(q, p):
    """service.rx with w=None, from the soft output."""
    q = q.copy(); q[P - 1] = p[P - 1]
    z = (q[P:P + 404 * F] * q[P - 1:P - 1 + 404 * F]).reshape(F, 404)
    z = np.ascontiguousarray(z[:, c.inv]); o = np.empty((F, 200))
    sv.fec(F, z, o)
    return o


def trial(job):
    b, names = job
    g = np.random.default_rng([732414, b])
    x = g.choice([-1., 1.], 20000)
    noise = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    pil = x[:P]; fill = x[P + 404 * F:]; t = c.source(info, pil, fill)
    p = np.r_[t[:P], np.zeros(len(t) - P)]
    err = np.zeros((len(HZ), len(names), F), np.uint16)
    mse = np.zeros((len(HZ), len(names)), np.float32)
    energy = np.zeros((len(HZ), len(names)), np.float32)
    pay = slice(P, P + 404 * F)
    for h, hz in enumerate(HZ):
        y = c.forward(t, pair(b, 120, 60, hz)[0], noise * 10 ** (-14 / 20))
        a = np.r_[0., np.cumsum(abs(np.r_[np.zeros(16), y, np.zeros(16)]) ** 2)]
        n = len(y); idx = np.arange(n)[pay]
        for j, name in enumerate(names):
            pre, ns, nd, mu, genie = V[name]
            d = np.empty(n); q = np.empty(n)
            LIB[name](n, 0, y, t if genie else p, d, q)
            err[h, j] = (decode(q, p) != info).sum(1)
            mse[h, j] = np.mean((q[pay] - t[pay]) ** 2)
            lo = idx - pre + 16
            energy[h, j] = .01 + nd + np.mean(a[lo + ns] - a[lo])
    return err, mse, energy


def batch(ids, names):
    with Pool(4) as pool:
        out = pool.map(trial, [(b, names) for b in ids], chunksize=10)
    return [np.stack(z) for z in zip(*out)]


def boot_idx(n, seed):
    return np.random.default_rng(seed).integers(0, n, (20000, n), dtype=np.int32)


if __name__ == "__main__":
    for name in NAMES:
        build(name)

    # Check against committed frames (trials 600-699).
    e, _, _ = batch(CHECK, ["S17D12", "S8D6"])
    old = np.load(HERE / "frames_600_2599.npz")["errors"][:len(CHECK), :, 0]
    small = np.load(HERE / "small_net_frames_600_2599.npz")
    assert list(small["methods"]) == ["NN22", "DFE22"] and tuple(small["layout"]) == (1, 8, 6)
    assert np.array_equal(e[:, :, 0], old), "46-input build does not reproduce frames_600_2599.npz"
    assert np.array_equal(e[:, :, 1], small["errors"][:len(CHECK), :, 1]), "22-input build does not reproduce DFE22"
    print("base builds reproduce the committed DFE46 and DFE22 frames (trials 600-699)", flush=True)

    err, mse, energy = batch(TEST, NAMES)
    np.savez_compressed(HERE / "dfe_inputs_frames.npz", errors=err, mse=mse, energy=energy,
                        trials=np.array(TEST), hz=np.array(HZ), variants=np.array(NAMES))
    ok = (err == 0).sum(3) / F * 100           # [trial, hz, variant]
    ber = err.sum(3) / (F * 200)
    col = {n: j for j, n in enumerate(NAMES)}

    rows = []
    for h, hz in enumerate(HZ):
        for n in NAMES:
            pre, ns, nd, mu, genie = V[n]
            j = col[n]
            rows.append(dict(hz=hz, variant=n, pre=pre, samples=ns, decisions=nd, inputs=2 * ns + nd, mu=mu,
                             genie=genie, slots=3 * (2 * ns + nd) + 9, correct_pct=ok[:, h, j].mean(),
                             ber=ber[:, h, j].mean(), mse=mse[:, h, j].mean(), mean_E=energy[:, h, j].mean(),
                             mu_over_E=mu / energy[:, h, j].mean()))
    pd.DataFrame(rows).to_csv(HERE / "dfe_inputs_variants.csv", index=False, float_format="%.6g")

    tests = []
    for h, hz in enumerate(HZ):
        K = {n: ok[:, h, col[n]] for n in NAMES}
        diffs = {
            "replication_S8D6_minus_S17D12": K["S8D6"] - K["S17D12"],
            "M2_genie_S8D6_minus_S17D12": K["S8D6_genie"] - K["S17D12_genie"],
            "M3_shorter_sample_window": ((K["S8D12"] - K["S17D12"]) + (K["S8D6"] - K["S17D6"])) / 2,
            "M3_fewer_decisions": ((K["S17D6"] - K["S17D12"]) + (K["S8D6"] - K["S8D12"])) / 2,
            "M1_S17D12_mu0.1_minus_mu0.05": K["S17D12_mu0.1"] - K["S17D12"],
            "M1_S8D6_minus_S17D12_mu0.1": K["S8D6"] - K["S17D12_mu0.1"],
            "genie_gain_S17D12": K["S17D12_genie"] - K["S17D12"],
            "genie_gain_S8D6": K["S8D6_genie"] - K["S8D6"],
        }
        for ci, (tag, x) in enumerate(diffs.items()):
            m = x[boot_idx(len(x), [20261222, h, ci])].mean(1)
            lo, hi = np.quantile(m, [.025, .975])
            tests.append(dict(hz=hz, test=tag, estimate=x.mean(), ci95_low=lo, ci95_high=hi,
                              runs_positive=int(sum(x[i:i + 200].mean() > 0 for i in range(0, len(x), 200)))))
        num, den = K["S17D12_mu0.1"] - K["S17D12"], K["S8D6"] - K["S17D12"]
        bi = boot_idx(len(num), [20261222, h, 99])
        r = num[bi].mean(1) / den[bi].mean(1)
        lo, hi = np.quantile(r, [.025, .975])
        tests.append(dict(hz=hz, test="M1_closure_fraction", estimate=num.mean() / den.mean(), ci95_low=lo,
                          ci95_high=hi, runs_positive=np.nan))
    pd.DataFrame(tests).to_csv(HERE / "dfe_inputs_tests.csv", index=False, float_format="%.6g")

    pos = []
    for h, hz in enumerate(HZ):
        for n in ("S17D12", "S8D6", "S17D12_mu0.1", "S17D12_genie", "S8D6_genie"):
            okf = (err[:, h, col[n]] == 0).mean(0) * 100
            for f in range(F):
                pos.append(dict(hz=hz, variant=n, frame=f + 1, correct_pct=okf[f]))
    pd.DataFrame(pos).to_csv(HERE / "dfe_inputs_position.csv", index=False, float_format="%.6g")

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        R = pd.DataFrame(rows)
        print(R.pivot(index="variant", columns="hz", values="correct_pct").loc[NAMES].round(3).to_string())
        print(R.pivot(index="variant", columns="hz", values="mse").loc[NAMES].round(5).to_string())
        print(R.query("hz==70")[["variant", "inputs", "mu", "mean_E", "mu_over_E", "ber"]].round(5).to_string(index=False))
        print(pd.DataFrame(tests).round(4).to_string(index=False))
