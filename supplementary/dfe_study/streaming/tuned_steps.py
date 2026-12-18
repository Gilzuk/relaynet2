"""Neural receivers against the 22-input DFE, every receiver with its step tuned per Doppler value.

Usage: python tuned_steps.py WORKDIR

Background: dfe_inputs.py found that a 22-input DFE (8 samples y[t-1..t+6], 6 past decisions) does as
well as or better than the archive's 46-input DFE, and that at 70 Hz both DFEs want a larger
decision-directed step than the committed 0.05. The author asked for the network against the
22-input DFE with the step adapted to each Doppler value. For a fair comparison every receiver gets
the same tuning.

Receivers (implementation.cpp kernel; only the inputs and the decision-directed step mu change):
  DFE22  linear, 8 samples + 6 decisions                 75 slots per symbol (sim_timing model)
  DFE46  linear, 17 samples + 12 decisions (archive)    147
  NN22   2 tanh units, 8 samples + 6 decisions (small_net.py, 46 weights)    144
  NN94   2 tanh units, 17 samples + 12 decisions (archive NN2, 94 weights)   264
Step grid mu in {0.0125, 0.025, 0.05, 0.1, 0.2}; pilot step 0.5 unchanged.

Tuning (trials 2600-4599, used before by dfe_inputs.py): for each receiver and Doppler value, the mu
with the highest mean correct relay frames. Ties go to the smaller mu. Choosing a step per Doppler
value assumes the receiver knows the Doppler; this is the best case for every receiver alike.
Test (trials 4600-6599, 10 runs of 200, never used): every receiver at its tuned step for that
Doppler value. 14 dB, 5/20/70 Hz, generators as new_seeds.py.

Primary: NN94* - DFE22*, correct relay frames (percentage points of 38) per Doppler value, paired
bootstrap 95% CI (20000 resamples over trials, seed [20261223, doppler index, comparison index]).
Reading: CI includes zero: as good; excludes zero: better or worse. Each Doppler value on its own.
Secondary (same reading, no further rule): NN22* - DFE22*, DFE22* - DFE46*, NN94* - DFE46*,
NN94* - NN94 at 0.05 and DFE22* - DFE22 at 0.05 (what tuning gives), relay BER of every receiver,
BER differences NN94* - DFE22* and NN22* - DFE22*, runs with a positive difference out of 10.
(* = tuned step.) The test set is also run at every step so that full curves can be reported; the
comparison uses only the steps chosen on the tuning set.

Checks: DFE22 and DFE46 on the tuning set reproduce dfe_inputs_frames.npz at every step;
NN94 and NN22 at mu 0.05 reproduce frames_600_2599.npz (NN2) and small_net_frames_600_2599.npz (NN22)
on trials 600-699.

Outputs: tuned_steps_frames.npz, tuned_steps_curves.csv, tuned_steps_choice.csv,
tuned_steps_summary.csv, tuned_steps_tests.csv.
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
TUNE, TEST, CHECK = range(2600, 4600), range(4600, 6600), range(600, 700)
MUS = (.0125, .025, .05, .1, .2)
RX = {"DFE22": (1, 8, 6, 0), "DFE46": (4, 17, 12, 0), "NN22": (1, 8, 6, 1), "NN94": (4, 17, 12, 1)}  # pre, ns, nd, k
SLOTS = {"DFE22": 75, "DFE46": 147, "NN22": 144, "NN94": 264}
NAMES = [f"{r}_mu{m:g}" for r in RX for m in MUS]

work = Path(sys.argv[1]).resolve()
os.chdir(work)
sys.path.insert(0, str(work))
from factory_link import pair, c              # noqa: E402
import service as sv                          # noqa: E402

LIB = {}


def parse(name):
    r, m = name.split("_mu")
    return r, float(m)


def build(name):
    r, mu = parse(name)
    pre, ns, nd, k = RX[r]
    src = Path("implementation.cpp").read_text()
    for old, new in [("D=358", f"D={2 * ns + nd}"), ("i<129", f"i<{ns}"), ("t+i-16", f"t+i-{pre}"),
                     ("i<100", f"i<{nd}"), ("x[258+i]", f"x[{2 * ns}+i]"), ("step=.05;", f"step={mu!r};")]:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    Path(f"tuned_{name}.cpp").write_text(src)
    subprocess.run(f"g++ -O3 -std=c++17 -march=native -ffast-math -shared -fPIC tuned_{name}.cpp "
                   f"-o tuned_{name}.so".split(), check=True)
    fn = sv.ct.CDLL(f"./tuned_{name}.so").run
    fn.argtypes = sv.run.argtypes
    fn.restype = None
    LIB[name] = fn


def trial(job):
    b, names = job
    g = np.random.default_rng([732414, b])
    x = g.choice([-1., 1.], 20000)
    noise = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    pil = x[:P]; fill = x[P + 404 * F:]; t = c.source(info, pil, fill)
    p = np.r_[t[:P], np.zeros(len(t) - P)]
    err = np.zeros((len(HZ), len(names), F), np.uint16)
    for h, hz in enumerate(HZ):
        y = c.forward(t, pair(b, 120, 60, hz)[0], noise * 10 ** (-14 / 20))
        for j, name in enumerate(names):
            sv.run = LIB[name]
            err[h, j] = (sv.rx(y, p, RX[parse(name)[0]][3], None, P, F) != info).sum(1)
    return err


def batch(ids, names):
    with Pool(4) as pool:
        return np.stack(pool.map(trial, [(b, names) for b in ids], chunksize=10))


def boot(x, seed):
    i = np.random.default_rng(seed).integers(0, len(x), (20000, len(x)), dtype=np.int32)
    return np.quantile(x[i].mean(1), [.025, .975])


if __name__ == "__main__":
    for name in NAMES:
        build(name)
    col = {n: j for j, n in enumerate(NAMES)}

    # Checks.
    e = batch(CHECK, ["NN94_mu0.05", "NN22_mu0.05"])
    assert np.array_equal(e[:, :, 0], np.load(HERE / "frames_600_2599.npz")["errors"][:len(CHECK), :, 1]), "NN94"
    assert np.array_equal(e[:, :, 1], np.load(HERE / "small_net_frames_600_2599.npz")["errors"][:len(CHECK), :, 0]), "NN22"
    tune = batch(TUNE, NAMES)
    ref = np.load(HERE / "dfe_inputs_frames.npz")
    assert list(ref["trials"]) == list(TUNE)
    rv = list(ref["variants"])
    for r, base in (("DFE46", "S17D12"), ("DFE22", "S8D6")):
        for m in MUS:
            v = base if m == .05 else f"{base}_mu{m:g}"
            assert np.array_equal(tune[:, :, col[f"{r}_mu{m:g}"]], ref["errors"][:, :, rv.index(v)]), (r, m)
    print("checks passed: NN94/NN22 reproduce trials 600-699; DFE22/DFE46 reproduce dfe_inputs at every step", flush=True)

    # Tuning: highest mean correct frames; ties to the smaller step (MUS is ascending, argmax takes the first).
    ok_tune = (tune == 0).sum(3) / F * 100
    choice, curves = {}, []
    for h, hz in enumerate(HZ):
        for r in RX:
            means = [ok_tune[:, h, col[f"{r}_mu{m:g}"]].mean() for m in MUS]
            choice[r, hz] = MUS[int(np.argmax(means))]
            for m, v in zip(MUS, means):
                curves.append(dict(set="tune", hz=hz, receiver=r, mu=m, correct_pct=v, chosen=m == choice[r, hz]))
    pd.DataFrame([dict(receiver=r, hz=hz, mu=m) for (r, hz), m in choice.items()]).to_csv(
        HERE / "tuned_steps_choice.csv", index=False)

    test = batch(TEST, NAMES)
    np.savez_compressed(HERE / "tuned_steps_frames.npz", tune=tune, test=test, tune_trials=np.array(TUNE),
                        test_trials=np.array(TEST), hz=np.array(HZ), variants=np.array(NAMES))
    ok = (test == 0).sum(3) / F * 100
    ber = test.sum(3) / (F * 200)
    for h, hz in enumerate(HZ):
        for r in RX:
            for m in MUS:
                j = col[f"{r}_mu{m:g}"]
                curves.append(dict(set="test", hz=hz, receiver=r, mu=m, correct_pct=ok[:, h, j].mean(),
                                   ber=ber[:, h, j].mean(), chosen=m == choice[r, hz]))
    pd.DataFrame(curves).to_csv(HERE / "tuned_steps_curves.csv", index=False, float_format="%.6g")

    summ, tests = [], []
    for h, hz in enumerate(HZ):
        K = {r: col[f"{r}_mu{choice[r, hz]:g}"] for r in RX}
        K.update({f"{r}@0.05": col[f"{r}_mu0.05"] for r in RX})
        for r in RX:
            summ.append(dict(hz=hz, receiver=r, slots=SLOTS[r], tuned_mu=choice[r, hz],
                             correct_pct_tuned=ok[:, h, K[r]].mean(), ber_tuned=ber[:, h, K[r]].mean(),
                             correct_pct_mu0p05=ok[:, h, K[f"{r}@0.05"]].mean(),
                             ber_mu0p05=ber[:, h, K[f"{r}@0.05"]].mean()))
        comps = [("NN94*", "DFE22*", ok), ("NN22*", "DFE22*", ok), ("DFE22*", "DFE46*", ok), ("NN94*", "DFE46*", ok),
                 ("NN94*", "NN94@0.05", ok), ("DFE22*", "DFE22@0.05", ok),
                 ("NN94*", "DFE22*", ber), ("NN22*", "DFE22*", ber)]
        for ci, (a, b, M) in enumerate(comps):
            x = M[:, h, K[a.rstrip("*")]] - M[:, h, K[b.rstrip("*")]]
            lo, hi = boot(x, [20261223, h, ci])
            tests.append(dict(hz=hz, comparison=f"{a} - {b}", metric="correct_pp" if M is ok else "ber",
                              estimate=x.mean(), ci95_low=lo, ci95_high=hi,
                              runs_positive=int(sum(x[i:i + 200].mean() > 0 for i in range(0, len(x), 200)))))
    pd.DataFrame(summ).to_csv(HERE / "tuned_steps_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(tests).to_csv(HERE / "tuned_steps_tests.csv", index=False, float_format="%.6g")

    with pd.option_context("display.width", 220, "display.max_rows", 200):
        C = pd.DataFrame(curves)
        print(C.pivot_table(index=["receiver", "mu"], columns=["set", "hz"], values="correct_pct").round(3).to_string())
        print(pd.DataFrame(summ).round(5).to_string(index=False))
        print(pd.DataFrame(tests).round(5).to_string(index=False))
