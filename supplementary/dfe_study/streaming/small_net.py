"""A neural receiver that costs the same as the DFE: protocol and analysis.

Usage: python small_net.py WORKDIR

Question. NN2 (2 tanh units, 46 inputs, 94 weights) needs 264 slots per symbol against the DFE's
147 (sim_timing.py), so it needs 1.73x the processor. Does a neural receiver that costs about the
same as the DFE detect as well as the DFE?

Cost model (sim_timing.py, generalised to D inputs; T = tanh, V = division, both 4 slots):
  linear DFE, D inputs      3D + 5 + V            D=46 -> 147
  2 tanh units, D inputs    5D + 22 + V + 2T      D=46 -> 264, D=22 -> 144 (0.98 of the DFE)
The script asserts that these formulas give sim_timing.per_symbol at D=46 for every (T, V).
D=22 is the largest input count with cost <= the DFE's. The network has 2x22 + 2 = 46 weights,
the same number as the DFE.

Receiver. Unchanged except for the input vector: same kernel (implementation.cpp, online<2>), same
initialisation, same step sizes (0.5 on pilots, 0.05 decision-directed), same normalisation,
same soft output into the same differential Viterbi decoder. Nothing is tuned. A different step
size might do better or worse; this is not tested.

Input layouts. The kernel takes received samples y[t-pre .. t-pre+ns-1] (2 reals each) and the
nd most recent decisions, so D = 2 ns + nd. In this channel 96% of a symbol's energy lands in
y[t .. t+3] (measured on trials 600-639, 5 and 70 Hz, before this script was written).
Six layouts with D = 22, fixed here before any of them was run:
  A  pre 2, 9 samples (t-2..t+6),   4 decisions
  B  pre 1, 8 samples (t-1..t+6),   6 decisions
  C  pre 1, 7 samples (t-1..t+5),   8 decisions
  D  pre 3, 10 samples (t-3..t+6),  2 decisions
  E  pre 1, 6 samples (t-1..t+4),  10 decisions
  F  pre 2, 8 samples (t-2..t+5),   6 decisions

Selection (trials 400-599, the archive's trials, already examined): the layout with the highest
mean correct relay frames over the three Doppler values (5, 20, 70 Hz, 14 dB). Ties go to the
earlier letter. Only the chosen layout is tested.

Test (trials 600-2599, 10 runs of 200, the new-seed set of new_seeds.py; DFE and NN2 frames from
frames_600_2599.npz). For each Doppler value, pooled over 2000 trials:
  primary    NN22 - DFE46 correct relay frames, percentage points of 38, paired bootstrap 95% CI
             (20000 resamples, seed [20261220, doppler index, comparison index])
  secondary  NN22 - NN94 (what shrinking costs), NN22 - DFE22 (the same 22 inputs, linear: what
             the nonlinearity adds), relay BER of all four receivers, NN22 - DFE46 BER with CI,
             runs with a positive difference out of 10
  timing     simulated thresholds of NN22 next to the DFE's, from sim_timing.timeline
Reading: "as good as the DFE" if the primary CI includes zero, "better" or "worse" if it excludes
zero on that side. Each Doppler value is read on its own.

Checks: the kernel built with the DFE46/NN2 layout (pre 4, 17 samples, 12 decisions) must reproduce
stream_frames.csv (trials 400-599) and frames_600_2599.npz (trials 600-2599) frame by frame.

Outputs: small_net_selection.csv, small_net_frames_600_2599.npz, small_net_summary.csv,
small_net_runs.csv, small_net_timing.csv.
"""
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_timing as st                       # noqa: E402

P, F, HZ = 4096, 38, (5, 20, 70)
LAYOUTS = {"A": (2, 9, 4), "B": (1, 8, 6), "C": (1, 7, 8), "D": (3, 10, 2), "E": (1, 6, 10), "F": (2, 8, 6),
           "full": (4, 17, 12)}
SELECT, TEST = range(400, 600), range(600, 2600)


def slots(H, D, T=4, V=4):
    return 3 * D + 5 + V if H == 1 else 5 * D + 22 + V + 2 * T


for T in (1, 4, 16):
    for V in (1, 4, 16):
        assert slots(1, 46, T, V) == st.per_symbol("DFE", T, V) and slots(2, 46, T, V) == st.per_symbol("NN2", T, V)
assert all(2 * ns + nd == 22 for k, (pre, ns, nd) in LAYOUTS.items() if k != "full")
assert slots(2, 22) <= slots(1, 46) < slots(2, 23)

work = Path(sys.argv[1]).resolve()
os.chdir(work)
sys.path.insert(0, str(work))
from factory_link import pair, c              # noqa: E402
import service as sv                          # noqa: E402

LIB = {}


def build(name):
    pre, ns, nd = LAYOUTS[name]
    src = Path("implementation.cpp").read_text()
    for old, new in [("D=358", f"D={2 * ns + nd}"), ("i<129", f"i<{ns}"), ("t+i-16", f"t+i-{pre}"),
                     ("i<100", f"i<{nd}"), ("x[258+i]", f"x[{2 * ns}+i]")]:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    Path(f"small_{name}.cpp").write_text(src)
    subprocess.run(f"g++ -O3 -std=c++17 -march=native -ffast-math -shared -fPIC small_{name}.cpp "
                   f"-o small_{name}.so".split(), check=True)
    fn = sv.ct.CDLL(f"./small_{name}.so").run
    fn.argtypes = sv.run.argtypes
    fn.restype = None
    LIB[name] = fn


def frames(job):
    """Relay bit errors per frame, [doppler, receiver, frame]; receivers given as (layout, k)."""
    b, rxs = job
    g = np.random.default_rng([732414, b])
    x = g.choice([-1., 1.], 20000)
    noise = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    pil = x[:P]; fill = x[P + 404 * F:]; t = c.source(info, pil, fill)
    p = np.r_[t[:P], np.zeros(len(t) - P)]
    out = np.zeros((len(HZ), len(rxs), F), np.uint16)
    for h, hz in enumerate(HZ):
        y = c.forward(t, pair(b, 120, 60, hz)[0], noise * 10 ** (-14 / 20))
        for j, (name, k) in enumerate(rxs):
            sv.run = LIB[name]
            out[h, j] = (sv.rx(y, p, k, None, P, F) != info).sum(1)
    return out


def batch(ids, rxs):
    with Pool(4) as pool:
        return np.stack(pool.map(frames, [(b, rxs) for b in ids], chunksize=10))


def boot(x, seed):
    m = np.random.default_rng(seed).choice(x, (20000, len(x))).mean(1)
    return np.quantile(m, [.025, .975])


if __name__ == "__main__":
    for name in LAYOUTS:
        build(name)

    # 1. Check: the rebuilt full layout reproduces the committed frames.
    old = pd.read_csv(HERE / "stream_frames.csv")
    ref = np.stack([np.stack([old.query("hz==@hz and method==@m").sort_values(["trial", "frame"])
                              .errors.to_numpy().reshape(-1, F) for m in ("DFE", "NN2")], 1) for hz in HZ], 1)
    e400 = batch(SELECT, [("full", 0), ("full", 1)] + [(n, 1) for n in "ABCDEF"])
    assert np.array_equal(e400[:, :, :2], ref), "full layout does not reproduce stream_frames.csv"
    print("full layout reproduces stream_frames.csv (trials 400-599)", flush=True)

    # 2. Selection on trials 400-599.
    names = ["DFE46", "NN94"] + [f"NN22-{n}" for n in "ABCDEF"]
    rows = []
    for j, nm in enumerate(names):
        lay = LAYOUTS["full" if j < 2 else nm[-1]]
        H, D = (1, 46) if j == 0 else (2, 46) if j == 1 else (2, 22)
        for h, hz in enumerate(HZ):
            e = e400[:, h, j]
            rows.append(dict(receiver=nm, pre=lay[0], samples=lay[1], decisions=lay[2], inputs=D,
                             weights=H * D + (H if H > 1 else 0), slots=slots(H, D), hz=hz,
                             correct_pct=(e == 0).mean() * 100, ber=e.sum() / (len(SELECT) * F * 200)))
    S = pd.DataFrame(rows)
    S.to_csv(HERE / "small_net_selection.csv", index=False, float_format="%.6g")
    score = S[S.receiver.str.startswith("NN22")].groupby("receiver", sort=False).correct_pct.mean()
    chosen = score.idxmax()[-1]
    print(S.pivot(index="receiver", columns="hz", values="correct_pct").loc[names].round(2).to_string())
    print("chosen layout", chosen, LAYOUTS[chosen], flush=True)

    # 3. Test on trials 600-2599.
    e = batch(TEST, [("full", 0), ("full", 1), (chosen, 1), (chosen, 0)])
    new = np.load(HERE / "frames_600_2599.npz")
    assert list(new["hz"]) == list(HZ) and list(new["methods"]) == ["DFE", "NN2"]
    assert np.array_equal(e[:, :, :2], new["errors"]), "full layout does not reproduce frames_600_2599.npz"
    print("full layout reproduces frames_600_2599.npz (trials 600-2599)", flush=True)
    np.savez_compressed(HERE / "small_net_frames_600_2599.npz", errors=e[:, :, 2:], trials=np.array(TEST),
                        hz=np.array(HZ), methods=np.array(["NN22", "DFE22"]), layout=np.array(LAYOUTS[chosen]))

    R = ["DFE46", "NN94", "NN22", "DFE22"]
    ok = (e == 0).sum(3) / F * 100                # [trial, hz, receiver], percent of frames correct
    ber = e.sum(3) / (F * 200)
    summ, runs = [], []
    for h, hz in enumerate(HZ):
        row = dict(hz=hz, trials=len(TEST), layout=chosen, pre=LAYOUTS[chosen][0], samples=LAYOUTS[chosen][1],
                   decisions=LAYOUTS[chosen][2])
        for j, r in enumerate(R):
            row[f"correct_pct_{r}"] = ok[:, h, j].mean()
            row[f"ber_{r}"] = ber[:, h, j].mean()
        for ci, (a, b) in enumerate([(2, 0), (2, 1), (2, 3)]):
            x = ok[:, h, a] - ok[:, h, b]
            lo, hi = boot(x, [20261220, h, ci])
            tag = f"{R[a]}_minus_{R[b]}"
            row.update({f"{tag}_pp": x.mean(), f"{tag}_ci_low": lo, f"{tag}_ci_high": hi,
                        f"{tag}_runs_positive": int(sum(x[i:i + 200].mean() > 0 for i in range(0, len(x), 200)))})
            for r0 in range(10):
                runs.append(dict(hz=hz, comparison=tag, run=r0 + 1, first_trial=TEST[200 * r0],
                                 diff_pp=x[200 * r0:200 * (r0 + 1)].mean()))
        xb = ber[:, h, 2] - ber[:, h, 0]
        lo, hi = boot(xb, [20261220, h, 9])
        row.update(ber_NN22_minus_DFE46=xb.mean(), ber_ci_low=lo, ber_ci_high=hi)
        summ.append(row)
    pd.DataFrame(summ).to_csv(HERE / "small_net_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(runs).to_csv(HERE / "small_net_runs.csv", index=False, float_format="%.6g")

    # 4. Simulated timing of NN22 next to DFE46 and NN94.
    base = st.per_symbol
    st.per_symbol = lambda m, T=4, V=4: slots(2, 22, T, V) if m == "NN22" else base(m, T, V)
    trows = []
    for T in (1, 4, 16):
        for V in (1, 4, 16):
            for crit, test in st.CRITERIA.items():
                g = {m: st.threshold(m, test, T, V) for m in ("DFE", "NN2", "NN22")}
                trows.append(dict(tanh_slots=T, division_slots=V, criterion=crit, dfe46_gslots=g["DFE"],
                                  nn94_gslots=g["NN2"], nn22_gslots=g["NN22"], nn22_over_dfe46=g["NN22"] / g["DFE"]))
            kp = {m: (st.per_symbol(m, T, V) + st.FRAME_SLOTS / st.FRAME) / st.TS / 1e9 for m in ("DFE", "NN2", "NN22")}
            trows.append(dict(tanh_slots=T, division_slots=V, criterion="keep_pace", dfe46_gslots=kp["DFE"],
                              nn94_gslots=kp["NN2"], nn22_gslots=kp["NN22"], nn22_over_dfe46=kp["NN22"] / kp["DFE"]))
    st.per_symbol = base
    TM = pd.DataFrame(trows)
    TM.to_csv(HERE / "small_net_timing.csv", index=False, float_format="%.6g")

    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(pd.DataFrame(summ).T.to_string())
        print(TM.query("tanh_slots==4 and division_slots==4").to_string(index=False))
        print(TM.groupby("criterion").nn22_over_dfe46.agg(["min", "max"]).to_string())
