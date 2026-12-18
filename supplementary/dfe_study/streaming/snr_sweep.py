"""The tuned-step comparison of tuned_steps.py at every SNR from 0 to 20 dB.

Usage: python snr_sweep.py WORKDIR

Receivers, kernels and step grid are those of tuned_steps.py (imported from it):
DFE22, DFE46, NN22, NN94; decision-directed step mu in {0.0125, 0.025, 0.05, 0.1, 0.2}.
SNR in dB as in factory_link.py: unit-variance complex noise scaled by 10^(-SNR/20), the same
convention as the 14 dB used everywhere else in this directory. SNR grid 0, 1, ..., 20 dB.
Doppler 5, 20, 70 Hz. Channel, data and noise of a trial are the same at every SNR; only the
noise scale changes.

Tuning (trials 2600-3599, used before for tuning at 14 dB): for each SNR, Doppler value and
receiver, the mu with the highest mean correct relay frames; ties go to the lower relay BER, then
to the smaller mu. Choosing mu per SNR and Doppler assumes the receiver knows both; this best case
is given to every receiver alike.
Test (trials 6600-8599, 10 runs of 200, never used): every receiver at its tuned mu, and at
mu 0.05 for reference.

Primary: NN94* - DFE22*, correct relay frames (percentage points of 38), at every SNR and Doppler
value, paired bootstrap 95% CI (20000 resamples over trials; one resample set per SNR and Doppler,
seed [20261224, SNR, doppler index], shared by all comparisons there). Reading per cell: CI includes
zero: as good; excludes zero: better or worse. There are 63 cells and no multiplicity correction;
about 3 cells are expected to exclude zero by chance where there is no difference, so isolated
cells are not read as findings, only runs of neighbouring SNRs.
Secondary, same reading: NN22* - DFE22*, DFE22* - DFE46*, NN94* - DFE46*, relay BER of each receiver
and NN94* - DFE22* in BER.

Check: at 14 dB the tuning trials reproduce tuned_steps_frames.npz (its first 1000 tuning
trials) for all 20 receiver-step variants, in correct frames and bit errors per trial.

Outputs: snr_sweep_tuning.csv (mean correct frames and BER per SNR, Doppler, variant on the tuning
trials, with the choice), snr_sweep_test.npz (per test trial: correct frames and bit errors of each
receiver at its tuned mu and at 0.05), snr_sweep_summary.csv, snr_sweep_tests.csv.
"""
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("tuned_steps", HERE / "tuned_steps.py")
ts = importlib.util.module_from_spec(spec)
sys.modules["tuned_steps"] = ts
spec.loader.exec_module(ts)                   # uses sys.argv[1] as WORKDIR; its __main__ block does not run

P, F, HZ, MUS, RX = ts.P, ts.F, ts.HZ, ts.MUS, list(ts.RX)
SNRS = list(range(0, 21))
TUNE, TEST = range(2600, 3600), range(6600, 8600)
NAMES = ts.NAMES
ROLES = [f"{r}*" for r in RX] + [f"{r}@0.05" for r in RX]


def trial(job):
    """job = (b, plan); plan[(snr, h)] = list of variant names. Returns {(snr, h): (correct, biterr)}."""
    b, plan = job
    g = np.random.default_rng([732414, b])
    x = g.choice([-1., 1.], 20000)
    noise = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    pil = x[:P]; fill = x[P + 404 * F:]; t = ts.c.source(info, pil, fill)
    p = np.r_[t[:P], np.zeros(len(t) - P)]
    out = {}
    for h, hz in enumerate(HZ):
        H = ts.pair(b, 120, 60, hz)[0]
        for snr in SNRS:
            names = plan.get((snr, h))
            if not names:
                continue
            y = ts.c.forward(t, H, noise * 10 ** (-snr / 20))
            cor = np.zeros(len(names), np.uint8); be = np.zeros(len(names), np.uint16)
            for j, name in enumerate(names):
                ts.sv.run = ts.LIB[name]
                e = (ts.sv.rx(y, p, ts.RX[ts.parse(name)[0]][3], None, P, F) != info).sum(1)
                cor[j] = (e == 0).sum(); be[j] = e.sum()
            out[snr, h] = (cor, be)
    return out


def batch(ids, plan):
    out = []
    with Pool(4) as pool:
        for r in pool.imap(trial, [(b, plan) for b in ids], chunksize=5):
            out.append(r)
            if len(out) % 100 == 0:
                print(len(out), "of", len(ids), "trials", flush=True)
    return out


if __name__ == "__main__":
    for name in NAMES:
        ts.build(name)

    # Tuning, all variants.
    plan = {(s, h): NAMES for s in SNRS for h in range(len(HZ))}
    res = batch(TUNE, plan)
    cor = np.stack([[[r[s, h][0] for h in range(len(HZ))] for s in SNRS] for r in res])   # [trial, snr, hz, var]
    be = np.stack([[[r[s, h][1] for h in range(len(HZ))] for s in SNRS] for r in res])

    ref = np.load(HERE / "tuned_steps_frames.npz")
    assert list(ref["variants"]) == NAMES and list(ref["tune_trials"][:len(TUNE)]) == list(TUNE)
    e14 = ref["tune"][:len(TUNE)]                                                          # [trial, hz, var, frame]
    s14 = SNRS.index(14)
    assert np.array_equal(cor[:, s14], (e14 == 0).sum(3)), "14 dB correct frames differ from tuned_steps"
    assert np.array_equal(be[:, s14], e14.sum(3)), "14 dB bit errors differ from tuned_steps"
    print("14 dB tuning trials reproduce tuned_steps_frames.npz for all 20 variants", flush=True)

    rows, choice = [], {}
    for si, s in enumerate(SNRS):
        for h, hz in enumerate(HZ):
            for r in RX:
                js = [NAMES.index(f"{r}_mu{m:g}") for m in MUS]
                c = cor[:, si, h, js].mean(0) / F * 100
                bb = be[:, si, h, js].mean(0) / (F * 200)
                best = sorted(range(len(MUS)), key=lambda i: (-c[i], bb[i], MUS[i]))[0]
                choice[s, h, r] = MUS[best]
                for i, m in enumerate(MUS):
                    rows.append(dict(snr=s, hz=hz, receiver=r, mu=m, correct_pct=c[i], ber=bb[i], chosen=i == best))
    pd.DataFrame(rows).to_csv(HERE / "snr_sweep_tuning.csv", index=False, float_format="%.6g")
    print("tuning done", flush=True)

    # Test: each receiver at its tuned mu and at 0.05.
    names_for = {(s, h): [f"{r}_mu{choice[s, h, r]:g}" for r in RX] + [f"{r}_mu0.05" for r in RX]
                 for s in SNRS for h in range(len(HZ))}
    plan = {k: sorted(set(v)) for k, v in names_for.items()}
    res = batch(TEST, plan)
    tc = np.zeros((len(TEST), len(SNRS), len(HZ), len(ROLES)), np.uint8)
    tb = np.zeros_like(tc, dtype=np.uint16)
    for i, r in enumerate(res):
        for (s, h), (c, b) in r.items():
            u = plan[s, h]
            for k, nm in enumerate(names_for[s, h]):
                tc[i, SNRS.index(s), h, k] = c[u.index(nm)]
                tb[i, SNRS.index(s), h, k] = b[u.index(nm)]
    np.savez_compressed(HERE / "snr_sweep_test.npz", correct=tc, bit_errors=tb, trials=np.array(TEST),
                        snr=np.array(SNRS), hz=np.array(HZ), roles=np.array(ROLES))

    ok = tc / F * 100
    ber = tb / (F * 200)
    R = {nm: k for k, nm in enumerate(ROLES)}
    summ, tests = [], []
    comps = [("NN94*", "DFE22*", "correct_pp"), ("NN22*", "DFE22*", "correct_pp"), ("DFE22*", "DFE46*", "correct_pp"),
             ("NN94*", "DFE46*", "correct_pp"), ("NN94*", "DFE22*", "ber")]
    for si, s in enumerate(SNRS):
        for h, hz in enumerate(HZ):
            for r in RX:
                summ.append(dict(snr=s, hz=hz, receiver=r, slots=ts.SLOTS[r], tuned_mu=choice[s, h, r],
                                 correct_pct_tuned=ok[:, si, h, R[f"{r}*"]].mean(),
                                 ber_tuned=ber[:, si, h, R[f"{r}*"]].mean(),
                                 correct_pct_mu0p05=ok[:, si, h, R[f"{r}@0.05"]].mean(),
                                 ber_mu0p05=ber[:, si, h, R[f"{r}@0.05"]].mean()))
            idx = np.random.default_rng([20261224, s, h]).integers(0, len(TEST), (20000, len(TEST)), dtype=np.int32)
            for a, b, metric in comps:
                M = ok if metric == "correct_pp" else ber
                x = M[:, si, h, R[a]] - M[:, si, h, R[b]]
                lo, hi = np.quantile(x[idx].mean(1), [.025, .975])
                verdict = "as good" if lo <= 0 <= hi else ("A better" if (lo > 0) == (metric == "correct_pp") else "A worse")
                tests.append(dict(snr=s, hz=hz, comparison=f"{a} - {b}", metric=metric, estimate=x.mean(),
                                  ci95_low=lo, ci95_high=hi, reading=verdict,
                                  runs_positive=int(sum(x[i:i + 200].mean() > 0 for i in range(0, len(x), 200)))))
    pd.DataFrame(summ).to_csv(HERE / "snr_sweep_summary.csv", index=False, float_format="%.6g")
    T = pd.DataFrame(tests)
    T.to_csv(HERE / "snr_sweep_tests.csv", index=False, float_format="%.6g")

    with pd.option_context("display.width", 220, "display.max_rows", 400):
        S = pd.DataFrame(summ)
        print(S.pivot_table(index="snr", columns=["hz", "receiver"], values="correct_pct_tuned").round(2).to_string())
        print(S.pivot_table(index="snr", columns=["hz", "receiver"], values="tuned_mu").to_string())
        print(T.query("comparison=='NN94* - DFE22*' and metric=='correct_pp'")
              .pivot(index="snr", columns="hz", values=["estimate", "reading"]).to_string())
