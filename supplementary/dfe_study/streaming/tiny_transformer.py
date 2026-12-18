"""The smallest transformer encoder as an online streaming relay receiver, with and without mask.

Usage: python tiny_transformer.py WORKDIR

Question (author's request): does a transformer encoder, made as small as possible, do better in
the streaming relay than the 22-input DFE and the neural receivers tested so far? Two variants:
one with an attention mask and one without (the thesis transformer has none).

Model (online_harness.py): the 22 inputs of DFE22/NN22 as 14 tokens (6 past decisions oldest first,
then the samples y[t-1..t+6]); raw token features [Re, Im, decision]; d_model 4; 2 heads of size 2;
one encoder layer; feed-forward width 8 with ReLU; fixed sinusoidal positions; Xavier-uniform
initial weights from a fixed seed, the same for every trial; linear read-out over all 14 token
outputs, initialised to zero (so the receiver starts at q = 0, like the DFE). 241 parameters.
  TF_full    no attention mask (as in the thesis model).
  TF_causal  causal mask in time order: each token attends to itself and earlier tokens.
Differences from the thesis transformer (checkpoint_18_transformer_relay.py), chosen before any run:
pre-norm LayerNorm with no final norm instead of post-norm, because a per-token norm on 4-dimensional
tokens removes the sample amplitudes an equaliser needs; read-out over all tokens instead of the
centre token, so that the model contains the linear DFE as a special case and so that the mask
changes the output in a one-layer model; no dropout; much smaller sizes (the thesis uses d_model 32,
4 heads, 2 layers, width 64).

Training: online, as every receiver in this directory. The update is the kernel's own rule applied
to all parameters, theta += step (target - q) grad q / (0.01 + |grad q|^2): pilots with step 0.5,
then decision-directed with step mu. online_harness.check() shows that this harness reproduces the
C++ DFE22 and NN22 exactly; it is run here on trials 4600-4609 at all three Doppler values and must
give zero mismatches.
Development: trials 600-603 at 5 Hz were used only to check that both variants train without
numerical failure (soft-output MSE); no frame or bit error was looked at.

Tuning (trials 2600-2799, 200 trials, a subset of the DFE tuning trials; fewer because the transformer
costs much more to simulate): mu in {0.0125, 0.025, 0.05, 0.1, 0.2} per variant and Doppler value;
highest mean correct relay frames, ties to lower BER, then smaller mu.
Test (trials 4600-6599, the test trials of tuned_steps.py): each variant at its tuned mu, 14 dB,
5/20/70 Hz. The comparison receivers are the tuned DFE22, NN22, NN94 and DFE46 of tuned_steps.py on
the same trials (paired).
Primary: TF_full* - DFE22* and TF_causal* - DFE22*, correct relay frames (percentage points of 38),
per Doppler value, paired bootstrap 95% CI (20000 resamples, seed [20261225, doppler index,
comparison index]). Reading: CI includes zero: as good; excludes zero: better or worse.
Secondary: each variant against NN94*, TF_full* - TF_causal*, relay BER of each and the BER
differences against DFE22*, runs with a positive difference out of 10, slots per symbol.

Outputs: tiny_transformer_tuning.csv, tiny_transformer_frames.npz, tiny_transformer_summary.csv,
tiny_transformer_tests.csv.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import online_harness as oh                    # noqa: E402

work = Path(sys.argv[1]).resolve()
os.chdir(work)
sys.path.insert(0, str(work))
from factory_link import pair, c              # noqa: E402
import service as sv                          # noqa: E402

HZ, MUS, F = (5, 20, 70), (.0125, .025, .05, .1, .2), oh.F
TUNE, TEST = range(2600, 2800), range(4600, 6600)
TF = ("TF_full", "TF_causal")
CHUNK = 400


def job(args):
    import torch
    torch.set_num_threads(1)
    model, hz, entries = args
    data = [oh.make_trial(b, hz, c, pair) for b, _ in entries]
    Y = np.stack([d[0] for d in data]); Pm = np.stack([d[1] for d in data])
    q = oh.run(model, Y, Pm, np.array([m for _, m in entries]))
    err = np.stack([(oh.decode(q[i], Pm[i, oh.P - 1], c, sv.fec) != data[i][2]).sum(1) for i in range(len(entries))])
    return model, hz, entries, err.astype(np.uint16)


def batch(entries_by_key):
    jobs = [(m, hz, e[i:i + CHUNK]) for (m, hz), e in entries_by_key.items() for i in range(0, len(e), CHUNK)]
    out = {}
    with Pool(4) as pool:
        for k, (m, hz, ent, err) in enumerate(pool.imap_unordered(job, jobs)):
            for (b, mu), e in zip(ent, err):
                out[m, hz, b, mu] = e
            print(f"{k + 1}/{len(jobs)} jobs", flush=True)
    return out


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    bad = oh.check(work, c, pair, sv.fec, HERE, trials=range(4600, 4610))
    assert bad == 0, f"harness differs from the C++ kernel in {bad} (trial, Doppler, receiver) cases"
    print("harness reproduces C++ DFE22 and NN22 on trials 4600-4609, all Doppler values", flush=True)

    tune = batch({(m, hz): [(b, mu) for b in TUNE for mu in MUS] for m in TF for hz in HZ})
    rows, choice = [], {}
    for m in TF:
        for hz in HZ:
            stats = []
            for mu in MUS:
                e = np.stack([tune[m, hz, b, mu] for b in TUNE])
                stats.append(((e == 0).mean() * 100, e.sum() / (len(TUNE) * F * 200), mu))
            best = sorted(stats, key=lambda s: (-s[0], s[1], s[2]))[0][2]
            choice[m, hz] = best
            rows += [dict(model=m, hz=hz, mu=s[2], correct_pct=s[0], ber=s[1], chosen=s[2] == best) for s in stats]
    pd.DataFrame(rows).to_csv(HERE / "tiny_transformer_tuning.csv", index=False, float_format="%.6g")

    test = batch({(m, hz): [(b, choice[m, hz]) for b in TEST] for m in TF for hz in HZ})
    E = np.zeros((len(TEST), len(HZ), len(TF), F), np.uint16)
    for i, b in enumerate(TEST):
        for h, hz in enumerate(HZ):
            for j, m in enumerate(TF):
                E[i, h, j] = test[m, hz, b, choice[m, hz]]
    np.savez_compressed(HERE / "tiny_transformer_frames.npz", errors=E, trials=np.array(TEST), hz=np.array(HZ),
                        models=np.array(TF), mu=np.array([[choice[m, hz] for m in TF] for hz in HZ]))

    ref = np.load(HERE / "tuned_steps_frames.npz")
    assert list(ref["test_trials"]) == list(TEST)
    names = list(ref["variants"])
    ch = pd.read_csv(HERE / "tuned_steps_choice.csv")
    R = {}
    for h, hz in enumerate(HZ):
        for r in ("DFE22", "DFE46", "NN22", "NN94"):
            mu = float(ch.query("receiver == @r and hz == @hz").mu.iloc[0])
            R[r, h] = ref["test"][:, h, names.index(f"{r}_mu{mu:g}")]
        for j, m in enumerate(TF):
            R[m, h] = E[:, h, j]
    cost = {m: oh.slots(m) for m in TF}
    cost.update({"DFE22": 75, "DFE46": 147, "NN22": 144, "NN94": 264})
    summ, tests = [], []
    for h, hz in enumerate(HZ):
        for r in ("DFE22", "DFE46", "NN22", "NN94") + TF:
            e = R[r, h]
            summ.append(dict(hz=hz, receiver=r, slots=cost[r], params=oh.n_params(r) if r in oh.MODELS else np.nan,
                             tuned_mu=choice.get((r, hz), np.nan), correct_pct=(e == 0).mean() * 100,
                             ber=e.sum() / (len(TEST) * F * 200)))
        comps = [("TF_full", "DFE22", "correct_pp"), ("TF_causal", "DFE22", "correct_pp"),
                 ("TF_full", "NN94", "correct_pp"), ("TF_causal", "NN94", "correct_pp"),
                 ("TF_full", "TF_causal", "correct_pp"), ("TF_full", "DFE22", "ber"), ("TF_causal", "DFE22", "ber")]
        for ci, (a, b, metric) in enumerate(comps):
            va = (R[a, h] == 0).sum(1) / F * 100 if metric == "correct_pp" else R[a, h].sum(1) / (F * 200)
            vb = (R[b, h] == 0).sum(1) / F * 100 if metric == "correct_pp" else R[b, h].sum(1) / (F * 200)
            x = va - vb
            idx = np.random.default_rng([20261225, h, ci]).integers(0, len(x), (20000, len(x)), dtype=np.int32)
            lo, hi = np.quantile(x[idx].mean(1), [.025, .975])
            tests.append(dict(hz=hz, comparison=f"{a}* - {b}*", metric=metric, estimate=x.mean(), ci95_low=lo,
                              ci95_high=hi, runs_positive=int(sum(x[i:i + 200].mean() > 0 for i in range(0, len(x), 200)))))
    S, T = pd.DataFrame(summ), pd.DataFrame(tests)
    S.to_csv(HERE / "tiny_transformer_summary.csv", index=False, float_format="%.6g")
    T.to_csv(HERE / "tiny_transformer_tests.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(pd.DataFrame(rows).round(5).to_string(index=False))
        print(S.round(5).to_string(index=False))
        print(T.round(5).to_string(index=False))
