"""The smallest LSTM block as an online streaming relay receiver, one-directional and bidirectional.

Usage: python tiny_lstm.py WORKDIR

Question (author's request, after the transformer of tiny_transformer.py): does a small LSTM block do
better in the streaming relay than the 22-input DFE and the neural receivers tested so far? Two
variants, the recurrent counterparts of the transformer's masked and unmasked forms:
  LSTM    one direction, in time order: the state at each token has seen that token and earlier ones.
  BiLSTM  both directions (Farsad and Goldsmith's sliding bidirectional detector, cited in the paper):
          the output at each token has seen the whole window.

Model (defined here, registered in online_harness.MODELS; online_harness.py itself is unchanged):
the 22 inputs of DFE22/NN22 as the transformer's 14 tokens (6 past decisions oldest first, then the
samples y[t-1..t+6]); raw token features [Re, Im, decision]; one LSTM layer, hidden size 4 per
direction (the transformer's d_model), gates i, f, g, o as in torch.nn.LSTM; state and cell reset to
zero at every symbol (a sliding-window detector, like the transformer: the window is the only
memory); weights uniform in +-1/sqrt(4) (torch.nn.LSTM's default) from a fixed seed, the same for
every trial; gate biases zero except the forget gate at 1; linear read-out over the hidden states of
all 14 tokens, initialised to zero (so the receiver starts at q = 0, like the DFE). No linear skip
from the inputs: the block is a plain LSTM. 185 parameters (LSTM), 369 (BiLSTM).
These choices were fixed before any run. A unit check (lstm_unit_check) confirms that the batched
implementation gives the hidden states of torch.nn.LSTM with the same weights.

Training: online, exactly as tiny_transformer.py, by the kernel's own rule applied to all parameters,
theta += step (target - q) grad q / (0.01 + |grad q|^2): pilots with step 0.5, then decision-directed
with step mu. online_harness.check() is rerun on trials 4600-4609 at all three Doppler values and
must give zero mismatches against the C++ DFE22 and NN22.
Development: trials 600-603 at 5 Hz were used only to check that both variants train without
numerical failure (soft-output MSE); no frame or bit error was looked at.

Tuning (trials 2600-2799, the transformer's tuning trials): mu in {0.0125, 0.025, 0.05, 0.1, 0.2}
per variant and Doppler value; highest mean correct relay frames, ties to lower BER, then smaller mu.
Test (trials 4600-6599): each variant at its tuned mu, 14 dB, 5/20/70 Hz, paired with the tuned
DFE22, DFE46, NN22 and NN94 of tuned_steps.py and the tuned transformers of tiny_transformer.py.
Primary: LSTM* - DFE22* and BiLSTM* - DFE22*, correct relay frames (percentage points of 38), per
Doppler value, paired bootstrap 95% CI (20000 resamples, seed [20261218, doppler index, comparison
index]). Reading: CI includes zero: as good; excludes zero: better or worse.
Secondary: each variant against NN94*; LSTM* - TF_causal* and BiLSTM* - TF_full*; BiLSTM* - LSTM*;
relay BER of each and the BER differences against DFE22*; runs with a positive difference out of 10;
slots per symbol (same counting rules as online_harness.slots).

Outputs: tiny_lstm_tuning.csv, tiny_lstm_frames.npz, tiny_lstm_summary.csv, tiny_lstm_tests.csv.
"""
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import online_harness as oh                    # noqa: E402

HL, NT, NS, ND = 4, oh.NT, oh.NS, oh.ND


# ---------------------------------------------------------------- model
def init_lstm(B, bi, seed=20261218):
    g = torch.Generator().manual_seed(seed)
    a = 1 / math.sqrt(HL)
    base = {}
    for d in ("f", "b") if bi else ("f",):
        base["Wx" + d] = (torch.rand(4 * HL, 3, generator=g) * 2 - 1) * a
        base["Wh" + d] = (torch.rand(4 * HL, HL, generator=g) * 2 - 1) * a
        b = torch.zeros(4 * HL); b[HL:2 * HL] = 1.
        base["b" + d] = b
    base["R"] = torch.zeros(NT, HL * (2 if bi else 1)); base["r0"] = torch.zeros(1)
    return {k: v.expand(B, *v.shape).clone() for k, v in base.items()}


def tokens(x):
    B = x.shape[0]
    tok = torch.zeros(B, NT, 3, dtype=x.dtype)
    tok[:, :ND, 2] = x[:, 2 * NS:].flip(1)                     # decisions t-6 .. t-1
    tok[:, ND:, :2] = x[:, :2 * NS].view(B, NS, 2)             # samples y[t-1] .. y[t+6]
    return tok


def _direction(tok, Wx, Wh, b, reverse):
    B = tok.shape[0]
    xg = torch.einsum("bkf,bgf->bkg", tok, Wx) + b[:, None, :]
    h = torch.zeros(B, HL, dtype=tok.dtype); c = torch.zeros(B, HL, dtype=tok.dtype)
    hs = [None] * NT
    for k in (range(NT - 1, -1, -1) if reverse else range(NT)):
        z = xg[:, k] + torch.einsum("bh,bgh->bg", h, Wh)
        i, f, gg, o = z.split(HL, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
        h = torch.sigmoid(o) * torch.tanh(c)
        hs[k] = h
    return torch.stack(hs, 1)


def hidden(p, x, bi):
    tok = tokens(x)
    hs = [_direction(tok, p["Wxf"], p["Whf"], p["bf"], False)]
    if bi:
        hs.append(_direction(tok, p["Wxb"], p["Whb"], p["bb"], True))
    return torch.cat(hs, 2)


def q_lstm(p, x, bi):
    return (p["R"] * hidden(p, x, bi)).sum((1, 2)) + p["r0"][:, 0]


oh.MODELS["LSTM"] = (lambda B: init_lstm(B, False), lambda p, x: q_lstm(p, x, False))
oh.MODELS["BiLSTM"] = (lambda B: init_lstm(B, True), lambda p, x: q_lstm(p, x, True))
LS = ("LSTM", "BiLSTM")


def lstm_unit_check():
    """Largest difference between hidden() and torch.nn.LSTM with the same weights, on random inputs."""
    worst = 0.
    for bi in (False, True):
        p = init_lstm(1, bi)
        x = torch.randn(1, 2 * NS + ND, generator=torch.Generator().manual_seed(1))
        ref = torch.nn.LSTM(3, HL, batch_first=True, bidirectional=bi)
        with torch.no_grad():
            ref.weight_ih_l0.copy_(p["Wxf"][0]); ref.weight_hh_l0.copy_(p["Whf"][0])
            ref.bias_ih_l0.copy_(p["bf"][0]); ref.bias_hh_l0.zero_()
            if bi:
                ref.weight_ih_l0_reverse.copy_(p["Wxb"][0]); ref.weight_hh_l0_reverse.copy_(p["Whb"][0])
                ref.bias_ih_l0_reverse.copy_(p["bb"][0]); ref.bias_hh_l0_reverse.zero_()
            worst = max(worst, float((ref(tokens(x))[0] - hidden(p, x, bi)).abs().max()))
    return worst


def slots(model, T=4, V=4):
    """Slots per symbol by the counting rules of online_harness.slots: multiplies, adds and MACs at one
    slot; tanh, exp and division at T, T and V; backward taken as twice the forward MACs."""
    dirs = 2 if model == "BiLSTM" else 1
    npar = oh.n_params(model)
    fwd = dirs * NT * (4 * HL * 3 + 4 * HL)                     # input projection and gate biases
    fwd += dirs * NT * (4 * HL * HL + 4 * HL)                   # recurrent projection and add
    fwd += dirs * NT * (3 * HL + 3 * HL + HL)                   # sigmoid adds, cell update, output gate
    fwd += NT * HL * dirs + 1                                   # read-out
    special = dirs * NT * (3 * HL * (T + V) + 2 * HL * T)       # three sigmoids (exp, division), two tanh
    return fwd * 3 + special * 2 + 3 * npar + V + 4


# ---------------------------------------------------------------- experiment
HZ, MUS, F = (5, 20, 70), (.0125, .025, .05, .1, .2), oh.F
TUNE, TEST = range(2600, 2800), range(4600, 6600)
CHUNK = 400


def job(args):
    torch.set_num_threads(1)
    model, hz, entries = args
    data = [oh.make_trial(b, hz, c, pair) for b, _ in entries]
    Y = np.stack([d[0] for d in data]); Pm = np.stack([d[1] for d in data])
    q = oh.run(model, Y, Pm, np.array([m for _, m in entries]))
    err = np.stack([(oh.decode(q[i], Pm[i, oh.P - 1], c, sv.fec) != data[i][2]).sum(1) for i in range(len(entries))])
    return model, hz, entries, err.astype(np.uint16)


def _cache_file(m, hz, ent):
    """Each job's frame errors are kept in WORKDIR/tiny_lstm_cache, so a run stopped by a container
    restart resumes where it stopped. A job is deterministic, so a cached result equals a recomputed one."""
    import hashlib
    key = hashlib.sha1(repr((m, hz, [(int(b), float(mu)) for b, mu in ent])).encode()).hexdigest()[:20]
    return CACHE / f"{m}_{hz}_{key}.npy"


def batch(entries_by_key):
    jobs = [(m, hz, e[i:i + CHUNK]) for (m, hz), e in entries_by_key.items() for i in range(0, len(e), CHUNK)]
    out, todo = {}, []
    for m, hz, ent in jobs:
        f = _cache_file(m, hz, ent)
        if f.exists():
            for (b, mu), e in zip(ent, np.load(f)):
                out[m, hz, b, mu] = e
        else:
            todo.append((m, hz, ent))
    print(f"{len(jobs) - len(todo)}/{len(jobs)} jobs from the cache", flush=True)
    with Pool(4) as pool:
        for k, (m, hz, ent, err) in enumerate(pool.imap_unordered(job, todo)):
            np.save(_cache_file(m, hz, ent), err)
            for (b, mu), e in zip(ent, err):
                out[m, hz, b, mu] = e
            print(f"{k + 1}/{len(todo)} jobs", flush=True)
    return out


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    CACHE = work / "tiny_lstm_cache"
    CACHE.mkdir(exist_ok=True)
    os.chdir(work)
    sys.path.insert(0, str(work))
    from factory_link import pair, c          # noqa: E402
    import service as sv                      # noqa: E402

    torch.set_num_threads(4)
    u = lstm_unit_check()
    assert u < 1e-12, f"batched LSTM differs from torch.nn.LSTM by {u}"
    print(f"batched LSTM matches torch.nn.LSTM (largest difference {u:.1e})", flush=True)
    bad = oh.check(work, c, pair, sv.fec, HERE, trials=range(4600, 4610))
    assert bad == 0, f"harness differs from the C++ kernel in {bad} (trial, Doppler, receiver) cases"
    print("harness reproduces C++ DFE22 and NN22 on trials 4600-4609, all Doppler values", flush=True)

    tune = batch({(m, hz): [(b, mu) for b in TUNE for mu in MUS] for m in LS for hz in HZ})
    rows, choice = [], {}
    for m in LS:
        for hz in HZ:
            stats = []
            for mu in MUS:
                e = np.stack([tune[m, hz, b, mu] for b in TUNE])
                stats.append(((e == 0).mean() * 100, e.sum() / (len(TUNE) * F * 200), mu))
            best = sorted(stats, key=lambda s: (-s[0], s[1], s[2]))[0][2]
            choice[m, hz] = best
            rows += [dict(model=m, hz=hz, mu=s[2], correct_pct=s[0], ber=s[1], chosen=s[2] == best) for s in stats]
    pd.DataFrame(rows).to_csv(HERE / "tiny_lstm_tuning.csv", index=False, float_format="%.6g")

    test = batch({(m, hz): [(b, choice[m, hz]) for b in TEST] for m in LS for hz in HZ})
    E = np.zeros((len(TEST), len(HZ), len(LS), F), np.uint16)
    for i, b in enumerate(TEST):
        for h, hz in enumerate(HZ):
            for j, m in enumerate(LS):
                E[i, h, j] = test[m, hz, b, choice[m, hz]]
    np.savez_compressed(HERE / "tiny_lstm_frames.npz", errors=E, trials=np.array(TEST), hz=np.array(HZ),
                        models=np.array(LS), mu=np.array([[choice[m, hz] for m in LS] for hz in HZ]))

    ref = np.load(HERE / "tuned_steps_frames.npz")
    assert list(ref["test_trials"]) == list(TEST)
    names = list(ref["variants"])
    ch = pd.read_csv(HERE / "tuned_steps_choice.csv")
    tfr = np.load(HERE / "tiny_transformer_frames.npz")
    assert list(tfr["trials"]) == list(TEST)
    tfm = [str(m) for m in tfr["models"]]
    R = {}
    for h, hz in enumerate(HZ):
        for r in ("DFE22", "DFE46", "NN22", "NN94"):
            mu = float(ch.query("receiver == @r and hz == @hz").mu.iloc[0])
            R[r, h] = ref["test"][:, h, names.index(f"{r}_mu{mu:g}")]
        for j, m in enumerate(tfm):
            R[m, h] = tfr["errors"][:, h, j]
        for j, m in enumerate(LS):
            R[m, h] = E[:, h, j]
    cost = {m: slots(m) for m in LS}
    cost.update({m: oh.slots(m) for m in tfm})
    cost.update({"DFE22": 75, "DFE46": 147, "NN22": 144, "NN94": 264})
    tf_mu = {(m, hz): float(tfr["mu"][h, j]) for h, hz in enumerate(HZ) for j, m in enumerate(tfm)}
    summ, tests = [], []
    for h, hz in enumerate(HZ):
        for r in ("DFE22", "DFE46", "NN22", "NN94") + tuple(tfm) + LS:
            e = R[r, h]
            summ.append(dict(hz=hz, receiver=r, slots=cost[r], params=oh.n_params(r) if r in oh.MODELS else np.nan,
                             tuned_mu=choice.get((r, hz), tf_mu.get((r, hz), np.nan)),
                             correct_pct=(e == 0).mean() * 100, ber=e.sum() / (len(TEST) * F * 200)))
        comps = [("LSTM", "DFE22", "correct_pp"), ("BiLSTM", "DFE22", "correct_pp"),
                 ("LSTM", "NN94", "correct_pp"), ("BiLSTM", "NN94", "correct_pp"),
                 ("LSTM", "TF_causal", "correct_pp"), ("BiLSTM", "TF_full", "correct_pp"),
                 ("BiLSTM", "LSTM", "correct_pp"), ("LSTM", "DFE22", "ber"), ("BiLSTM", "DFE22", "ber")]
        for ci, (a, b, metric) in enumerate(comps):
            va = (R[a, h] == 0).sum(1) / F * 100 if metric == "correct_pp" else R[a, h].sum(1) / (F * 200)
            vb = (R[b, h] == 0).sum(1) / F * 100 if metric == "correct_pp" else R[b, h].sum(1) / (F * 200)
            x = va - vb
            idx = np.random.default_rng([20261218, h, ci]).integers(0, len(x), (20000, len(x)), dtype=np.int32)
            lo, hi = np.quantile(x[idx].mean(1), [.025, .975])
            tests.append(dict(hz=hz, comparison=f"{a}* - {b}*", metric=metric, estimate=x.mean(), ci95_low=lo,
                              ci95_high=hi, runs_positive=int(sum(x[i:i + 200].mean() > 0 for i in range(0, len(x), 200)))))
    S, T = pd.DataFrame(summ), pd.DataFrame(tests)
    S.to_csv(HERE / "tiny_lstm_summary.csv", index=False, float_format="%.6g")
    T.to_csv(HERE / "tiny_lstm_tests.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(pd.DataFrame(rows).round(5).to_string(index=False))
        print(S.round(5).to_string(index=False))
        print(T.round(5).to_string(index=False))
