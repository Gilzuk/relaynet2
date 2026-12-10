"""Hidden-activation ablation: ReLU vs tanh hidden units, everything else fixed.

POST-THESIS EVIDENCE. Nothing in the thesis of record rests on this file.

The two MLP relays of the thesis use different hidden activations, and the
choice was never ablated:

  * Chapter 5 (canonical QPSK / Rayleigh, zero-forcing front end):
    MinimalGenAIRelay, window 5 -> 24 ReLU -> 1 tanh (169 parameters),
    Xavier-uniform init, PyTorch Adam lr 0.01, batch 32, 100 epochs,
    25,000 BPSK/AWGN samples at 5/10/15 dB.
  * Chapter 6 (unknown ISI, setup S1: ISI hop 1 -> AWGN hop 2, BPSK):
    MLPRelay, window 11 -> 13 tanh -> 1 tanh (170 parameters),
    He init, NumPy Adam lr 3e-3, batch 256, 25 epochs, 120,000 samples.

The only earlier activation experiments (results/activation_comparison/,
results/qam16_activation/, March 2026) varied the OUTPUT activation with ReLU
hidden throughout, at 6,000 bits per point. This script changes the HIDDEN
activation only, under each chapter's own protocol: initialization, optimizer,
data, budget and evaluation are left exactly as that chapter has them.

PAIRED DESIGN. For each training seed, both arms start from identical weights
(the activation module consumes no randomness), see identical training data in
identical order, and are evaluated on identical channel draws and payload bits.
The per-seed ratio BER_relu / BER_tanh therefore isolates the activation.

Run:  python hidden_activation_ablation.py
Writes results/hidden_activation_ablation.json (into the repository).
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from relaynet.channels import ISIChannel, awgn_channel, rayleigh_fading_channel
from relaynet.nodes import Destination, Source
from relaynet.relays import (AmplifyAndForwardRelay, DecodeAndForwardRelay,
                             MinimalGenAIRelay, MLPRelay)
from relaynet.simulation.runner import run_monte_carlo

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "hidden_activation_ablation.json")

SEEDS = [0, 1, 2, 3, 4]
TRAIN_SNRS = [5, 10, 15]

# Chapter 5 arm: canonical channel, published protocol.
SNRS = [0, 4, 8, 12, 16, 20]
N_TRIALS = 20
N_BITS = 20000
N_TRAIN = 25000
EPOCHS = 100

# Chapter 6 arm: ISI (taps [1, 0.7, 0.5], unit energy) -> AWGN, published protocol.
H_ISI = [1.0, 0.7, 0.5]
W = 11
MLP_HIDDEN = 13
ISI_N_TRAIN = 120_000
ISI_EPOCHS = 25
ISI_SNRS = [0, 2, 4, 6, 8, 10, 12, 14]
# Bits per SNR per seed: more where the BER is small, so each cell rests on
# tens of errors per arm rather than a handful.
ISI_BITS = {0: 1_000_000, 2: 1_000_000, 4: 1_000_000, 6: 1_000_000,
            8: 1_000_000, 10: 2_000_000, 12: 10_000_000, 14: 40_000_000}
ISI_BLOCK = 200_000


# ---------------------------------------------------------------- Chapter 5

def canonical_relay(seed, hidden):
    """MinimalGenAIRelay under the canonical protocol, hidden activation swapped."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    relay = MinimalGenAIRelay(window_size=5, hidden_size=24, prefer_gpu=False)
    model = relay._torch_model
    assert model is not None, "canonical MLP must use its PyTorch path"
    assert isinstance(model[1], nn.ReLU), model
    if hidden == "tanh":
        model[1] = nn.Tanh()
    torch.manual_seed(seed)          # fixes batch shuffling
    relay.train(training_snrs=TRAIN_SNRS, num_samples=N_TRAIN, epochs=EPOCHS,
                seed=seed)
    return relay


def canonical_eval(relay):
    np.random.seed(12345)
    _, ber, trials = run_monte_carlo(
        relay, SNRS, num_bits_per_trial=N_BITS, num_trials=N_TRIALS,
        channel_fn=rayleigh_fading_channel, modulation="qpsk", seed_offset=0)
    return np.asarray(ber, float), np.asarray(trials, float)


# ---------------------------------------------------------------- Chapter 6

class ReLUMLPRelay(MLPRelay):
    """Chapter 6 MLPRelay with ReLU hidden units; output, init, Adam unchanged."""

    def fwd(self, X):
        self.h = np.maximum(0.0, X @ self.W1 + self.b1)
        self.o = np.tanh(self.h @ self.W2 + self.b2)
        return self.o.ravel() if self.output_size == 1 else self.o

    def step(self, X, target, lr=3e-3):
        output = self.fwd(X)
        batch_size = X.shape[0]
        do = 2 * (output - target) / batch_size * (1 - output ** 2)
        gW2 = self.h.T @ do[:, None]
        gb2 = do.sum(0, keepdims=True).ravel()
        dh = do[:, None] @ self.W2.T * (self.h > 0)
        gW1 = X.T @ dh
        gb1 = dh.sum(0)
        self.t += 1
        for p, g, m, v in zip(self.params, [gW1, gb1, gW2, gb2], self.m, self.v):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g ** 2
            mh = m / (1 - 0.9 ** self.t)
            vh = v / (1 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
        return np.mean((output - target) ** 2)


def isi_training_data(seed):
    """Windows and targets as e6_sim_ported.train_mlp builds them."""
    rng = np.random.default_rng(1000 + seed)
    chan = ISIChannel(np.array(H_ISI), seed=2000 + seed)
    per = ISI_N_TRAIN // len(TRAIN_SNRS)
    Xs, Ts = [], []
    for snr in TRAIN_SNRS:
        x = 1.0 - 2.0 * rng.integers(0, 2, per)
        y = chan(x, snr)
        yp = np.pad(y, (W // 2, W // 2), mode="constant")
        Xs.append(np.lib.stride_tricks.sliding_window_view(yp, W))
        Ts.append(x)
    return np.vstack(Xs), np.concatenate(Ts)


def isi_relay(seed, hidden):
    X, T = isi_training_data(seed)
    cls = ReLUMLPRelay if hidden == "relu" else MLPRelay
    mlp = cls(input_size=W, hidden_size=MLP_HIDDEN, output_size=1,
              window_size=W, seed=1 + seed)
    mlp.train_on_data(X, T, epochs=ISI_EPOCHS, batch_size=256, lr=3e-3)
    return mlp


def isi_eval(relay):
    """Errors and bits per SNR on S1 (ISI -> AWGN), identical draws per call."""
    errs, bits = [], []
    for snr in ISI_SNRS:
        np.random.seed(777 + snr)                    # hop-2 AWGN (global RNG)
        hop1 = ISIChannel(np.array(H_ISI), seed=3000 + snr)
        src = Source(seed=4000 + snr, modulation="bpsk")
        dst = Destination(modulation="bpsk")
        e = n = 0
        remaining = ISI_BITS[snr]
        while remaining > 0:
            nb = min(ISI_BLOCK, remaining)
            tx_bits, tx_sym = src.transmit(nb)
            out = relay.process(hop1(tx_sym, snr))
            rx = dst.receive(awgn_channel(out, snr))
            e += int(np.count_nonzero(np.asarray(tx_bits) != np.asarray(rx)))
            n += nb
            remaining -= nb
        errs.append(e)
        bits.append(n)
    return errs, bits


# ---------------------------------------------------------------- main

def summarize_pairs(a, b):
    """Per-seed ratio a/b (ReLU over tanh) at each SNR, as median and range."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(b > 0, a / b, np.nan)
    return {"median": np.nanmedian(r, 0).tolist(),
            "min": np.nanmin(r, 0).tolist(),
            "max": np.nanmax(r, 0).tolist()}


def main():
    t0 = time.time()
    res = {"description": __doc__.strip().split("\n\n")[0],
           "post_thesis": True,
           "torch_version": torch.__version__,
           "numpy_version": np.__version__,
           "seeds": SEEDS,
           "canonical": {"snrs_db": SNRS, "trials": N_TRIALS, "bits_per_trial": N_BITS,
                         "train_samples": N_TRAIN, "epochs": EPOCHS,
                         "channel": "QPSK, Rayleigh both hops, zero forcing",
                         "init": "Xavier uniform (both arms)",
                         "optimizer": "PyTorch Adam lr 0.01, batch 32"},
           "isi_s1": {"snrs_db": ISI_SNRS, "bits_per_seed": [ISI_BITS[s] for s in ISI_SNRS],
                      "taps": H_ISI, "window": W, "hidden": MLP_HIDDEN,
                      "train_samples": ISI_N_TRAIN, "epochs": ISI_EPOCHS,
                      "channel": "BPSK, unknown ISI hop 1 -> AWGN hop 2",
                      "init": "He normal (both arms)",
                      "optimizer": "NumPy Adam lr 3e-3, batch 256"}}

    print("Chapter 5 arm: canonical QPSK/Rayleigh")
    af, _ = canonical_eval(AmplifyAndForwardRelay())
    df, _ = canonical_eval(DecodeAndForwardRelay())
    res["canonical"]["AF"] = af.tolist()
    res["canonical"]["DF"] = df.tolist()
    for hidden in ("relu", "tanh"):
        per_seed = []
        for s in SEEDS:
            ts = time.time()
            ber, _ = canonical_eval(canonical_relay(s, hidden))
            per_seed.append(ber.tolist())
            print(f"  {hidden:4s} seed {s}: " + " ".join(f"{b:.4g}" for b in ber)
                  + f"   ({time.time() - ts:.0f}s)", flush=True)
        res["canonical"][hidden] = {"per_seed_ber": per_seed,
                                    "mean_ber": np.mean(per_seed, 0).tolist()}
    res["canonical"]["ratio_relu_over_tanh"] = summarize_pairs(
        res["canonical"]["relu"]["per_seed_ber"], res["canonical"]["tanh"]["per_seed_ber"])
    print("  DF: " + " ".join(f"{b:.4g}" for b in df))
    _write(res)

    print("Chapter 6 arm: ISI -> AWGN (S1)")
    for name, relay in (("AF", AmplifyAndForwardRelay(target_power=1.0)),
                        ("DF", DecodeAndForwardRelay(target_power=1.0))):
        e, n = isi_eval(relay)
        res["isi_s1"][name] = {"errors": e, "bits": n}
    for hidden in ("tanh", "relu"):
        errs = []
        for s in SEEDS:
            ts = time.time()
            e, n = isi_eval(isi_relay(s, hidden))
            errs.append(e)
            print(f"  {hidden:4s} seed {s}: errors " + " ".join(map(str, e))
                  + f"   ({time.time() - ts:.0f}s)", flush=True)
        bits = [ISI_BITS[s] for s in ISI_SNRS]
        res["isi_s1"][hidden] = {
            "per_seed_errors": errs,
            "pooled_ber": (np.sum(errs, 0) / (len(SEEDS) * np.array(bits))).tolist(),
            "total_errors": np.sum(errs, 0).tolist()}
        _write(res)
    res["isi_s1"]["ratio_relu_over_tanh"] = summarize_pairs(
        res["isi_s1"]["relu"]["per_seed_errors"], res["isi_s1"]["tanh"]["per_seed_errors"])
    res["runtime_s"] = round(time.time() - t0)
    res["complete"] = True
    _write(res)
    print(f"done in {res['runtime_s']}s -> {OUT}")


def _write(res):
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
