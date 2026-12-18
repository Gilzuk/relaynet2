"""Batched online receivers in PyTorch, for models the C++ kernel does not have.

Every receiver here follows the rule of implementation.cpp exactly, for any differentiable model
q = f(theta, x):
  at each symbol t: build the input from received samples and past decisions (pilots where known),
  output the score q and the decision sign(q), then update
      theta += step * (target - q) * grad_theta q / (0.01 + |grad_theta q|^2)
  with target = pilot and step = 0.5 on pilots, target = decision and step = mu afterwards.
For the linear DFE this is the kernel's NLMS (norm = E = 0.01 + |x|^2); for NN2 it is the kernel's
update (norm = 0.01 + sum_j g_j^2 (E - 0.01) + a_j^2 = 0.01 + |grad q|^2). check() confirms both
against the committed C++ frames.

Inputs follow the 22-input layout (dfe_inputs.py S8D6): x[2i], x[2i+1] = Re, Im of y[t+i-1] for
i = 0..7, and x[16+i] = the decision (or pilot) at t-i-1 for i = 0..5.
Many (trial, mu) pairs run as one batch; each has its own parameters.
"""
import math
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
P, F, PAD = 4096, 38, 16
T_END = P + 404 * F                            # symbols after the payload do not affect any frame
NS, ND, PRE = 8, 6, 1
PHI = 1.61803398875


# ---------------------------------------------------------------- models
def init_dfe(B):
    return {"W": torch.zeros(B, 2 * NS + ND)}


def q_dfe(p, x):
    return (p["W"] * x).sum(1)


def init_nn2(B):
    D = 2 * NS + ND
    W = torch.tensor([[.01 * math.sin((j + 1) * (i + 1) * PHI) for i in range(D)] for j in range(2)])
    return {"W": W.expand(B, 2, D).clone(), "v": torch.full((B, 2), .5)}


def q_nn2(p, x):
    a = torch.tanh(torch.einsum("bji,bi->bj", p["W"], x))
    return (a * p["v"]).sum(1)


# Smallest transformer encoder: 14 tokens (6 past decisions oldest first, then the 8 samples
# y[t-1..t+6]), raw token features [Re, Im, decision], d_model 4, 2 heads of size 2, one layer,
# feed-forward width 8 with ReLU, fixed sinusoidal positions, pre-norm LayerNorm, linear read-out
# over all 14 token outputs. Optional causal mask in time order.
DM, NH, DFF, NT = 4, 2, 8, NS + ND


def _sinusoid(n, d):
    pe = np.zeros((n, d)); pos = np.arange(n)[:, None]
    div = np.exp(np.arange(0, d, 2) * (-np.log(10000.0) / d))
    pe[:, 0::2] = np.sin(pos * div); pe[:, 1::2] = np.cos(pos * div)
    return torch.tensor(pe)


PE = _sinusoid(NT, DM)
CAUSAL = torch.triu(torch.full((NT, NT), float("-inf")), 1)


def init_tf(B, seed=20261225):
    g = torch.Generator().manual_seed(seed)

    def xavier(o, i):
        a = math.sqrt(6 / (o + i))
        return (torch.rand(o, i, generator=g) * 2 - 1) * a

    base = {"U": xavier(DM, 3), "g1": torch.ones(DM), "b1": torch.zeros(DM),
            "Wq": xavier(DM, DM), "Wk": xavier(DM, DM), "Wv": xavier(DM, DM), "Wo": xavier(DM, DM),
            "bq": torch.zeros(DM), "bk": torch.zeros(DM), "bv": torch.zeros(DM), "bo": torch.zeros(DM),
            "g2": torch.ones(DM), "b2": torch.zeros(DM), "W1": xavier(DFF, DM), "c1": torch.zeros(DFF),
            "W2": xavier(DM, DFF), "c2": torch.zeros(DM), "R": torch.zeros(NT, DM), "r0": torch.zeros(1)}
    return {k: v.expand(B, *v.shape).clone() for k, v in base.items()}


def _ln(h, g, b):
    m = h.mean(-1, keepdim=True); s = ((h - m) ** 2).mean(-1, keepdim=True)
    return (h - m) / torch.sqrt(s + 1e-5) * g[:, None, :] + b[:, None, :]


def q_tf(p, x, causal):
    B = x.shape[0]
    tok = torch.zeros(B, NT, 3, dtype=x.dtype)
    tok[:, :ND, 2] = x[:, 2 * NS:].flip(1)                     # decisions t-6 .. t-1
    tok[:, ND:, :2] = x[:, :2 * NS].view(B, NS, 2)             # samples y[t-1] .. y[t+6]
    h = torch.einsum("bkf,bdf->bkd", tok, p["U"]) + PE
    z = _ln(h, p["g1"], p["b1"])

    def proj(W, b):
        return (torch.einsum("bkd,bed->bke", z, W) + b[:, None, :]).view(B, NT, NH, DM // NH).transpose(1, 2)

    Q, K, V = proj(p["Wq"], p["bq"]), proj(p["Wk"], p["bk"]), proj(p["Wv"], p["bv"])
    s = Q @ K.transpose(-1, -2) / math.sqrt(DM // NH)
    if causal:
        s = s + CAUSAL
    o = (torch.softmax(s, -1) @ V).transpose(1, 2).reshape(B, NT, DM)
    h = h + torch.einsum("bkd,bed->bke", o, p["Wo"]) + p["bo"][:, None, :]
    z = _ln(h, p["g2"], p["b2"])
    f = torch.relu(torch.einsum("bkd,bed->bke", z, p["W1"]) + p["c1"][:, None, :])
    h = h + torch.einsum("bkf,bdf->bkd", f, p["W2"]) + p["c2"][:, None, :]
    return (p["R"] * h).sum((1, 2)) + p["r0"][:, 0]


MODELS = {"DFE22": (init_dfe, q_dfe), "NN22": (init_nn2, q_nn2),
          "TF_causal": (init_tf, lambda p, x: q_tf(p, x, True)),
          "TF_full": (init_tf, lambda p, x: q_tf(p, x, False))}


def n_params(model):
    return sum(v[0].numel() for v in MODELS[model][0](1).values())


# ---------------------------------------------------------------- receiver loop
def run(model, y, pilots, mu):
    """y: (B, n) complex, pilots: (B, n) with zeros after P, mu: (B,). Returns soft scores (B, T_END)."""
    init, qf = MODELS[model]
    B, n = y.shape
    yr = torch.zeros(B, n + 2 * PAD); yi = torch.zeros(B, n + 2 * PAD)
    yr[:, PAD:PAD + n] = torch.as_tensor(y.real); yi[:, PAD:PAD + n] = torch.as_tensor(y.imag)
    fb = torch.zeros(B, n + PAD)
    fb[:, PAD:PAD + n] = torch.as_tensor(pilots)
    mu = torch.as_tensor(mu)
    params = init(B)
    q_out = torch.empty(B, T_END)
    for t in range(T_END):
        a = PAD + t - PRE
        x = torch.empty(B, 2 * NS + ND)
        x[:, 0:2 * NS:2] = yr[:, a:a + NS]; x[:, 1:2 * NS:2] = yi[:, a:a + NS]
        x[:, 2 * NS:] = fb[:, PAD + t - ND:PAD + t].flip(1)    # t-1, t-2, ..., t-6
        for v in params.values():
            v.requires_grad_(True)
        q = qf(params, x)
        grads = torch.autograd.grad(q.sum(), list(params.values()))
        with torch.no_grad():
            q = q.detach(); q_out[:, t] = q
            d = torch.where(q >= 0, 1., -1.)
            if t < P:
                target, step = fb[:, PAD + t], .5
            else:
                fb[:, PAD + t] = d
                target, step = d, mu
            norm = .01 + sum((g ** 2).flatten(1).sum(1) for g in grads)
            c = step * (target - q) / norm
            params = {k: (v.detach() + c.view(-1, *[1] * (v.dim() - 1)) * g)
                      for (k, v), g in zip(params.items(), grads)}
    return q_out.numpy()


def decode(q, p0, c, fec):
    """service.rx with w=None, from the soft output of one trial."""
    q = q.copy(); q[P - 1] = p0
    z = (q[P:P + 404 * F] * q[P - 1:P - 1 + 404 * F]).reshape(F, 404)
    z = np.ascontiguousarray(z[:, c.inv]); o = np.empty((F, 200))
    fec(F, z, o)
    return o


# ---------------------------------------------------------------- slot count per symbol (sim_timing model)
def slots(model, T=4, V=4):
    """Multiplies, adds, compares and MACs per symbol for forward, backward and update; tanh, exp, sqrt
    and division at T, T, V and V slots. Approximate for the transformer (backward = 2 x forward MACs)."""
    npar = n_params(model)
    if model == "DFE22":
        return 3 * 22 + 9
    if model == "NN22":
        return 5 * 22 + 22 + V + 2 * T
    fwd = NT * 3 * DM + NT * DM                                  # embedding and positions
    fwd += 2 * (NT * DM * 4)                                    # two layer norms (mean, var, scale, shift)
    fwd += 3 * NT * DM * DM + 3 * NT * DM                       # Q, K, V
    fwd += NH * NT * NT * (DM // NH) + NH * NT * NT             # scores and scaling
    fwd += NH * NT * NT * 2                                     # softmax: subtract max, sum
    fwd += NH * NT * NT * (DM // NH)                            # weighted values
    fwd += NT * DM * DM + NT * DM + NT * DM                     # output projection and residual
    fwd += NT * DFF * DM + NT * DFF * 2 + NT * DM * DFF + NT * DM * 2   # feed-forward, ReLU, residual
    fwd += NT * DM + 1                                          # read-out
    special = NH * NT * NT * T + NH * NT * V + 2 * NT * 2 * V     # exp, softmax division, LN sqrt+div
    return fwd * 3 + special * 2 + 3 * npar + V + 4              # backward ~2x forward; norm, update


def check(work, c, pair, fec, here, trials=range(4600, 4610)):
    """Harness DFE22 and NN22 at mu 0.05 against the C++ frames of tuned_steps_frames.npz (test set)."""
    ref = np.load(Path(here) / "tuned_steps_frames.npz")
    names = list(ref["variants"]); t0 = int(ref["test_trials"][0])
    bad = 0
    for h, hz in enumerate((5, 20, 70)):
        ys, ps, infos = [], [], []
        for b in trials:
            y, p, info = make_trial(b, hz, c, pair)
            ys.append(y); ps.append(p); infos.append(info)
        Y, Pm = np.stack(ys), np.stack(ps)
        for m, nm in (("DFE22", "DFE22_mu0.05"), ("NN22", "NN22_mu0.05")):
            q = run(m, Y, Pm, np.full(len(trials), .05))
            for i, b in enumerate(trials):
                e = (decode(q[i], Pm[i, P - 1], c, fec) != infos[i]).sum(1)
                bad += int(not np.array_equal(e, ref["test"][b - t0, h, names.index(nm)]))
    return bad


def make_trial(b, hz, c, pair, snr=14):
    g = np.random.default_rng([732414, b])
    x = g.choice([-1., 1.], 20000)
    noise = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    pil = x[:P]; fill = x[P + 404 * F:]; t = c.source(info, pil, fill)
    p = np.r_[t[:P], np.zeros(len(t) - P)]
    y = c.forward(t, pair(b, 120, 60, hz)[0], noise * 10 ** (-snr / 20))
    return y, p, info
