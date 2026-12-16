"""Checks requested by the external review of the IEEE paper (2026-12-16).

Protocol fixed and committed BEFORE any new detector is scored and before any Part S block is drawn.
Nothing in this file is tuned on the blocks it scores.

Part R: the 1000 validation blocks of validate_damped_dfe.py
    Seeds 7,000,000-7,000,999, 10 dB per hop, the same second-hop noise and fading draws and the same
    scored slice [205:-5]. Those blocks were used only to test the damped DFE (0.3, 0.2), which was frozen
    before they were drawn. No coefficient below is chosen on them. New measurements:
    * relay BER: hop-1 decision errors of every hard-forwarding detector, and an ideal relay that forwards
      the true bit (the second-hop-only reference). The relay forwards x_hat in {-1,+1} over a coherent
      Rayleigh BPSK hop, so in expectation P_E2E = P_2 + (1 - 2 P_2) P_R; both sides are reported.
    * analytic DFE: the conditional equal-prior ML threshold given two past decisions, for the midpoint
      taps (1, .5, .35)/norm and the known Rapp saturation A = 1.2, after the same 20-sample blind phase
      estimate. For three taps and binary symbols the threshold is exactly c1*s1 + c2*s2 (it is odd in the
      past symbols), so this is a linear DFE whose two feedback coefficients come from a formula, not data.
    * first-order DFE: c_l = g_A'(h0) h_l, the slope of the amplifier at the current-symbol amplitude.
    * PC-MLP: a phase-compensated MLP fed the same 11 coherent samples as the LS DFE, after the same blind
      phase estimate; 11 -> 14 -> 1, tanh, no biases (168 parameters), so the map is odd and the pi
      ambiguity of the phase estimate is removed by differential decoding exactly as for the DFE. Trained
      like the LS DFE: family data of RelayNet_Composite_DFE.train (same RNG stream), true training phases,
      target the encoded symbol s.
    * PC-MLP + feedback: the same 11 samples and its two past symbol decisions, 13 -> 12 -> 1, no biases
      (168 parameters). True past symbols during training, its own past decisions at test (as the DFE).
    * oracles, privileged: exact taps, phase, A and noise variance of each block. Oracle linear DFE (exact
      taps and phase, ignores the amplifier); oracle nonlinear DFE (exact, true phase); oracle nonlinear DFE
      with the 20-sample blind phase; oracle MLSE (Viterbi, 4 states, full-block traceback); oracle bit-MAP
      BCJR on the differential information bit. The two trellis detectors and the nonlinear DFE are taken
      from supplementary/hybrid_dfe_study/full_knowledge.py (branch chatgpt/hybrid-dfe, byte-verified there)
      and adapted only to this generator, which also returns the taps.
    Self-check before scoring: the damped, nominal and no-feedback DFEs must reproduce the committed
    per-block errors of validation_damped_dfe_composite.csv exactly, the retrained LS DFE exactly, and the
    retrained MLP-IQ within 2 errors per block (as in validate_damped_dfe.py).

Part S: saturation at fixed effective SNR (new blocks)
    A in {0.45, 0.7, 1.2, 2.4, inf}, three taps, tap uncertainty 1 (RelayNet_DFE_Robustness family). The
    hop-1 noise is set so that E|g_A(v)|^2 / sigma^2 = 10 dB for every A, i.e. nominal SNR = 10 - 10 log10 P_A
    with P_A computed once from 400 x 5000 family samples (seed 9,999,000). Hop 2 stays at 10 dB.
    200 new blocks per A, seeds 9,300,000-9,300,199. Detectors: damped DFE (0.3, 0.2), midpoint DFE,
    nonlinear DFE told A (RelayNet_DFE_Nonlinear_Control.decide, midpoint taps), frozen MLP (the three base
    models of RelayNet_DFE_Robustness, seeds 101/202/303, trained at nominal 5/10/15 dB for A = 1.2) and an
    MLP retrained for each A at EFFECTIVE training SNRs 5/10/15 dB, seeds 101/202/303 (three per A).

Pre-specified directional tests, paired over blocks (seed-averaged within a block); one-sided paired t
p-values with Holm-Bonferroni correction over T1-T9; two-sided 95% Student-t intervals reported:
    T1  relay BER: damped DFE - MLP-IQ hard < 0
    T2  analytic DFE - MLP-IQ hard < 0                         (destination BER)
    T3  PC-MLP - LS DFE (blind phase) > 0                      (the DFE stays lower with matched phase)
    T4  PC-MLP + feedback - LS DFE > 0
    T5  oracle linear DFE - MLP-IQ hard > 0                    (exact CSI, wrong model)
    T6  Part S, A = 0.45: retrained MLP - damped DFE < 0      (the fixed-nominal-SNR finding)
    T7  Part S, A = 0.7 : retrained MLP - damped DFE < 0
    T8  Part S, A = 0.45: nonlinear DFE - retrained MLP < 0
    T9  Part S, A = 0.7 : nonlinear DFE - retrained MLP < 0
Reported without a directional hypothesis: analytic - damped, first-order - damped, PC-MLP - MLP-IQ,
oracle gaps, the remaining Part S rows, and the implied relay BER (P_E2E - P_2)/(1 - 2 P_2).

Run:
    python review_checks.py --selfcheck    # Part R self-check only
    python review_checks.py                # self-check, then Parts R and S
Writes review_checks_part_r.csv, review_checks_part_s.csv, review_checks_summary.{json,md}.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numba import njit
from scipy.signal import lfilter
from scipy.stats import t as student_t
from torch import nn

import RelayNet_Composite_DFE as m
import RelayNet_DFE_Robustness as r
import RelayNet_DFE_Nonlinear_Control as nl
import validate_damped_dfe as v

O = Path(__file__).resolve().parent
FRESH_A, B_A = v.FRESH_A, v.B_A            # 7,000,000 and 1000
FRESH_S, B_S = 9_300_000, 200
PA_SEED = 9_999_000
SAT = [0.45, 0.7, 1.2, 2.4, float('inf')]
MID = np.array([1., .5, .35]) / np.linalg.norm([1., .5, .35])
A0 = 1.2
SL = slice(205, -5)


# ---------------------------------------------------------------- analytic threshold
def rapp(x, A):
    return x if math.isinf(A) else x / np.sqrt(1 + (x / A) ** 2)


def analytic_coeffs(h, A):
    """Exact conditional ML threshold tau(s1, s2) = [g(v + h0) + g(v - h0)] / 2, v = h1 s1 + h2 s2.
    tau is odd in (s1, s2), so on {-1, +1}^2 it equals c1 s1 + c2 s2 exactly."""
    def tau(s1, s2):
        vv = h[1] * s1 + h[2] * s2
        return .5 * (rapp(vv + h[0], A) + rapp(vv - h[0], A))
    return np.array([.5 * (tau(1, 1) + tau(1, -1)), .5 * (tau(1, 1) - tau(1, -1))])


def first_order_coeffs(h, A):
    slope = 1. if math.isinf(A) else (1 + (h[0] / A) ** 2) ** -1.5
    return slope * np.asarray(h[1:])


@njit(cache=True)
def thr_dfe(z, c):
    """Slice z_k against c1 s_{k-1} + c2 s_{k-2}; zero prehistory; returns the differential bits."""
    s = np.ones(len(z)); x = np.ones(len(z))
    for k in range(len(z)):
        t = 0.
        for j in range(min(k, len(c))):
            t += c[j] * s[k - j - 1]
        s[k] = 1. if z[k] >= t else -1.
        x[k] = s[k] * (s[k - 1] if k else 1.)
    return x


# ---------------------------------------------------------------- oracles (from full_knowledge.py)
@njit(cache=True)
def oracle_dfe(z, h, A):
    s = np.ones(len(z)); x = s.copy()
    for k in range(len(z)):
        vv = 0.
        for j in range(1, min(len(h), k + 1)):
            vv += h[j] * s[k - j]
        lo = vv - h[0]; hi = vv + h[0]
        if np.isfinite(A):
            lo /= np.sqrt(1 + (lo / A) ** 2); hi /= np.sqrt(1 + (hi / A) ** 2)
        s[k] = 1. if z[k] >= (lo + hi) / 2 else -1.
        x[k] = s[k] * (s[k - 1] if k else 1.)
    return x


@njit(cache=True)
def oracle_sequence(z, h, A, var):
    L = len(h); S = 1 << (L - 1); n = len(z)
    means = np.empty((L, S, 2)); nxt = np.empty((S, 2), np.int64); bits = np.empty((S, 2))
    for p in range(S):
        for b in range(2):
            nxt[p, b] = ((p << 1) | b) & (S - 1); bits[p, b] = (2 * b - 1) * (2 * (p & 1) - 1)
            for k in range(L):
                vv = h[0] * (2 * b - 1)
                for j in range(1, min(k + 1, L)):
                    vv += h[j] * (2 * ((p >> (j - 1)) & 1) - 1)
                means[k, p, b] = vv / np.sqrt(1 + (vv / A) ** 2) if np.isfinite(A) else vv
    cost = np.full(S, np.inf); cost[S - 1] = 0.
    alpha = np.zeros((n + 1, S)); alpha[0, S - 1] = 1.
    prev = np.empty((n, S), np.int16); metrics = np.empty((n, S, 2))
    for k in range(n):
        nc = np.full(S, np.inf); kk = min(k, L - 1); minm = np.inf
        for p in range(S):
            for b in range(2):
                q = nxt[p, b]; e = (z[k] - means[kk, p, b]) ** 2; metrics[k, p, b] = e
                minm = min(minm, e); c = cost[p] + e
                if c < nc[q]:
                    nc[q] = c; prev[k, q] = p
        cost = nc - np.min(nc)
        for p in range(S):
            for b in range(2):
                q = nxt[p, b]; w = np.exp(-(metrics[k, p, b] - minm) / (2 * var))
                metrics[k, p, b] = w; alpha[k + 1, q] += alpha[k, p] * w
        alpha[k + 1] /= np.sum(alpha[k + 1])
    ml = np.empty(n); state = np.argmin(cost)
    for k in range(n - 1, -1, -1):
        p = prev[k, state]; ml[k] = bits[p, state & 1]; state = p
    beta = np.ones(S); mp = np.empty(n)
    for k in range(n - 1, -1, -1):
        nb = np.zeros(S); plus = 0.; minus = 0.
        for p in range(S):
            for b in range(2):
                q = nxt[p, b]; w = metrics[k, p, b] * beta[q]; nb[p] += w; vv = alpha[k, p] * w
                if bits[p, b] > 0:
                    plus += vv
                else:
                    minus += vv
        mp[k] = 1. if plus >= minus else -1.
        beta = nb / np.sum(nb)
    return ml, mp


# ---------------------------------------------------------------- phase-compensated MLPs
def pc_net(n_in, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden, bias=False), nn.Tanh(),
                         nn.Linear(hidden, 1, bias=False), nn.Tanh())


def train_pc(seed):
    """Family data drawn exactly as RelayNet_Composite_DFE.train draws it (same RNG stream)."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed); C = []; S = []; F = []
    for snr, total in zip([5, 10, 15], [53334, 53333, 53333]):
        for j in range(4):
            x, s, y, ph = m.data(rng, total // 4 + int(j < total % 4), snr)
            C.append(m.coh(y, ph)); S.append(s); F.append(m.fb(s))
    c, s, f = np.concatenate(C), np.concatenate(S), np.concatenate(F)
    out = {}
    for name, X, hid, off in [('PC-MLP', c, 14, 2000), ('PC-MLP + feedback', np.c_[c, f], 12, 3000)]:
        torch.manual_seed(seed + off); net = pc_net(X.shape[1], hid)
        opt = torch.optim.Adam(net.parameters(), lr=.003)
        V = torch.tensor(X, dtype=torch.float32); T = torch.tensor(s, dtype=torch.float32).view(-1, 1)
        for ep in range(30):
            for j in torch.randperm(len(T)).split(1024):
                loss = (net(V[j]) - T[j]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
        out[name] = [p.detach().numpy().astype(np.float64) for p in net.eval().parameters()]
    return out


@njit(cache=True)
def pc_feedback(c, W1, W2):
    """Recursive PC-MLP: inputs c_k (11) and its own two past decisions; start as RelayNet_Composite_DFE.decide."""
    n = c.shape[0]; s = np.ones(n); h = np.empty(W1.shape[0])
    for k in range(5, n):
        for i in range(W1.shape[0]):
            a = W1[i, 11] * s[k - 1] + W1[i, 12] * s[k - 2]
            for j in range(11):
                a += W1[i, j] * c[k, j]
            h[i] = np.tanh(a)
        o = 0.
        for i in range(W1.shape[0]):
            o += W2[0, i] * h[i]
        s[k] = 1. if o >= 0 else -1.
    return s


def pc_plain(c, W1, W2):
    return np.tanh(np.tanh(c @ W1.T) @ W2.T).ravel()


# ---------------------------------------------------------------- Part R
def data_with_taps(rng, n, snr):
    """RelayNet_Composite_DFE.data, also returning the taps (same RNG calls)."""
    x = rng.choice([-1., 1.], n); s = np.cumprod(x)
    h = np.array([1., rng.uniform(.3, .7), rng.uniform(.2, .5)]); h /= np.linalg.norm(h)
    u = lfilter(h, [1.], s); a = u / np.sqrt(1 + (u / 1.2) ** 2); ph = rng.uniform(0, 2 * np.pi)
    sig = np.sqrt(.5 * 10 ** (-snr / 10))
    y = a * np.exp(1j * ph) + sig * (rng.normal(size=n) + 1j * rng.normal(size=n))
    return x, s, y, ph, h


def part_r_block(b, models, pcs, full=True):
    seed = FRESH_A + b
    rng = np.random.default_rng(seed); x, s, y, ph, h = data_with_taps(rng, m.N, 10)
    rng2 = np.random.default_rng(seed); xx, ss, yy, pp = m.data(rng2, m.N, 10)
    assert np.array_equal(x, xx) and np.array_equal(y, yy) and ph == pp
    assert rng.bit_generator.state == rng2.bit_generator.state
    noise = rng.normal(0, np.sqrt(.05), m.N); fade = np.sqrt(rng.exponential(1., m.N)); rows = []

    def add(method, u, seed=0, hard=True):
        u = u / np.sqrt(np.mean(u * u)); out = np.where(u + noise / fade >= 0, 1., -1.)
        rows.append(dict(block=b, method=method, seed=seed, errors=int(np.count_nonzero(out[SL] != x[SL])),
                         relay_errors=int(np.count_nonzero(np.sign(u[SL]) != x[SL])) if hard else -1,
                         bits=len(x[SL])))

    phb = .5 * np.angle(np.sum(y[:20] ** 2)); c = m.coh(y, phb)
    add('Damped DFE (0.3, 0.2)', v.fixed_dfe(c, *v.DAMPED))
    add('Nominal DFE (0.5, 0.35)', v.fixed_dfe(c, *v.NOMINAL))
    add('No feedback', v.fixed_dfe(c, 0., 0.))
    a = torch.tensor(m.raw(y), dtype=torch.float32)
    for sd, mod in models.items():
        with torch.no_grad():
            u = mod['MLP-IQ'](a).numpy().ravel()
        add('MLP-IQ soft', u, sd, hard=False); add('MLP-IQ hard', np.where(u >= 0, 1., -1.), sd)
        sh = m.decide(c, mod['Coherent-DFE-LS'], 1., 1., 5, 2)
        add('Blind warm DFE (20 samples)', sh * np.r_[1., sh[:-1]], sd)
    if not full:
        return rows
    add('Ideal relay', x.copy())
    zb = (y * np.exp(-1j * phb)).real; zt = (y * np.exp(-1j * ph)).real
    add('Analytic DFE', thr_dfe(zb, analytic_coeffs(MID, A0)))
    add('First-order DFE', thr_dfe(zb, first_order_coeffs(MID, A0)))
    for sd, p in pcs.items():
        sp = np.sign(pc_plain(c, *p['PC-MLP'])); sp[sp == 0] = 1.
        add('PC-MLP', sp * np.r_[1., sp[:-1]], sd)
        sf = pc_feedback(c, *p['PC-MLP + feedback'])
        add('PC-MLP + feedback', sf * np.r_[1., sf[:-1]], sd)
    add('Oracle linear DFE', oracle_dfe(zt, h, np.inf))
    add('Oracle nonlinear DFE', oracle_dfe(zt, h, A0))
    add('Oracle nonlinear DFE, blind phase', oracle_dfe(zb, h, A0))
    ml, mp = oracle_sequence(zt, h, A0, .5 * 10 ** (-10 / 10))
    add('Oracle MLSE', ml); add('Oracle bit-MAP BCJR', mp)
    return rows


def part_r_chunk(args):
    lo, hi, models, pcs = args
    torch.set_num_threads(1); out = []
    for b in range(lo, hi):
        out += part_r_block(b, models, pcs)
    return out


def train_all_r(seed):
    torch.set_num_threads(1)
    mod = m.train(seed); mod.pop('MLP-differential', None)
    return seed, mod, train_pc(seed)


def selfcheck_r(models):
    ref = pd.read_csv(O / 'validation_damped_dfe_composite.csv')
    rows = []
    for b in range(40):
        rows += part_r_block(b, models, {}, full=False)
    mine = pd.DataFrame(rows); rep = {}
    for name in ['Damped DFE (0.3, 0.2)', 'Nominal DFE (0.5, 0.35)', 'No feedback',
                 'Blind warm DFE (20 samples)', 'MLP-IQ hard', 'MLP-IQ soft']:
        a = mine[mine.method == name].set_index(['seed', 'block']).errors
        bb = ref[ref.method == name].set_index(['seed', 'block']).errors.reindex(a.index)
        d = (a - bb).abs()
        if d.isna().any():
            sys.exit(f'SELF-CHECK FAILED: {name} rows missing')
        if not name.startswith('MLP') and d.max() != 0:
            sys.exit(f'SELF-CHECK FAILED: {name} does not reproduce exactly')
        if d.max() > v.MLP_TOL:
            sys.exit(f'SELF-CHECK FAILED: {name} differs by {d.max()} errors')
        rep[name] = 'exact' if d.max() == 0 else f'{int((d > 0).sum())} rows differ, max {int(d.max())}'
        print(f'  {name:32s} {rep[name]}', flush=True)
    return rep


# ---------------------------------------------------------------- Part S
def family_power(A):
    rng = np.random.default_rng(PA_SEED); acc = []
    for _ in range(400):
        x, y, p = r.data(rng, 5000, 100., (A, 3, 1.)); acc.append(p)
    return float(np.mean(acc))


def train_eff(cfg, seed, offset):
    """RelayNet_DFE_Robustness.train with every training SNR raised by `offset` dB (effective 5/10/15)."""
    torch.set_num_threads(1); rng = np.random.default_rng(seed); torch.manual_seed(seed + 1000); X = []; Y = []
    for snr, total in zip([5, 10, 15], [53334, 53333, 53333]):
        for j in range(4):
            x, y, _ = r.data(rng, total // 4 + int(j < total % 4), snr + offset, cfg); X.append(m.raw(y)); Y.append(x)
    V = torch.tensor(np.concatenate(X), dtype=torch.float32); T = torch.tensor(np.concatenate(Y), dtype=torch.float32).view(-1, 1)
    net = r.netnew(); opt = torch.optim.Adam(net.parameters(), lr=.003)
    for ep in range(30):
        for j in torch.randperm(len(T)).split(1024):
            loss = (net(V[j]) - T[j]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def part_s_group(A):
    torch.set_num_threads(1)
    pa = family_power(A); off = -10 * math.log10(pa); snr1 = 10 + off; cfg = (A, 3, 1.)
    frozen = [r.train(r.BASE, sd) for sd in r.SEEDS]
    retrained = [train_eff(cfg, sd, off) for sd in r.SEEDS]
    rows = []
    for b in range(B_S):
        rng = np.random.default_rng(FRESH_S + b); x, y, p = r.data(rng, r.N, snr1, cfg)
        noise = rng.normal(0, np.sqrt(.5 * 10 ** (-10 / 10)), r.N); fade = np.sqrt(rng.exponential(1., r.N))
        sl = slice(30, -5); ph = .5 * np.angle(np.sum(y[:20] ** 2)); z = (y * np.exp(-1j * ph)).real

        def add(name, u, seed=0):
            u = u / np.sqrt(np.mean(u ** 2)); out = np.where(u + noise / fade >= 0, 1., -1.)
            rows.append(dict(saturation=A, family_power=pa, hop1_nominal_snr=snr1, block=b, method=name, seed=seed,
                             errors=int(np.count_nonzero(out[sl] != x[sl])), bits=len(x[sl]), hop1_power=p))

        for name, bb in [('DFE midpoint', r.MEAN[:2]), ('DFE damped', r.LOW[:2])]:
            h0 = 1 / np.sqrt(1 + np.dot(bb, bb)); add(name, r.dfe(z / h0, bb))
        add('Nonlinear DFE midpoint', nl.decide(z, r.MEAN[:2], A))
        vv = torch.tensor(m.raw(y), dtype=torch.float32)
        for sd, net in zip(r.SEEDS, frozen):
            with torch.no_grad():
                u = net(vv).numpy().ravel()
            add('MLP frozen hard', np.where(u >= 0, 1., -1.), sd)
        for sd, net in zip(r.SEEDS, retrained):
            with torch.no_grad():
                u = net(vv).numpy().ravel()
            add('MLP retrained hard', np.where(u >= 0, 1., -1.), sd)
    print('part S done', A, flush=True)
    return rows


# ---------------------------------------------------------------- statistics
def bm(df, method):
    g = df[df.method == method]
    return (g.errors / g.bits).groupby(g.block).mean()


def bm_relay(df, method):
    g = df[df.method == method]
    return (g.relay_errors / g.bits).groupby(g.block).mean()


def summary_ci(x):
    x = np.asarray(x, float); n = len(x); h = student_t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return dict(mean=float(x.mean()), low=float(x.mean() - h), high=float(x.mean() + h), n=n)


def paired_test(d, direction):
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n); tt = d.mean() / se
    p = student_t.cdf(tt, n - 1) if direction == '<' else student_t.sf(tt, n - 1)
    out = summary_ci(d); out.update(p_one_sided=float(p), direction=direction, frac_negative=float((d < 0).mean()))
    return out


def holm(tests):
    order = sorted(tests, key=lambda k: tests[k]['p_one_sided']); n = len(order); running = 0.
    for i, k in enumerate(order):
        running = max(running, min(1., (n - i) * tests[k]['p_one_sided']))
        tests[k]['p_holm'] = running; tests[k]['supported'] = bool(running < .05)
    return tests


def summarize(R, S):
    res = {'coefficients': {}}
    res['coefficients']['analytic'] = analytic_coeffs(MID, A0).tolist()
    res['coefficients']['first_order'] = first_order_coeffs(MID, A0).tolist()
    res['coefficients']['linear_midpoint'] = MID[1:].tolist()
    h0d = 1 / np.sqrt(1 + .3 ** 2 + .2 ** 2); res['coefficients']['damped_on_z'] = [h0d * .3, h0d * .2]
    res['P2_theory_10dB'] = .5 * (1 - math.sqrt(10 / 11))
    methods = list(dict.fromkeys(R.method))
    res['part_r'] = {}
    p2 = bm(R, 'Ideal relay').mean()
    for meth in methods:
        e = summary_ci(bm(R, meth)); entry = dict(destination=e)
        rel = R[R.method == meth].relay_errors
        if (rel >= 0).all():
            entry['relay'] = summary_ci(bm_relay(R, meth))
            entry['implied_relay'] = float((e['mean'] - p2) / (1 - 2 * p2))
        res['part_r'][meth] = entry
    ref = bm(R, 'MLP-IQ hard'); ls = bm(R, 'Blind warm DFE (20 samples)'); dam = bm(R, 'Damped DFE (0.3, 0.2)')
    T = {}
    T['T1'] = paired_test(bm_relay(R, 'Damped DFE (0.3, 0.2)') - bm_relay(R, 'MLP-IQ hard'), '<')
    T['T2'] = paired_test(bm(R, 'Analytic DFE') - ref, '<')
    T['T3'] = paired_test(bm(R, 'PC-MLP') - ls, '>')
    T['T4'] = paired_test(bm(R, 'PC-MLP + feedback') - ls, '>')
    T['T5'] = paired_test(bm(R, 'Oracle linear DFE') - ref, '>')
    sat = {}
    for A, g in S.groupby('saturation'):
        key = 'inf' if math.isinf(A) else f'{A:g}'
        sat[key] = dict(family_power=float(g.family_power.iloc[0]), hop1_nominal_snr=float(g.hop1_nominal_snr.iloc[0]),
                        effective_snr_measured=float(g.hop1_nominal_snr.iloc[0] + 10 * np.log10(g.groupby('block').hop1_power.mean().mean())),
                        ber={meth: summary_ci(bm(g, meth)) for meth in dict.fromkeys(g.method)})
        sat[key]['retrained_minus_damped'] = summary_ci(bm(g, 'MLP retrained hard') - bm(g, 'DFE damped'))
        sat[key]['nonlinear_minus_retrained'] = summary_ci(bm(g, 'Nonlinear DFE midpoint') - bm(g, 'MLP retrained hard'))
        sat[key]['frozen_minus_damped'] = summary_ci(bm(g, 'MLP frozen hard') - bm(g, 'DFE damped'))
        if key in ('0.45', '0.7'):
            tk = {'0.45': ('T6', 'T8'), '0.7': ('T7', 'T9')}[key]
            T[tk[0]] = paired_test(bm(g, 'MLP retrained hard') - bm(g, 'DFE damped'), '<')
            T[tk[1]] = paired_test(bm(g, 'Nonlinear DFE midpoint') - bm(g, 'MLP retrained hard'), '<')
    res['part_s'] = sat
    res['tests'] = holm(T)
    res['descriptive'] = {
        'analytic_minus_damped': summary_ci(bm(R, 'Analytic DFE') - dam),
        'first_order_minus_damped': summary_ci(bm(R, 'First-order DFE') - dam),
        'ls_dfe_minus_mlp_hard': paired_test(ls - ref, '<'),
        'damped_minus_mlp_hard': paired_test(dam - ref, '<'),
        'pc_mlp_minus_mlp_hard': summary_ci(bm(R, 'PC-MLP') - ref),
        'pc_mlp_fb_minus_mlp_hard': summary_ci(bm(R, 'PC-MLP + feedback') - ref),
        'oracle_bcjr_minus_ls_dfe': summary_ci(bm(R, 'Oracle bit-MAP BCJR') - ls),
        'oracle_nl_dfe_blind_minus_analytic': summary_ci(bm(R, 'Oracle nonlinear DFE, blind phase') - bm(R, 'Analytic DFE')),
    }
    return res


def write_md(res, check):
    L = ['# Review checks: results', '', 'Generated by `review_checks.py`; do not hand-edit.', '',
         f"Self-check (blocks 7,000,000-7,000,039): " + '; '.join(f'{k}: {v_}' for k, v_ in check.items()), '',
         '## Part R: 1000 validation blocks, 10 dB per hop', '',
         f"Threshold coefficients on z: analytic {np.round(res['coefficients']['analytic'], 4).tolist()}, "
         f"first-order {np.round(res['coefficients']['first_order'], 4).tolist()}, "
         f"damped {np.round(res['coefficients']['damped_on_z'], 4).tolist()}, "
         f"linear midpoint {np.round(res['coefficients']['linear_midpoint'], 4).tolist()}. "
         f"P2 theory at 10 dB: {res['P2_theory_10dB']:.5f}.", '',
         '| Method | Destination BER | 95% interval | Relay BER | Implied relay BER |', '|---|---|---|---|---|']
    for k, e in res['part_r'].items():
        d = e['destination']; rl = e.get('relay')
        L.append(f"| {k} | {d['mean']:.5f} | [{d['low']:.5f}, {d['high']:.5f}] | "
                 f"{'' if rl is None else format(rl['mean'], '.5f')} | "
                 f"{'' if rl is None else format(e['implied_relay'], '.5f')} |")
    L += ['', '## Part S: saturation at fixed effective SNR 10 dB (hop 1), 200 new blocks per A', '',
          '| A | P_A | nominal SNR | eff. SNR | damped | midpoint | nonlinear | frozen | retrained | retrained - damped | nonlinear - retrained |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for k, e in res['part_s'].items():
        b = e['ber']; f = lambda n: f"{b[n]['mean']:.5f}"
        rd = e['retrained_minus_damped']; nr = e['nonlinear_minus_retrained']
        L.append(f"| {k} | {e['family_power']:.4f} | {e['hop1_nominal_snr']:.2f} | {e['effective_snr_measured']:.2f} | "
                 f"{f('DFE damped')} | {f('DFE midpoint')} | {f('Nonlinear DFE midpoint')} | {f('MLP frozen hard')} | "
                 f"{f('MLP retrained hard')} | {rd['mean']:+.5f} [{rd['low']:+.5f}, {rd['high']:+.5f}] | "
                 f"{nr['mean']:+.5f} [{nr['low']:+.5f}, {nr['high']:+.5f}] |")
    L += ['', '## Pre-specified tests (Holm-Bonferroni over T1-T9)', '',
          '| Test | Mean difference | 95% interval | one-sided p | Holm p | Supported |', '|---|---|---|---|---|---|']
    for k in sorted(res['tests'], key=lambda s: int(s[1:])):
        e = res['tests'][k]
        L.append(f"| {k} ({e['direction']} 0) | {e['mean']:+.5f} | [{e['low']:+.5f}, {e['high']:+.5f}] | "
                 f"{e['p_one_sided']:.2e} | {e['p_holm']:.2e} | {e['supported']} |")
    L += ['', '## Descriptive (no directional hypothesis)', '']
    for k, e in res['descriptive'].items():
        L.append(f"- {k}: {e['mean']:+.5f} [{e['low']:+.5f}, {e['high']:+.5f}]")
    (O / 'review_checks_summary.md').write_text('\n'.join(L) + '\n')


def main():
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=3) as ex:
        trained = list(ex.map(train_all_r, m.SEEDS))
    models = {sd: mod for sd, mod, _ in trained}; pcs = {sd: pc for sd, _, pc in trained}
    print('self-check (Part R generator, retrained detectors)', flush=True)
    check = selfcheck_r(models)
    if '--selfcheck' in sys.argv:
        return
    chunks = [(i, min(i + 50, B_A), models, pcs) for i in range(0, B_A, 50)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for out in ex.map(part_r_chunk, chunks):
            rows += out
    R = pd.DataFrame(rows); R.to_csv(O / 'review_checks_part_r.csv', index=False); print('part R written', flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        S = pd.DataFrame([row for g in ex.map(part_s_group, SAT) for row in g])
    S.to_csv(O / 'review_checks_part_s.csv', index=False)
    res = summarize(R, S); res['selfcheck'] = check
    (O / 'review_checks_summary.json').write_text(json.dumps(res, indent=1))
    write_md(res, check)
    print((O / 'review_checks_summary.md').read_text())


if __name__ == '__main__':
    main()
