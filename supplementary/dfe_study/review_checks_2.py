"""Checks requested by the second external review of the IEEE paper (2026-12-16, second round).

Protocol fixed and committed BEFORE any block below is drawn or scored. Nothing here is tuned on the blocks
it scores. Detectors, training data and training settings are those of review_checks.py (imported), so the
seeds 11/22/33 reproduce the networks and LS DFEs of the first round exactly (checked below).

Part E: 1000 NEW blocks of the composite family, 10 dB per hop
    numpy default_rng(10_000_000 + b), b = 0..999; generator RelayNet_Composite_DFE.data (taps returned),
    second hop and scored slice [205:-5] as in Part R of review_checks.py.
    * Training-seed study: LS-trained DFE (blind phase, 13 coefficients) and PC-MLP + feedback for 20
      training seeds 11, 22, ..., 220. Seed s gives both detectors the same training draws (the RNG stream of
      RelayNet_Composite_DFE.train), so they are compared seed by seed.
    * Equivalence: two one-sided tests (TOST) with margin delta = 5e-4 in destination BER, fixed now, before
      the data: about 1.4% of the BER level (0.035) at which the comparison is made and one fifth of the
      first-round gap between PC-MLP + feedback and the LS DFE (0.00265).
    * Ablation from MLP-IQ to PC-MLP, seeds 11/22/33, same training draws, Adam 3e-3, 30 epochs, MSE:
        AB0  MLP-IQ                raw I/Q (22), 7 tanh units, biases, target information bit  (existing)
        AB1  MLP-IQ-14             raw I/Q (22), 14 units, biases, target information bit
        AB2  PC input, bit target  11 phase-compensated samples, 14 units, biases, information bit
        AB3  PC input, symbol      11 samples, 14 units, biases, target encoded symbol, differential decoding
        AB4  PC-MLP                as AB3 without biases (odd map)                              (existing)
        AB5  PC-MLP + feedback     as AB4 plus the two past symbol decisions, 12 units          (existing)
      Each step changes one thing: capacity, phase compensation (with the input dimension it implies),
      prediction target with explicit differential decoding, biases, feedback. Reported descriptively:
      successive paired differences with 95% intervals, no test.

Part T: tail of the block-BER distribution under strong saturation, 1000 NEW blocks per A
    A in {0.45, 0.7}; family, hop-1 noise at fixed EFFECTIVE SNR 10 dB, second hop, scored slice [30:-5] and
    detectors exactly as Part S of review_checks.py (damped DFE, midpoint DFE, nonlinear DFE told A with
    midpoint taps, MLP retrained for each A at effective 5/10/15 dB, seeds 101/202/303).
    numpy default_rng(10_100_000 + b), b = 0..999 (the same draws for both A, as in Part S).
    Metrics per detector over blocks: mean, median, 90/95/99th percentiles, CVaR10 = mean of the worst 10%
    of that detector's blocks, outage P(block BER > eps) for eps = 0.05 and 0.1, blocks won.

Part G: channel families not seen in training, 500 NEW blocks each, 10 dB nominal per hop
    numpy default_rng(10_200_000 + 10_000 g + b). Detectors frozen as trained on the nominal family
    (A = 1.2, taps (1, U[.3,.7], U[.2,.5])): MLP-IQ, PC-MLP (seeds 11/22/33), LS DFE and PC-MLP + feedback
    (20 seeds), fixed DFE (0.3, 0.2), analytic DFE (midpoint taps, A = 1.2, as assumed); references: nonlinear
    DFE with each block's exact taps, the family's true A and the blind phase; ideal relay.
        G1 stronger ISI          taps (1, U[.7,.9], U[.5,.7]),          A = 1.2
        G2 negative 2nd tap      taps (1, U[.3,.7], U[-.5,-.2]),        A = 1.2
        G3 four taps             taps (1, U[.3,.7], U[.2,.5], U[.1,.3]), A = 1.2
        G4 stronger amplifier    taps (1, U[.3,.7], U[.2,.5]),          A = 0.8 (nominal SNR, power loss included)

Pre-specified tests, Holm-Bonferroni over all fifteen. Block-level quantities are seed-averaged within a
block unless stated.
    E1  over the 20 training seeds: mean over seeds of [BER(PC-MLP + FB, s) - BER(LS DFE, s)] < 0
        (one-sided t over the 20 seed-level differences, each a mean over the 1000 blocks)
    E2  TOST |PC-MLP + FB (20-seed average) - nonlinear DFE with exact taps, blind phase| < delta
    E3  TOST |analytic DFE - fixed DFE (0.3, 0.2)| < delta
    S1  A = 0.45: mean BER, retrained MLP - nonlinear DFE < 0          (one-sided paired t)
    S2  A = 0.45: the nonlinear DFE has the lower BER in more than half of the blocks  (one-sided sign test)
    S3  A = 0.45: CVaR10(retrained MLP) - CVaR10(nonlinear DFE) < 0   (paired bootstrap over blocks,
        10,000 resamples, numpy default_rng(20_261_216); p = (#{diff >= 0} + 1) / (10,001))
    S4  A = 0.45: outage P(BER > 0.1), retrained MLP - nonlinear DFE < 0 (exact one-sided McNemar)
    G1a..G4a  PC-MLP + FB (20-seed average) - LS DFE (20-seed average), two-sided paired t
    G1b..G4b  fixed DFE - MLP-IQ (3-seed average), two-sided paired t
A = 0.7 in Part T, all other differences, relay BERs and the per-seed results are descriptive.

Self-check before anything new is drawn:
    * seeds 11/22/33 retrain exactly: on blocks 7,000,000-7,000,039 the LS DFE, PC-MLP, PC-MLP + feedback,
      fixed, analytic and blind-phase nonlinear DFEs reproduce the committed review_checks_part_r.csv rows
      exactly, MLP-IQ within validate_damped_dfe.MLP_TOL errors;
    * the feedback-only trainer used for seeds 44..220 gives seed 11 the same weights as review_checks.train_pc;
    * the family generator reproduces RelayNet_Composite_DFE.data draw for draw on the nominal family;
    * Part T's retrained MLPs and nonlinear DFE reproduce the committed review_checks_part_s.csv rows for
      blocks 9,300,000-9,300,019 at A = 0.45 and 0.7 exactly.

Run:
    python review_checks_2.py --selfcheck
    python review_checks_2.py
Writes review_checks_2_part_{e,t,g}.csv and review_checks_2_summary.{json,md}.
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
from scipy.signal import lfilter
from scipy.stats import binom
from scipy.stats import t as student_t
from torch import nn

import RelayNet_Composite_DFE as m
import RelayNet_DFE_Robustness as r
import RelayNet_DFE_Nonlinear_Control as nl
import review_checks as rc
import validate_damped_dfe as v

O = Path(__file__).resolve().parent
FRESH_E, B_E = 10_000_000, 1000
FRESH_T, B_T = 10_100_000, 1000
FRESH_G, B_G = 10_200_000, 500
SEEDS3 = [11, 22, 33]
SEEDS20 = [11 * k for k in range(1, 21)]
DELTA = 5e-4
BOOT_SEED, BOOT_N = 20_261_216, 10_000
SL = slice(205, -5)
FAMILIES = {
    'G1': dict(name='stronger ISI', ranges=[(.7, .9), (.5, .7)], A=1.2),
    'G2': dict(name='negative second tap', ranges=[(.3, .7), (-.5, -.2)], A=1.2),
    'G3': dict(name='four taps', ranges=[(.3, .7), (.2, .5), (.1, .3)], A=1.2),
    'G4': dict(name='stronger amplifier', ranges=[(.3, .7), (.2, .5)], A=0.8),
}
NOMINAL = dict(name='nominal', ranges=[(.3, .7), (.2, .5)], A=1.2)


# ---------------------------------------------------------------- training
def family_draws(seed):
    """The training draws of RelayNet_Composite_DFE.train(seed), in the same order."""
    rng = np.random.default_rng(seed); R = []; C = []; X = []; S = []; F = []
    for snr, total in zip([5, 10, 15], [53334, 53333, 53333]):
        for j in range(4):
            x, s, y, ph = m.data(rng, total // 4 + int(j < total % 4), snr)
            R.append(m.raw(y)); C.append(m.coh(y, ph)); X.append(x); S.append(s); F.append(m.fb(s))
    return [np.concatenate(a) for a in (R, C, X, S, F)]


def biased(n_in, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, 1), nn.Tanh())


def train_fb_only(seed):
    """review_checks.train_pc, feedback network only (same draws, same torch seed, same loop)."""
    torch.set_num_threads(1)
    _, c, _, s, f = family_draws(seed)
    torch.manual_seed(seed + 3000); net = rc.pc_net(13, 12)
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    V = torch.tensor(np.c_[c, f], dtype=torch.float32); T = torch.tensor(s, dtype=torch.float32).view(-1, 1)
    for ep in range(30):
        for j in torch.randperm(len(T)).split(1024):
            loss = (net(V[j]) - T[j]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
    return [p.detach().numpy().astype(np.float64) for p in net.eval().parameters()]


def train_ablation(seed):
    torch.set_num_threads(1)
    a, c, x, s, _ = family_draws(seed); out = {}
    for name, X, tgt, off in [('AB1', a, x, 4000), ('AB2', c, x, 5000), ('AB3', c, s, 6000)]:
        torch.manual_seed(seed + off); net = biased(X.shape[1], 14)
        opt = torch.optim.Adam(net.parameters(), lr=.003)
        V = torch.tensor(X, dtype=torch.float32); T = torch.tensor(tgt, dtype=torch.float32).view(-1, 1)
        for ep in range(30):
            for j in torch.randperm(len(T)).split(1024):
                loss = (net(V[j]) - T[j]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
        out[name] = net.eval()
    return out


def train_job(job):
    kind, seed = job
    torch.set_num_threads(1)
    if kind == 'full':                        # MLP-IQ, LS DFE, PC-MLP, PC-MLP + FB, exactly as round one
        _, mod, pc = rc.train_all_r(seed)
        return kind, seed, dict(mlp=mod['MLP-IQ'], ls=mod['Coherent-DFE-LS'], pc=pc['PC-MLP'],
                                fb=pc['PC-MLP + feedback'])
    if kind == 'seed':                        # LS DFE and PC-MLP + FB only
        mod = m.train(seed, classical_only=True)
        return kind, seed, dict(ls=mod['Coherent-DFE-LS'], fb=train_fb_only(seed))
    if kind == 'ablation':
        return kind, seed, train_ablation(seed)
    if kind == 'fbcheck':
        return kind, seed, dict(fb=train_fb_only(seed))
    if kind.startswith('sat'):
        A = float(kind[3:]); pa = rc.family_power(A); off = -10 * math.log10(pa)
        return kind, seed, dict(net=rc.train_eff((A, 3, 1.), seed, off))
    raise ValueError(kind)


# ---------------------------------------------------------------- generators
def data_family(rng, n, snr, fam):
    """RelayNet_Composite_DFE.data with the tap ranges and A of `fam`; same RNG calls for the nominal family."""
    x = rng.choice([-1., 1.], n); s = np.cumprod(x)
    h = np.array([1.] + [rng.uniform(lo, hi) for lo, hi in fam['ranges']]); h /= np.linalg.norm(h)
    u = lfilter(h, [1.], s); a = u / np.sqrt(1 + (u / fam['A']) ** 2); ph = rng.uniform(0, 2 * np.pi)
    sig = np.sqrt(.5 * 10 ** (-snr / 10))
    y = a * np.exp(1j * ph) + sig * (rng.normal(size=n) + 1j * rng.normal(size=n))
    return x, s, y, ph, h


# ---------------------------------------------------------------- scoring
def score_block(seed, fam, M, b, part, seeds20=SEEDS20, ablation=True):
    rng = np.random.default_rng(seed); x, s, y, ph, h = data_family(rng, m.N, 10, fam)
    noise = rng.normal(0, np.sqrt(.05), m.N); fade = np.sqrt(rng.exponential(1., m.N)); rows = []

    def add(method, u, sd=0):
        u = u / np.sqrt(np.mean(u * u)); out = np.where(u + noise / fade >= 0, 1., -1.)
        rows.append(dict(part=part, block=b, method=method, seed=sd,
                         errors=int(np.count_nonzero(out[SL] != x[SL])),
                         relay_errors=int(np.count_nonzero(np.sign(u[SL]) != x[SL])), bits=len(x[SL])))

    def dd(sh):
        sh = np.where(sh >= 0, 1., -1.); return sh * np.r_[1., sh[:-1]]

    phb = .5 * np.angle(np.sum(y[:20] ** 2)); c = m.coh(y, phb); zb = (y * np.exp(-1j * phb)).real
    add('Ideal relay', x.copy())
    add('Fixed DFE (0.3, 0.2)', v.fixed_dfe(c, *v.DAMPED))
    add('Analytic DFE', rc.thr_dfe(zb, rc.analytic_coeffs(rc.MID, rc.A0)))
    add('Nonlinear DFE, exact taps, blind phase', rc.oracle_dfe(zb, h, fam['A']))
    a = torch.tensor(m.raw(y), dtype=torch.float32); ct = torch.tensor(c, dtype=torch.float32)
    for sd in SEEDS3:
        with torch.no_grad():
            u = M['full'][sd]['mlp'](a).numpy().ravel()
        add('MLP-IQ', np.where(u >= 0, 1., -1.), sd)
        add('PC-MLP', dd(rc.pc_plain(c, *M['full'][sd]['pc'])), sd)
        if ablation:
            with torch.no_grad():
                u1 = M['ablation'][sd]['AB1'](a).numpy().ravel()
                u2 = M['ablation'][sd]['AB2'](ct).numpy().ravel()
                u3 = M['ablation'][sd]['AB3'](ct).numpy().ravel()
            add('AB1 MLP-IQ-14', np.where(u1 >= 0, 1., -1.), sd)
            add('AB2 PC input, bit target', np.where(u2 >= 0, 1., -1.), sd)
            add('AB3 PC input, symbol target', dd(u3), sd)
    for sd in seeds20:
        w = M['seed'][sd]
        sh = m.decide(c, w['ls'], 1., 1., 5, 2); add('LS DFE', sh * np.r_[1., sh[:-1]], sd)
        sf = rc.pc_feedback(c, *w['fb']); add('PC-MLP + feedback', sf * np.r_[1., sf[:-1]], sd)
    return rows


def chunk_e(args):
    lo, hi, M = args; torch.set_num_threads(1); out = []
    for b in range(lo, hi):
        out += score_block(FRESH_E + b, NOMINAL, M, b, 'E')
    return out


def chunk_g(args):
    g, lo, hi, M = args; torch.set_num_threads(1); out = []
    gi = int(g[1:])
    for b in range(lo, hi):
        rows = score_block(FRESH_G + 10_000 * gi + b, FAMILIES[g], M, b, g, ablation=False)
        out += rows
    return out


def part_t_group(args):
    A, fresh, nb, nets = args; torch.set_num_threads(1)
    pa = rc.family_power(A); off = -10 * math.log10(pa); snr1 = 10 + off; cfg = (A, 3, 1.); rows = []
    for b in range(nb):
        rng = np.random.default_rng(fresh + b); x, y, p = r.data(rng, r.N, snr1, cfg)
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
        for sd, net in nets:
            with torch.no_grad():
                u = net(vv).numpy().ravel()
            add('MLP retrained hard', np.where(u >= 0, 1., -1.), sd)
    return rows


# ---------------------------------------------------------------- self-check
def selfcheck(M):
    rep = {}
    # generator
    for b in range(5):
        r1 = np.random.default_rng(FRESH_E + b); r2 = np.random.default_rng(FRESH_E + b)
        x1, s1, y1, p1, _ = data_family(r1, 2000, 10, NOMINAL); x2, s2, y2, p2 = m.data(r2, 2000, 10)
        if not (np.array_equal(y1, y2) and p1 == p2 and r1.bit_generator.state == r2.bit_generator.state):
            sys.exit('SELF-CHECK FAILED: family generator differs from RelayNet_Composite_DFE.data')
    rep['generator'] = 'identical to RelayNet_Composite_DFE.data'
    # feedback-only trainer
    w = M['fbcheck'][11]['fb']; ref = M['full'][11]['fb']
    if not all(np.array_equal(a_, b_) for a_, b_ in zip(w, ref)):
        sys.exit('SELF-CHECK FAILED: feedback-only trainer differs from review_checks.train_pc')
    rep['feedback trainer'] = 'identical weights (seed 11)'
    # round-one rows on the validation blocks
    models = {sd: {'MLP-IQ': M['full'][sd]['mlp'], 'Coherent-DFE-LS': M['full'][sd]['ls']} for sd in SEEDS3}
    pcs = {sd: {'PC-MLP': M['full'][sd]['pc'], 'PC-MLP + feedback': M['full'][sd]['fb']} for sd in SEEDS3}
    rows = []
    for b in range(40):
        rows += rc.part_r_block(b, models, pcs)
    mine = pd.DataFrame(rows); refr = pd.read_csv(O / 'review_checks_part_r.csv')
    for name in ['Blind warm DFE (20 samples)', 'MLP-IQ hard', 'PC-MLP', 'PC-MLP + feedback',
                 'Damped DFE (0.3, 0.2)', 'Analytic DFE', 'Oracle nonlinear DFE, blind phase']:
        a_ = mine[mine.method == name].set_index(['seed', 'block']).errors
        b_ = refr[refr.method == name].set_index(['seed', 'block']).errors.reindex(a_.index)
        d = (a_ - b_).abs()
        if d.isna().any():
            sys.exit(f'SELF-CHECK FAILED: {name} rows missing')
        tol = v.MLP_TOL if name.startswith('MLP') else 0
        if d.max() > tol:
            sys.exit(f'SELF-CHECK FAILED: {name} differs by {d.max()} errors')
        rep[name] = 'exact' if d.max() == 0 else f'{int((d > 0).sum())} rows differ, max {int(d.max())}'
        print(f'  {name:40s} {rep[name]}', flush=True)
    # Part T detectors against Part S
    refs = pd.read_csv(O / 'review_checks_part_s.csv')
    for A in (0.45, 0.7):
        nets = [(sd, M[f'sat{A}'][sd]['net']) for sd in r.SEEDS]
        t = pd.DataFrame(part_t_group((A, rc.FRESH_S, 20, nets)))
        for name in ['Nonlinear DFE midpoint', 'MLP retrained hard', 'DFE damped']:
            a_ = t[t.method == name].set_index(['seed', 'block']).errors
            g = refs[(refs.saturation == A) & (refs.method == name)]
            b_ = g.set_index(['seed', 'block']).errors.reindex(a_.index)
            if b_.isna().any() or (a_ - b_).abs().max() != 0:
                sys.exit(f'SELF-CHECK FAILED: Part S {name} at A={A} does not reproduce')
            rep[f'Part S {name}, A={A}'] = 'exact'
            print(f'  Part S {name}, A={A}: exact', flush=True)
    return rep


# ---------------------------------------------------------------- statistics
def bm(df, method, seeds=None):
    g = df[df.method == method]
    if seeds is not None:
        g = g[g.seed.isin(seeds)]
    return (g.errors / g.bits).groupby(g.block).mean()


def bm_relay(df, method):
    g = df[df.method == method]
    return (g.relay_errors / g.bits).groupby(g.block).mean()


def ci(x):
    x = np.asarray(x, float); n = len(x); h = student_t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return dict(mean=float(x.mean()), low=float(x.mean() - h), high=float(x.mean() + h), n=n)


def t_test(d, direction):
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n); tt = d.mean() / se
    if direction == '<':
        p = student_t.cdf(tt, n - 1)
    elif direction == '>':
        p = student_t.sf(tt, n - 1)
    else:
        p = 2 * student_t.sf(abs(tt), n - 1)
    out = ci(d); out.update(p=float(p), kind=f'paired t ({direction})')
    return out


def tost(d, delta):
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n); mu = d.mean()
    p_low = student_t.sf((mu + delta) / se, n - 1); p_high = student_t.cdf((mu - delta) / se, n - 1)
    h90 = student_t.ppf(.95, n - 1) * se
    out = ci(d); out.update(p=float(max(p_low, p_high)), kind=f'TOST, margin {delta:g}',
                            ci90_low=float(mu - h90), ci90_high=float(mu + h90))
    return out


def tail_metrics(x):
    x = np.sort(np.asarray(x, float)); k = int(math.ceil(.1 * len(x)))
    return dict(mean=float(x.mean()), median=float(np.median(x)), p90=float(np.quantile(x, .9)),
                p95=float(np.quantile(x, .95)), p99=float(np.quantile(x, .99)), cvar10=float(x[-k:].mean()),
                outage05=float((x > .05).mean()), outage10=float((x > .1).mean()))


def cvar(x):
    x = np.sort(x, axis=-1); k = int(math.ceil(.1 * x.shape[-1])); return x[..., -k:].mean(axis=-1)


def holm(tests):
    order = sorted(tests, key=lambda k: tests[k]['p']); n = len(order); running = 0.
    for i, k in enumerate(order):
        running = max(running, min(1., (n - i) * tests[k]['p']))
        tests[k]['p_holm'] = running; tests[k]['supported'] = bool(running < .05)
    return tests


def summarize(E, T, G):
    res = dict(delta=DELTA, seeds20=SEEDS20, tests={})
    T_ = res['tests']
    # Part E
    pe = {}
    for meth in dict.fromkeys(E.method):
        pe[meth] = dict(destination=ci(bm(E, meth)), relay=ci(bm_relay(E, meth)))
    res['part_e'] = pe
    per_seed = []
    for sd in SEEDS20:
        ls = bm(E, 'LS DFE', [sd]); fb = bm(E, 'PC-MLP + feedback', [sd])
        per_seed.append(dict(seed=sd, ls=float(ls.mean()), fb=float(fb.mean()), diff=ci(fb - ls),
                             blocks_fb_lower=int((fb < ls).sum())))
    res['per_seed'] = per_seed
    T_['E1'] = t_test([p['diff']['mean'] for p in per_seed], '<')
    T_['E1']['seeds_negative'] = int(sum(p['diff']['mean'] < 0 for p in per_seed))
    T_['E1']['seeds_resolved_negative'] = int(sum(p['diff']['high'] < 0 for p in per_seed))
    fb20 = bm(E, 'PC-MLP + feedback'); ls20 = bm(E, 'LS DFE'); nlb = bm(E, 'Nonlinear DFE, exact taps, blind phase')
    T_['E2'] = tost(fb20 - nlb, DELTA)
    T_['E3'] = tost(bm(E, 'Analytic DFE') - bm(E, 'Fixed DFE (0.3, 0.2)'), DELTA)
    chain = ['MLP-IQ', 'AB1 MLP-IQ-14', 'AB2 PC input, bit target', 'AB3 PC input, symbol target', 'PC-MLP']
    abl = {k: bm(E, k) for k in chain}
    abl['PC-MLP + feedback (seeds 11/22/33)'] = bm(E, 'PC-MLP + feedback', SEEDS3)
    names = list(abl)
    res['ablation'] = dict(levels={k: ci(abl[k]) for k in names},
                           steps={f'{names[i + 1]} - {names[i]}': ci(abl[names[i + 1]] - abl[names[i]])
                                  for i in range(len(names) - 1)},
                           ls_dfe_seeds3=ci(bm(E, 'LS DFE', SEEDS3)))
    res['descriptive_e'] = dict(
        fb20_minus_ls20=ci(fb20 - ls20), fb3_minus_ls3=ci(bm(E, 'PC-MLP + feedback', SEEDS3) - bm(E, 'LS DFE', SEEDS3)),
        relay_fb20_minus_ls20=ci(bm_relay(E, 'PC-MLP + feedback') - bm_relay(E, 'LS DFE')),
        fixed_minus_mlp=ci(bm(E, 'Fixed DFE (0.3, 0.2)') - bm(E, 'MLP-IQ')),
        seed_spread=dict(ls=[min(p['ls'] for p in per_seed), max(p['ls'] for p in per_seed)],
                         fb=[min(p['fb'] for p in per_seed), max(p['fb'] for p in per_seed)]))
    # Part T
    pt = {}
    for A, g in T.groupby('saturation'):
        mlp = bm(g, 'MLP retrained hard'); nld = bm(g, 'Nonlinear DFE midpoint')
        # Compare integer error totals before division. Each seed uses the same bits.
        assert g.groupby('block').bits.nunique().eq(1).all()
        def totals(method):
            return g[g.method == method].groupby('block').errors.agg(['sum', 'size'])
        m, d = totals('MLP retrained hard'), totals('Nonlinear DFE midpoint')
        assert m.index.equals(d.index)
        gap = m['sum'] * d['size'] - d['sum'] * m['size']
        e = dict(nominal_snr=float(g.hop1_nominal_snr.iloc[0]),
                 metrics={k: tail_metrics(bm(g, k)) for k in dict.fromkeys(g.method)},
                 mlp_minus_nl=ci(mlp - nld), blocks_mlp_lower=int((gap < 0).sum()),
                 blocks_nl_lower=int((gap > 0).sum()), ties=int((gap == 0).sum()))
        pt[f'{A:g}'] = e
        if abs(A - .45) < 1e-9:
            T_['S1'] = t_test(mlp - nld, '<')
            k = e['blocks_nl_lower']; n = k + e['blocks_mlp_lower']
            T_['S2'] = dict(p=float(binom.sf(k - 1, n, .5)), kind='sign test (>)', nl_lower=k, n=n, mean=k / n)
            rng = np.random.default_rng(BOOT_SEED); idx = rng.integers(0, len(mlp), (BOOT_N, len(mlp)))
            a_, b_ = mlp.values, nld.values
            diff = cvar(a_[idx]) - cvar(b_[idx]); obs = float(cvar(a_) - cvar(b_))
            T_['S3'] = dict(p=float((np.sum(diff >= 0) + 1) / (BOOT_N + 1)), kind='paired bootstrap (<)',
                            mean=obs, low=float(np.quantile(diff, .025)), high=float(np.quantile(diff, .975)))
            o1 = mlp.values > .1; o2 = nld.values > .1; n10 = int(np.sum(o1 & ~o2)); n01 = int(np.sum(~o1 & o2))
            T_['S4'] = dict(p=float(binom.cdf(n10, n10 + n01, .5)), kind='exact McNemar (<)', mlp_only=n10,
                            nl_only=n01, mean=float(o1.mean() - o2.mean()))
    res['part_t'] = pt
    # Part G
    pg = {}
    for gk, g in G.groupby('part'):
        e = dict(family=FAMILIES[gk]['name'],
                 ber={k: ci(bm(g, k)) for k in dict.fromkeys(g.method)},
                 relay={k: ci(bm_relay(g, k)) for k in dict.fromkeys(g.method)},
                 fb_seeds_lower=int(sum(bm(g, 'PC-MLP + feedback', [sd]).mean() < bm(g, 'LS DFE', [sd]).mean()
                                        for sd in SEEDS20)))
        T_[f'{gk}a'] = t_test(bm(g, 'PC-MLP + feedback') - bm(g, 'LS DFE'), '!=')
        T_[f'{gk}b'] = t_test(bm(g, 'Fixed DFE (0.3, 0.2)') - bm(g, 'MLP-IQ'), '!=')
        e['analytic_minus_fixed'] = ci(bm(g, 'Analytic DFE') - bm(g, 'Fixed DFE (0.3, 0.2)'))
        e['fb_minus_nl_exact'] = ci(bm(g, 'PC-MLP + feedback') - bm(g, 'Nonlinear DFE, exact taps, blind phase'))
        pg[gk] = e
    res['part_g'] = pg
    holm(T_)
    return res


def write_md(res, check):
    f5 = lambda x: f'{x:.5f}'
    L = ['# Second-round review checks: results', '', 'Generated by `review_checks_2.py`; do not hand-edit.', '',
         'Self-check: ' + '; '.join(f'{k}: {v_}' for k, v_ in check.items()), '',
         f'## Part E: 1000 new blocks (seeds {FRESH_E}+), 10 dB per hop', '',
         '| Method | Destination BER | 95% interval | Relay BER |', '|---|---|---|---|']
    for k, e in res['part_e'].items():
        d = e['destination']
        L.append(f"| {k} | {f5(d['mean'])} | [{f5(d['low'])}, {f5(d['high'])}] | {f5(e['relay']['mean'])} |")
    L += ['', '### Per training seed (LS DFE and PC-MLP + feedback on the same training draws)', '',
          '| Seed | LS DFE | PC-MLP + FB | FB - LS | 95% interval | blocks FB lower |', '|---|---|---|---|---|---|']
    for p in res['per_seed']:
        d = p['diff']
        L.append(f"| {p['seed']} | {f5(p['ls'])} | {f5(p['fb'])} | {d['mean']:+.5f} | "
                 f"[{d['low']:+.5f}, {d['high']:+.5f}] | {p['blocks_fb_lower']} |")
    L += ['', '### Ablation (seeds 11/22/33)', '']
    for k, e in res['ablation']['levels'].items():
        L.append(f"- {k}: {f5(e['mean'])} [{f5(e['low'])}, {f5(e['high'])}]")
    for k, e in res['ablation']['steps'].items():
        L.append(f"- step {k}: {e['mean']:+.5f} [{e['low']:+.5f}, {e['high']:+.5f}]")
    L += ['', '## Part T: 1000 new blocks per A, fixed effective SNR 10 dB', '',
          '| A | Detector | mean | median | p90 | p95 | p99 | CVaR10 | P(BER>0.05) | P(BER>0.1) |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for A, e in res['part_t'].items():
        for k, mm in e['metrics'].items():
            L.append(f"| {A} | {k} | " + ' | '.join(f5(mm[q]) for q in
                     ('mean', 'median', 'p90', 'p95', 'p99', 'cvar10')) + f" | {mm['outage05']:.3f} | {mm['outage10']:.3f} |")
        L.append(f"| {A} | blocks: MLP lower {e['blocks_mlp_lower']}, nonlinear DFE lower {e['blocks_nl_lower']}, "
                 f"ties {e['ties']} | | | | | | | | |")
    L += ['', '## Part G: unseen channel families, 500 new blocks each, 10 dB', '']
    for gk, e in res['part_g'].items():
        L.append(f"### {gk}: {e['family']}")
        L.append('')
        for k, d in e['ber'].items():
            L.append(f"- {k}: {f5(d['mean'])} [{f5(d['low'])}, {f5(d['high'])}], relay {f5(e['relay'][k]['mean'])}")
        L.append(f"- seeds with PC-MLP + FB below LS DFE: {e['fb_seeds_lower']} of 20")
        L.append('')
    L += ['## Pre-specified tests (Holm-Bonferroni over all fifteen)', '',
          '| Test | Kind | Estimate | 95% interval | p | Holm p | Supported |', '|---|---|---|---|---|---|---|']
    for k, e in res['tests'].items():
        iv = f"[{e['low']:+.5f}, {e['high']:+.5f}]" if 'low' in e else ''
        L.append(f"| {k} | {e['kind']} | {e['mean']:+.5f} | {iv} | {e['p']:.2e} | {e['p_holm']:.2e} | {e['supported']} |")
    (O / 'review_checks_2_summary.md').write_text('\n'.join(L) + '\n')


def main():
    torch.set_num_threads(1)
    jobs = ([('full', sd) for sd in SEEDS3] + [('seed', sd) for sd in SEEDS20[3:]] +
            [('ablation', sd) for sd in SEEDS3] + [('fbcheck', 11)] +
            [(f'sat{A}', sd) for A in (0.45, 0.7) for sd in r.SEEDS])
    M = {'full': {}, 'seed': {}, 'ablation': {}, 'fbcheck': {}, 'sat0.45': {}, 'sat0.7': {}}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for kind, sd, out in ex.map(train_job, jobs):
            M[kind][sd] = out; print('trained', kind, sd, flush=True)
    for sd in SEEDS3:
        M['seed'][sd] = dict(ls=M['full'][sd]['ls'], fb=M['full'][sd]['fb'])
    print('self-check', flush=True)
    check = selfcheck(M)
    if '--selfcheck' in sys.argv:
        return
    with ProcessPoolExecutor(max_workers=4) as ex:
        E = pd.DataFrame([row for c in ex.map(chunk_e, [(i, min(i + 25, B_E), M) for i in range(0, B_E, 25)])
                          for row in c])
    E.to_csv(O / 'review_checks_2_part_e.csv', index=False); print('part E written', flush=True)
    tj = [(A, FRESH_T + 0, B_T, [(sd, M[f'sat{A}'][sd]['net']) for sd in r.SEEDS]) for A in (0.45, 0.7)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        T = pd.DataFrame([row for g in ex.map(part_t_group, tj) for row in g])
    T.to_csv(O / 'review_checks_2_part_t.csv', index=False); print('part T written', flush=True)
    gj = [(g, i, min(i + 25, B_G), M) for g in FAMILIES for i in range(0, B_G, 25)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        G = pd.DataFrame([row for c in ex.map(chunk_g, gj) for row in c])
    G.to_csv(O / 'review_checks_2_part_g.csv', index=False); print('part G written', flush=True)
    res = summarize(E, T, G); res['selfcheck'] = check
    (O / 'review_checks_2_summary.json').write_text(json.dumps(res, indent=1))
    write_md(res, check)
    print((O / 'review_checks_2_summary.md').read_text())


if __name__ == '__main__':
    main()
