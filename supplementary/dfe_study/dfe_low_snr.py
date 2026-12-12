"""Low-SNR check of the DFE paper's pilot-free comparisons: 0 dB and 5 dB per hop.

Why this exists
---------------
The paper's composite-channel comparison (Channel II), its pilot study and its confirmatory
run are all at 10 dB per hop. The fixed-ISI channel (Channel I) was run on a 2 dB grid
(0, 2, ..., 16 dB), which has no 5 dB point. This script repeats the pilot-free comparisons
at 0 dB and 5 dB per hop (both hops at the nominal SNR), on channel realizations that no
earlier script has drawn. No coefficient is changed, fitted or selected here, and no
earlier result is replaced.

This file was committed and pushed BEFORE its fresh-draw part was run, so the
comparisons, seeds and decision rule below predate the results (see git history).

Fresh seeds (never used by any other script in this repository)
--------------------------------------------------------------
- Part A, Channel II exactly as RelayNet_Composite_DFE.py / validate_damped_dfe.py, but with
  the SNR as a parameter on both hops: numpy default_rng(9_000_000 + b) at 0 dB and
  default_rng(9_100_000 + b) at 5 dB, b = 0 .. 999 (1000 blocks x 20,000 DBPSK bits each,
  scored on indices 205 .. 19,994).
- Part B, Channel I exactly as RelayNet_DFE_simulation.py: test draws default_rng(9_200_000 + j)
  at 0 dB and default_rng(9_300_000 + j) at 5 dB, j = 0 .. 9, 100,030 symbols each (scored on
  indices 20 .. -10), shared by the three training seeds.

Training
--------
Part A, family-trained: exactly as RelayNet_Composite_DFE.train (seeds 11/22/33; 160k labelled
samples from 12 synthetic blocks, four at each of 5, 10 and 15 dB): MLP-IQ (22-7-1 tanh) and the
LS-trained coherent DFE. At 0 dB these models are outside their training range.
Part A, SNR-matched: the same procedure, seeds and sample counts, with all 12 training blocks
at the test SNR. This removes the training-range confound for both the MLP and the LS DFE.
Part B: exactly as RelayNet_DFE_simulation.py (seeds 11/22/33; 120k windows, a third each at
5, 10 and 15 dB); all weights frozen at test.

Methods
-------
Part A, per block, all sharing symbols and noise:
  Genie relay (true bits)                  hop-2 floor: the relay forwards the true bits
  Differential DF                          sign Re{y_k y*_{k-1}}
  Damped DFE (0.3, 0.2)                    fixed DFE, 20-sample blind phase
  Nominal DFE (0.5, 0.35)                  fixed DFE, 20-sample blind phase
  No feedback                              fixed scale only, 20-sample blind phase
  Damped DFE (0.3, 0.2), full block        diagnostic: phase from the whole block
  LS DFE (20 samples), LS DFE (full block) family-trained, per seed
  MLP-IQ soft, MLP-IQ hard                 family-trained, per seed
  Matched LS DFE (20 samples)              SNR-matched, per seed
  Matched MLP-IQ soft, Matched MLP-IQ hard SNR-matched, per seed
Each row records destination errors and relay errors (relay decision != source bit; for a
soft relay the decision is the sign of its output).
Part B: Slicer-DF, Linear-LS, LMS, DFE-LS, DFE-LMS, MLP-hard, MLP-soft (the committed set).

Comparisons and decision rule (fixed before the fresh run)
---------------------------------------------------------
Paired Student-t 95% intervals: Part A over the 1000 blocks, after averaging each method over
its training seeds within a block; Part B over the 10 test draws, after averaging over seeds.
For a difference "DFE minus MLP" (destination BER): "DFE lower" if the upper bound is below 0,
"MLP lower" if the lower bound is above 0, otherwise "unresolved". Each comparison is reported
at 0 dB and at 5 dB separately; there is no multiplicity correction and no single pass/fail.
At 10 dB the paper reports C1 and C2 as "DFE lower"; the outcome here is reported whatever it is.
  C1 (primary)  LS DFE (20 samples) - MLP-IQ hard              family-trained
  C2            Damped DFE (0.3, 0.2) - MLP-IQ hard
  C3            Matched LS DFE (20 samples) - Matched MLP-IQ hard
  C4            Damped DFE (0.3, 0.2) - Matched MLP-IQ hard
  C5            LS DFE (20 samples) - MLP-IQ soft; Damped DFE - MLP-IQ soft
  C6 (Part B)   DFE-LS - MLP-hard; DFE-LMS - MLP-hard
Diagnostics, reported without a decision: relay BER of every method, the genie floor, the
effect of the phase window (full block minus 20 samples), and matched minus family-trained.

Self-check
----------
Before the fresh run, the same code is run on ORIGINAL draws and compared with committed data:
- Part A at 10 dB on blocks 50000-50049 with the family-trained models: every DFE and
  differential row must reproduce RelayNet_DFE_NoTraining.csv / RelayNet_Composite_DFE_raw.csv
  exactly, MLP rows to within 2 bit errors per row (PyTorch training is not bit-reproducible
  across machines).
- Part B at 0 dB with each seed's original sequential generator: every row of
  RelayNet_DFE_results.csv at 0 dB (relay and destination errors) must reproduce exactly.
If any check fails, the script stops without drawing fresh blocks.
Before this file was first committed, the self-check (all rows exact) and one dry run were
executed to test the code: 20 ORIGINAL-seed composite blocks per SNR and 2 Channel I test
draws, written to the git-ignored _dryrun/. Nothing above was changed after them, and their
outputs are not results.

    python dfe_low_snr.py --selfcheck   # original draws only
    python dfe_low_snr.py --dryrun      # whole pipeline on ORIGINAL seeds, few blocks,
                                        # written to _dryrun/ (code test only)
    python dfe_low_snr.py               # self-check, then the fresh run

Writes dfe_low_snr_{composite,isi}.csv and dfe_low_snr_summary.{json,md} next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from torch import nn

import RelayNet_Composite_DFE as m
import RelayNet_DFE_simulation as f

O = Path(__file__).resolve().parent
OUT = O
SNRS = [0, 5]
FRESH_A = {0: 9_000_000, 5: 9_100_000}
FRESH_B = {0: 9_200_000, 5: 9_300_000}
B_A, B_B = 1000, 10
ORIG_A = 50000
DAMPED, NOMINAL = (0.3, 0.2), (0.5, 0.35)
MLP_TOL = 2
SL_A = slice(205, -5)
SL_B = slice(20, -10)


# ---------------------------------------------------------------- Part A: composite channel
def train_composite(seed, snrs):
    """RelayNet_Composite_DFE.train restricted to MLP-IQ and Coherent-DFE-LS, with the three
    training SNRs as a parameter. With snrs=(5, 10, 15) it draws exactly the same data and,
    because MLP-IQ is trained first after torch.manual_seed(seed + 1000), the same network."""
    rng = np.random.default_rng(seed); ls = []
    for snr, total in zip(snrs, [53334, 53333, 53333]):
        for j in range(4):
            x, s, y, ph = m.data(rng, total // 4 + int(j < total % 4), snr)
            ls.append((m.raw(y), m.coh(y, ph), x, m.fb(s), s))
    a, c, x, bs, s = [np.concatenate(v) for v in zip(*ls)]
    out = {'Coherent-DFE-LS': np.linalg.lstsq(np.c_[c, bs], s, rcond=None)[0]}
    torch.manual_seed(seed + 1000)
    net = nn.Sequential(nn.Linear(a.shape[1], 7), nn.Tanh(), nn.Linear(7, 1), nn.Tanh())
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    T = torch.tensor(x, dtype=torch.float32).view(-1, 1); V = torch.tensor(a, dtype=torch.float32)
    for ep in range(30):
        for j in torch.randperm(len(T)).split(1024):
            loss = (net(V[j]) - T[j]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
    out['MLP-IQ'] = net.eval()
    return out


def fixed_dfe(c, h1, h2):
    """RelayNet_DFE_NoTraining.py's fixed DFE, unchanged."""
    h0 = 1 / np.sqrt(1 + h1 * h1 + h2 * h2)
    w = np.zeros(13); w[5] = 1 / h0; w[11:] = [-h1, -h2]
    sh = m.decide(c, w, 1., 1., 5, 2)
    return sh * np.r_[1., sh[:-1]]


def composite_block(seed_base, b, snr, family, matched):
    rng = np.random.default_rng(seed_base + b)
    x, s, y, _ = m.data(rng, m.N, snr)
    noise = rng.normal(0, np.sqrt(.5 * 10 ** (-snr / 10)), m.N); fade = np.sqrt(rng.exponential(1., m.N))
    rows = []

    def add(method, u, seed=0):
        relay = np.where(u >= 0, 1., -1.)
        u = u / np.sqrt(np.mean(u * u)); out = np.where(u + noise / fade >= 0, 1., -1.)
        rows.append(dict(snr=snr, block=b, method=method, seed=seed,
                         errors=int(np.count_nonzero(out[SL_A] != x[SL_A])),
                         relay_errors=int(np.count_nonzero(relay[SL_A] != x[SL_A])), bits=len(x[SL_A])))

    add('Genie relay (true bits)', x.copy())
    add('Differential DF', np.where(m.diff(y)[:, 5] >= 0, 1., -1.))
    c20 = m.coh(y, .5 * np.angle(np.sum(y[:20] ** 2)))
    cN = m.coh(y, .5 * np.angle(np.sum(y ** 2)))
    add('Damped DFE (0.3, 0.2)', fixed_dfe(c20, *DAMPED))
    add('Nominal DFE (0.5, 0.35)', fixed_dfe(c20, *NOMINAL))
    add('No feedback', fixed_dfe(c20, 0., 0.))
    add('Damped DFE (0.3, 0.2), full block', fixed_dfe(cN, *DAMPED))
    a = torch.tensor(m.raw(y), dtype=torch.float32)
    for prefix, models in [('', family), ('Matched ', matched)]:
        if models is None:
            continue
        for seed, mod in models.items():
            with torch.no_grad():
                u = mod["MLP-IQ"](a).numpy().ravel()
            add(prefix + 'MLP-IQ soft', u, seed); add(prefix + 'MLP-IQ hard', np.where(u >= 0, 1., -1.), seed)
            for name, c in [('LS DFE (20 samples)', c20), ('LS DFE (full block)', cN)]:
                if prefix and name.endswith('(full block)'):
                    continue
                sh = m.decide(c, mod['Coherent-DFE-LS'], 1., 1., 5, 2)
                add(prefix + name, sh * np.r_[1., sh[:-1]], seed)
    return rows


# ---------------------------------------------------------------- Part B: fixed ISI
def train_isi(seed):
    """RelayNet_DFE_simulation.main's training, unchanged; returns the generator for reuse."""
    rng = np.random.default_rng(seed); z, t = f.train(rng); a = np.ascontiguousarray(z[:, :11])
    models = {'LMS': (f.lms(a, t, f.mu), 0), 'DFE-LMS': (f.lms(z, t, f.mu), 2),
              'DFE-LS': (np.linalg.lstsq(z, t, rcond=None)[0], 2),
              'Linear-LS': (np.linalg.lstsq(a, t, rcond=None)[0], 0)}
    return models, f.fit_mlp(a, t, seed), rng


def isi_trial(rng, s, models, mlp):
    """One test draw of RelayNet_DFE_simulation.main, unchanged; returns per-method counts."""
    x, y = f.data(rng, 100030, s); noise = rng.normal(0, np.sqrt(.5 * 10 ** (-s / 10)), len(x))
    outputs = {k: f.detect(y, w, b) for k, (w, b) in models.items()}
    outputs['Slicer-DF'] = np.where(y >= 0, 1., -1.)
    u = f.mlp_predict(y, mlp); outputs['MLP-hard'] = np.where(u >= 0, 1., -1.)
    outputs['MLP-soft'] = u / np.sqrt(np.mean(u * u))
    res = {}
    for k, p in outputs.items():
        q = np.where(p + noise >= 0, 1., -1.)
        res[k] = (int(np.count_nonzero(np.where(p[SL_B] >= 0, 1., -1.) != x[SL_B])),
                  int(np.count_nonzero(q[SL_B] != x[SL_B])), len(x[SL_B]))
    return res


# ---------------------------------------------------------------- statistics
def unit_means(df, method, unit, col='errors'):
    g = df[df.method == method]
    return (g[col] / g.bits).groupby(g[unit]).mean()


def ci(v):
    v = np.asarray(v, float); h = student_t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return dict(mean=float(v.mean()), low=float(v.mean() - h), high=float(v.mean() + h), n=int(len(v)))


def paired(df, a, b, unit):
    d = unit_means(df, a, unit) - unit_means(df, b, unit)
    out = ci(d.to_numpy()); out['frac_a_lower'] = float((d < 0).mean())
    out['outcome'] = 'DFE lower' if out['high'] < 0 else ('MLP lower' if out['low'] > 0 else 'unresolved')
    return out


# ---------------------------------------------------------------- self-check
def selfcheck(family):
    print('self-check A: composite blocks 50000-50049 at 10 dB against the committed CSVs', flush=True)
    mine = pd.DataFrame([r for b in range(m.B) for r in composite_block(ORIG_A, b, 10, family, None)])
    nt = pd.read_csv(O / 'RelayNet_DFE_NoTraining.csv')
    report = {}
    for mine_name, ref_name in {'Damped DFE (0.3, 0.2)': 'Nominal DFE low taps (20 samples)',
                                'Nominal DFE (0.5, 0.35)': 'Nominal DFE (20 samples)',
                                'No feedback': 'No feedback (20 samples)',
                                'Damped DFE (0.3, 0.2), full block': f'Nominal DFE low taps ({m.N} samples)',
                                'Differential DF': 'Differential DF'}.items():
        a = mine[mine.method == mine_name].sort_values('block').errors.to_numpy()
        b = nt[nt.method == ref_name].sort_values('block').errors.to_numpy()
        if len(b) != m.B or not np.array_equal(a, b):
            sys.exit(f'SELF-CHECK FAILED: {mine_name} does not reproduce {ref_name} exactly')
        report[mine_name] = 'exact'
    raw = pd.read_csv(O / 'RelayNet_Composite_DFE_raw.csv')
    for mine_name, ref_name in {'MLP-IQ hard': 'MLP-IQ hard', 'MLP-IQ soft': 'MLP-IQ soft',
                                'LS DFE (20 samples)': 'Blind warm DFE (20 samples)',
                                'LS DFE (full block)': 'Blind warm DFE (full block)'}.items():
        a = mine[mine.method == mine_name].set_index(['seed', 'block']).errors
        b = raw[raw.method == ref_name].set_index(['seed', 'block']).errors.reindex(a.index)
        if b.isna().any():
            sys.exit(f'SELF-CHECK FAILED: {ref_name} rows missing from the committed CSV')
        diff = (a - b).abs()
        if mine_name.startswith('LS') and diff.max() != 0:
            sys.exit(f'SELF-CHECK FAILED: {mine_name} is a DFE and must match exactly')
        if diff.max() > MLP_TOL:
            sys.exit(f'SELF-CHECK FAILED: {mine_name} differs by {diff.max()} errors in a block')
        report[mine_name] = 'exact' if diff.max() == 0 else f'{int((diff > 0).sum())} rows differ, max {int(diff.max())} errors'
    g = mine[mine.method == 'Genie relay (true bits)']
    report['Genie relay (true bits), 10 dB BER'] = f'{(g.errors / g.bits).mean():.5f} (no committed reference)'

    print('self-check B: fixed ISI at 0 dB, original sequential generators', flush=True)
    ref = pd.read_csv(O / 'RelayNet_DFE_results.csv'); ref = ref[ref.snr_db == 0]
    for seed in f.seeds:
        models, mlp, rng = train_isi(seed)
        tot = {}
        for j in range(10):
            for k, (e1, e2, n) in isi_trial(rng, 0, models, mlp).items():
                t0 = tot.setdefault(k, [0, 0, 0]); t0[0] += e1; t0[1] += e2; t0[2] += n
        for k, (e1, e2, n) in tot.items():
            r = ref[(ref.seed == seed) & (ref.method == k)]
            if len(r) != 1 or (int(r.relay_errors.iloc[0]), int(r.destination_errors.iloc[0]), int(r.bits.iloc[0])) != (e1, e2, n):
                sys.exit(f'SELF-CHECK FAILED: fixed ISI seed {seed} {k} at 0 dB: {(e1, e2, n)} vs committed '
                         f'{r[["relay_errors", "destination_errors", "bits"]].to_numpy().tolist()}')
        report[f'fixed ISI seed {seed}, 0 dB, 7 methods'] = 'exact'
    for k, v in report.items():
        print(f'  {k:45s} {v}')
    return report


# ---------------------------------------------------------------- main
def main():
    torch.set_num_threads(1)
    global FRESH_A, FRESH_B, B_A, B_B, OUT
    print('training family models (5/10/15 dB)', flush=True)
    family = {seed: train_composite(seed, (5, 10, 15)) for seed in m.SEEDS}
    check = selfcheck(family)
    if '--selfcheck' in sys.argv:
        return
    dry = '--dryrun' in sys.argv
    if dry:
        FRESH_A = {0: ORIG_A, 5: ORIG_A}; FRESH_B = {0: 0, 5: 0}; B_A, B_B = 20, 2
        OUT = O / '_dryrun'; OUT.mkdir(exist_ok=True)

    rows = []
    for snr in SNRS:
        print(f'training SNR-matched models at {snr} dB', flush=True)
        matched = {seed: train_composite(seed, (snr, snr, snr)) for seed in m.SEEDS}
        print(f'fresh run A: {B_A} composite blocks at {snr} dB from seed {FRESH_A[snr]}', flush=True)
        for b in range(B_A):
            rows += composite_block(FRESH_A[snr], b, snr, family, matched)
    A = pd.DataFrame(rows); A.to_csv(OUT / 'dfe_low_snr_composite.csv', index=False)

    print('fresh run B: fixed ISI', flush=True)
    rows = []
    for seed in f.seeds:
        models, mlp, _ = train_isi(seed)
        for snr in SNRS:
            for j in range(B_B):
                res = isi_trial(np.random.default_rng(FRESH_B[snr] + j), snr, models, mlp)
                for k, (e1, e2, n) in res.items():
                    rows.append(dict(snr=snr, trial=j, method=k, seed=seed, errors=e2, relay_errors=e1, bits=n))
    B = pd.DataFrame(rows); B.to_csv(OUT / 'dfe_low_snr_isi.csv', index=False)

    res = dict(selfcheck=check, dryrun=dry,
               seeds=dict(part_a={str(s): [FRESH_A[s], FRESH_A[s] + B_A - 1] for s in SNRS},
                          part_b={str(s): [FRESH_B[s], FRESH_B[s] + B_B - 1] for s in SNRS}),
               part_a={}, part_b={})
    comps_a = [('C1', 'LS DFE (20 samples)', 'MLP-IQ hard'), ('C2', 'Damped DFE (0.3, 0.2)', 'MLP-IQ hard'),
               ('C3', 'Matched LS DFE (20 samples)', 'Matched MLP-IQ hard'),
               ('C4', 'Damped DFE (0.3, 0.2)', 'Matched MLP-IQ hard'),
               ('C5a', 'LS DFE (20 samples)', 'MLP-IQ soft'), ('C5b', 'Damped DFE (0.3, 0.2)', 'MLP-IQ soft')]
    diag_a = [('phase window, damped', 'Damped DFE (0.3, 0.2), full block', 'Damped DFE (0.3, 0.2)'),
              ('phase window, LS', 'LS DFE (full block)', 'LS DFE (20 samples)'),
              ('matched minus family, MLP hard', 'Matched MLP-IQ hard', 'MLP-IQ hard'),
              ('matched minus family, LS DFE', 'Matched LS DFE (20 samples)', 'LS DFE (20 samples)'),
              ('damped minus nominal', 'Damped DFE (0.3, 0.2)', 'Nominal DFE (0.5, 0.35)')]
    for snr in SNRS:
        g = A[A.snr == snr]; e = dict(ber={}, relay_ber={}, seed_range={}, comparisons={}, diagnostics={})
        for name in g.method.unique():
            e['ber'][name] = ci(unit_means(g, name, 'block').to_numpy())
            e['relay_ber'][name] = ci(unit_means(g, name, 'block', 'relay_errors').to_numpy())
            per_seed = (g[g.method == name].errors.groupby(g[g.method == name].seed).sum()
                        / g[g.method == name].bits.groupby(g[g.method == name].seed).sum())
            e['seed_range'][name] = [float(per_seed.min()), float(per_seed.max())]
        for key, a_, b_ in comps_a:
            e['comparisons'][key] = dict(a=a_, b=b_, **paired(g, a_, b_, 'block'))
        for key, a_, b_ in diag_a:
            d = paired(g, a_, b_, 'block'); d.pop('outcome'); e['diagnostics'][key] = dict(a=a_, b=b_, **d)
        res['part_a'][str(snr)] = e
    for snr in SNRS:
        g = B[B.snr == snr]; e = dict(ber={}, relay_ber={}, seed_range={}, comparisons={})
        for name in g.method.unique():
            e['ber'][name] = ci(unit_means(g, name, 'trial').to_numpy())
            e['relay_ber'][name] = ci(unit_means(g, name, 'trial', 'relay_errors').to_numpy())
            gg = g[g.method == name]; ps = gg.errors.groupby(gg.seed).sum() / gg.bits.groupby(gg.seed).sum()
            e['seed_range'][name] = [float(ps.min()), float(ps.max())]
        for key, a_, b_ in [('C6a', 'DFE-LS', 'MLP-hard'), ('C6b', 'DFE-LMS', 'MLP-hard')]:
            e['comparisons'][key] = dict(a=a_, b=b_, **paired(g, a_, b_, 'trial'))
        res['part_b'][str(snr)] = e
    (OUT / 'dfe_low_snr_summary.json').write_text(json.dumps(res, indent=1, default=float))
    write_md(res)
    print(json.dumps({s: {k: v['outcome'] for k, v in res['part_a'][s]['comparisons'].items()} for s in res['part_a']}))
    print(json.dumps({s: {k: v['outcome'] for k, v in res['part_b'][s]['comparisons'].items()} for s in res['part_b']}))


def write_md(res):
    f_ = lambda d: f"{d['mean']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}]"
    L = ['# Low-SNR check: 0 dB and 5 dB per hop', '', 'Generated by `dfe_low_snr.py`; do not hand-edit.', '']
    if res['dryrun']:
        L += ['**DRY RUN on original seeds: code test only, not a result.**', '']
    for snr, e in res['part_a'].items():
        lo, hi = res['seeds']['part_a'][snr]
        L += [f'## Channel II (composite), {snr} dB per hop: blocks {lo}-{hi}', '',
              '| Method | Destination BER | 95% interval | Relay BER | Seed range |', '|---|---|---|---|---|']
        for k, v in e['ber'].items():
            sr = e['seed_range'][k]
            L.append(f"| {k} | {v['mean']:.5f} | [{v['low']:.5f}, {v['high']:.5f}] | {e['relay_ber'][k]['mean']:.5f} | "
                     f"{sr[0]:.5f}-{sr[1]:.5f} |")
        L += ['', '| Comparison | Paired difference | Share of blocks a lower | Outcome |', '|---|---|---|---|']
        for k, v in e['comparisons'].items():
            L.append(f"| {k}: {v['a']} − {v['b']} | {f_(v)} | {v['frac_a_lower']:.3f} | {v['outcome']} |")
        for k, v in e['diagnostics'].items():
            L.append(f"| diagnostic, {k}: {v['a']} − {v['b']} | {f_(v)} | {v['frac_a_lower']:.3f} | — |")
        L.append('')
    for snr, e in res['part_b'].items():
        lo, hi = res['seeds']['part_b'][snr]
        L += [f'## Channel I (fixed ISI), {snr} dB per hop: test draws {lo}-{hi}', '',
              '| Method | Destination BER | 95% interval | Relay BER | Seed range |', '|---|---|---|---|---|']
        for k, v in e['ber'].items():
            sr = e['seed_range'][k]
            L.append(f"| {k} | {v['mean']:.5f} | [{v['low']:.5f}, {v['high']:.5f}] | {e['relay_ber'][k]['mean']:.5f} | "
                     f"{sr[0]:.5f}-{sr[1]:.5f} |")
        L += ['', '| Comparison | Paired difference | Share of draws a lower | Outcome |', '|---|---|---|---|']
        for k, v in e['comparisons'].items():
            L.append(f"| {k}: {v['a']} − {v['b']} | {f_(v)} | {v['frac_a_lower']:.3f} | {v['outcome']} |")
        L.append('')
    L += ['Self-check on original draws:', ''] + [f'- {k}: {v}' for k, v in res['selfcheck'].items()]
    (OUT / 'dfe_low_snr_summary.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
