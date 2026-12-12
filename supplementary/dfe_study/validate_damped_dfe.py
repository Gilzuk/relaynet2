"""Pre-registered validation of the fixed damped DFE (feedback ratios 0.3, 0.2) on fresh draws.

Why this exists
---------------
The damped feedback ratios (beta1, beta2) = (0.3, 0.2) were chosen by looking at the
composite test blocks (seeds 50000-50049), where they gave BER 0.03835 against 0.10177
for the nominal family-mean ratios (0.5, 0.35). The supplement (p. S-5) labels that
number exploratory. This script tests the frozen coefficients on channel realizations
that no earlier script has drawn. No coefficient is changed, fitted or selected here.

This file was committed and pushed BEFORE its fresh-draw part was run, so the
hypotheses, seeds and decision rules below predate the results (see git history).

Fresh seeds (never used by any other script in this folder)
-----------------------------------------------------------
- Part A, composite channel exactly as RelayNet_Composite_DFE.py / RelayNet_DFE_NoTraining.py:
  numpy default_rng(7_000_000 + b), b = 0 .. 999 (1000 blocks x 20,000 DBPSK bits, 10 dB per hop).
- Part B, the robustness sweep exactly as RelayNet_DFE_Robustness.py, all 21 conditions:
  numpy default_rng(8_000_000 + b), b = 0 .. 199 (200 blocks per condition).
Training is unchanged: MLP-IQ and the LS warm DFE use seeds 11/22/33 (Part A); the frozen
MLPs use 101/202/303 and the matched MLP seed 101 (Part B), as in the committed runs.

Hypotheses and decision rules (fixed before the fresh run)
---------------------------------------------------------
Intervals are paired t intervals over blocks after averaging each method over its training
seeds within a block, as in the supplement.
H1 (primary)  Part A: BER(damped DFE 0.3/0.2, 20-sample blind phase) < BER(MLP-IQ hard).
              Supported if the upper 95% bound of the paired difference is below 0.
H2            Part A: selection optimism. Compare the fresh damped-DFE BER with the
              exploratory 50-block value (Welch 95% interval for fresh minus exploratory).
              "No detectable optimism" if that interval includes 0 or lies below 0.
H3            Part A: BER(damped 0.3/0.2) < BER(nominal 0.5/0.35); same rule as H1.
H4            Part B: for every condition, the sign of DFE damped minus MLP frozen hard,
              and of DFE damped minus MLP matched hard, is compared with the committed
              50-block sweep. Reported per condition; no single pass/fail.
Diagnostic    Part A: a grid beta1 in {0.1..0.6}, beta2 in {0.0..0.4} (step 0.1) on the
              fresh blocks, ONLY to show where (0.3, 0.2) ranks. It changes no coefficient
              and no reported comparison.

Self-check
----------
Before the fresh run, the same evaluation code is run on the ORIGINAL seeds and compared
with the committed CSVs: every DFE row must match exactly, and MLP rows to within 2 bit
errors per row (PyTorch training is not bit-reproducible across machines). If a DFE row
differs, the script stops without drawing fresh blocks.

    python validate_damped_dfe.py --selfcheck   # original seeds only
    python validate_damped_dfe.py --dryrun      # whole pipeline on ORIGINAL seeds, few blocks,
                                                # written to _dryrun/ (code test only)
    python validate_damped_dfe.py               # self-check, then the fresh run

Writes validation_damped_dfe_{composite,sweep}.csv and validation_damped_dfe_summary.{json,md}.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t

import RelayNet_Composite_DFE as m
import RelayNet_DFE_Robustness as r

O = Path(__file__).resolve().parent
FRESH_A, B_A = 7_000_000, 1000
FRESH_B, B_B = 8_000_000, 200
ORIG_A, ORIG_B = 50000, 900000
DAMPED, NOMINAL = (0.3, 0.2), (0.5, 0.35)
GRID_B1 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
GRID_B2 = [0.0, 0.1, 0.2, 0.3, 0.4]
MLP_TOL = 2
OUT = O


# ---------------------------------------------------------------- Part A: composite channel
def fixed_dfe(c, h1, h2):
    """RelayNet_DFE_NoTraining.py's fixed DFE, unchanged."""
    h0 = 1 / np.sqrt(1 + h1 * h1 + h2 * h2)
    w = np.zeros(13); w[5] = 1 / h0; w[11:] = [-h1, -h2]
    sh = m.decide(c, w, 1., 1., 5, 2)
    return sh * np.r_[1., sh[:-1]]


def composite_block(seed_base, b, models, grid):
    rng = np.random.default_rng(seed_base + b)
    x, s, y, _ = m.data(rng, m.N, 10)
    noise = rng.normal(0, np.sqrt(.05), m.N); fade = np.sqrt(rng.exponential(1., m.N))
    sl = slice(205, -5); rows = []

    def add(method, u, seed=0):
        u = u / np.sqrt(np.mean(u * u)); out = np.where(u + noise / fade >= 0, 1., -1.)
        rows.append(dict(block=b, method=method, seed=seed,
                         errors=int(np.count_nonzero(out[sl] != x[sl])), bits=len(x[sl])))

    c = m.coh(y, .5 * np.angle(np.sum(y[:20] ** 2)))
    add('Damped DFE (0.3, 0.2)', fixed_dfe(c, *DAMPED))
    add('Nominal DFE (0.5, 0.35)', fixed_dfe(c, *NOMINAL))
    add('No feedback', fixed_dfe(c, 0., 0.))
    a = torch.tensor(m.raw(y), dtype=torch.float32)
    for seed, mod in models.items():
        with torch.no_grad():
            u = mod['MLP-IQ'](a).numpy().ravel()
        add('MLP-IQ soft', u, seed); add('MLP-IQ hard', np.where(u >= 0, 1., -1.), seed)
        sh = m.decide(c, mod['Coherent-DFE-LS'], 1., 1., 5, 2)
        add('Blind warm DFE (20 samples)', sh * np.r_[1., sh[:-1]], seed)
    if grid:
        for b1 in GRID_B1:
            for b2 in GRID_B2:
                add(f'grid {b1:.1f}/{b2:.1f}', fixed_dfe(c, b1, b2))
    return rows


def train_composite():
    torch.set_num_threads(1)
    return {seed: m.train(seed) for seed in m.SEEDS}


# ---------------------------------------------------------------- Part B: robustness sweep
def sweep_eval(cfg, snr, nets, matched, seed_base, n_blocks):
    """RelayNet_DFE_Robustness.evaluate with the block seed as a parameter; body unchanged."""
    A, L, u = cfg; rows = []
    for block in range(n_blocks):
        rng = np.random.default_rng(seed_base + block)
        x, y, p = r.data(rng, r.N, snr, cfg)
        noise = rng.normal(0, np.sqrt(.5 * 10 ** (-snr / 10)), r.N)
        fade = np.sqrt(rng.exponential(1., r.N)); sl = slice(30, -5)
        ph = .5 * np.angle(np.sum(y[:20] ** 2)); z = (y * np.exp(-1j * ph)).real

        def add(name, output, seed=0):
            output = output / np.sqrt(np.mean(output ** 2))
            out = np.where(output + noise / fade >= 0, 1., -1.)
            rows.append(dict(block=block, method=name, seed=seed,
                             errors=int(np.count_nonzero(out[sl] != x[sl])), bits=len(x[sl]), hop1_power=p))

        add('Differential DF', np.where(np.real(y * np.conj(np.r_[0j, y[:-1]])) >= 0, 1., -1.))
        for name, bb in [('DFE midpoint', r.MEAN[:L - 1]), ('DFE damped', r.LOW[:L - 1]),
                         ('DFE fixed two taps', r.LOW[:2])]:
            h0 = 1 / np.sqrt(1 + np.dot(bb, bb)); add(name, r.dfe(z / h0, bb))
        v = torch.tensor(m.raw(y), dtype=torch.float32)
        for seed, net in zip(r.SEEDS, nets):
            with torch.no_grad():
                pred = net(v).numpy().ravel()
            add('MLP frozen soft', pred, seed); add('MLP frozen hard', np.where(pred >= 0, 1., -1.), seed)
        if matched is not None:
            with torch.no_grad():
                pred = matched(v).numpy().ravel()
            add('MLP matched soft', pred, r.SEEDS[0]); add('MLP matched hard', np.where(pred >= 0, 1., -1.), r.SEEDS[0])
    return rows


def sweep_group(args):
    cfg, snrs, seed_base, n_blocks = args
    torch.set_num_threads(1)
    nets = [r.train(r.BASE, s) for s in r.SEEDS]
    matched = None if cfg == r.BASE else r.train(cfg, r.SEEDS[0])
    out = []
    for snr in snrs:
        for row in sweep_eval(cfg, snr, nets, matched, seed_base, n_blocks):
            row.update(saturation=cfg[0], taps=cfg[1], uncertainty=cfg[2], snr=snr); out.append(row)
    print('swept', cfg, flush=True)
    return out


def sweep_groups(seed_base, n_blocks, only_base_10db=False):
    pairs = {}
    for axis, v, c, snr in r.configs():
        if only_base_10db and not (c == r.BASE and snr == 10):
            continue
        pairs.setdefault(c, set()).add(snr)
    return [(c, sorted(s), seed_base, n_blocks) for c, s in pairs.items()]


def label_conditions(df):
    """Attach the sweep's (axis, value) labels; BASE at 10 dB appears under four axes."""
    parts = []
    for axis, v, c, snr in r.configs():
        g = df[(df.saturation == c[0]) & (df.taps == c[1]) & (df.uncertainty == c[2]) & (df.snr == snr)]
        parts.append(g.assign(axis=axis, value=float(v)))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- statistics
def block_means(df, method):
    g = df[df.method == method]
    return (g.errors / g.bits).groupby(g.block).mean()


def ci(v):
    v = np.asarray(v, float); h = student_t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return dict(mean=float(v.mean()), low=float(v.mean() - h), high=float(v.mean() + h), n=int(len(v)))


def paired(df, a, b):
    d = block_means(df, a) - block_means(df, b)
    out = ci(d.to_numpy()); out['frac_blocks_a_lower'] = float((d < 0).mean()); return out


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = student_t.ppf(.975, dof) * np.sqrt(va + vb); d = a.mean() - b.mean()
    return dict(mean=float(d), low=float(d - h), high=float(d + h), dof=float(dof))


# ---------------------------------------------------------------- self-check
def selfcheck(models):
    print('self-check A: composite blocks 50000-50049 against the committed CSVs', flush=True)
    rows = []
    for b in range(m.B):
        rows += composite_block(ORIG_A, b, models, grid=False)
    mine = pd.DataFrame(rows)
    nt = pd.read_csv(O / 'RelayNet_DFE_NoTraining.csv')
    ref_names = {'Damped DFE (0.3, 0.2)': 'Nominal DFE low taps (20 samples)',
                 'Nominal DFE (0.5, 0.35)': 'Nominal DFE (20 samples)', 'No feedback': 'No feedback (20 samples)'}
    report = {}
    for mine_name, ref_name in ref_names.items():
        a = mine[mine.method == mine_name].sort_values('block').errors.to_numpy()
        b = nt[nt.method == ref_name].sort_values('block').errors.to_numpy()
        if not np.array_equal(a, b):
            sys.exit(f'SELF-CHECK FAILED: {mine_name} does not reproduce {ref_name} exactly')
        report[mine_name] = 'exact'
    raw = pd.read_csv(O / 'RelayNet_Composite_DFE_raw.csv')
    for name in ['MLP-IQ hard', 'MLP-IQ soft', 'Blind warm DFE (20 samples)']:
        a = mine[mine.method == name].set_index(['seed', 'block']).errors
        b = raw[raw.method == name].set_index(['seed', 'block']).errors.reindex(a.index)
        diff = (a - b).abs()
        if name.startswith('Blind') and diff.max() != 0:
            sys.exit(f'SELF-CHECK FAILED: {name} is a DFE and must match exactly')
        if diff.max() > MLP_TOL:
            sys.exit(f'SELF-CHECK FAILED: {name} differs by {diff.max()} errors in a block')
        report[name] = 'exact' if diff.max() == 0 else f'{int((diff > 0).sum())} rows differ, max {int(diff.max())} errors'
    print('self-check B: robustness BASE, 10 dB, blocks 900000-900049', flush=True)
    rows = sweep_group((r.BASE, [10], ORIG_B, r.B))
    mine = pd.DataFrame(rows)
    rr = pd.read_csv(O / 'RelayNet_Robustness_raw.csv')
    rr = rr[(rr.axis == 'SNR') & (rr.value == 10)]
    for name in ['Differential DF', 'DFE midpoint', 'DFE damped', 'DFE fixed two taps', 'MLP frozen hard', 'MLP frozen soft']:
        a = mine[mine.method == name].set_index(['seed', 'block']).errors
        b = rr[rr.method == name].set_index(['seed', 'block']).errors.reindex(a.index)
        diff = (a - b).abs()
        if not name.startswith('MLP') and diff.max() != 0:
            sys.exit(f'SELF-CHECK FAILED: sweep {name} does not reproduce exactly')
        if diff.max() > MLP_TOL:
            sys.exit(f'SELF-CHECK FAILED: sweep {name} differs by {diff.max()} errors in a block')
        report['sweep ' + name] = 'exact' if diff.max() == 0 else f'{int((diff > 0).sum())} rows differ, max {int(diff.max())} errors'
    for k, v in report.items():
        print(f'  {k:40s} {v}')
    return report


# ---------------------------------------------------------------- main
def main():
    torch.set_num_threads(1)
    models = train_composite()
    check = selfcheck(models)
    if '--selfcheck' in sys.argv:
        return
    global FRESH_A, B_A, FRESH_B, B_B, OUT
    if '--dryrun' in sys.argv:
        FRESH_A, B_A, FRESH_B, B_B = ORIG_A, 20, ORIG_B, 10
        OUT = O / '_dryrun'; OUT.mkdir(exist_ok=True)
    print(f'fresh run A: {B_A} composite blocks from seed {FRESH_A}', flush=True)
    rows = []
    for b in range(B_A):
        rows += composite_block(FRESH_A, b, models, grid=True)
    A = pd.DataFrame(rows); A.to_csv(OUT / 'validation_damped_dfe_composite.csv', index=False)

    print(f'fresh run B: 21 conditions x {B_B} blocks from seed {FRESH_B}', flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        parts = list(ex.map(sweep_group, sweep_groups(FRESH_B, B_B)))
    S = pd.DataFrame([row for p in parts for row in p]); S.to_csv(OUT / 'validation_damped_dfe_sweep.csv', index=False)

    damped = 'Damped DFE (0.3, 0.2)'
    nt = pd.read_csv(O / 'RelayNet_DFE_NoTraining.csv')
    explo = (nt[nt.method == 'Nominal DFE low taps (20 samples)'].errors / nt[nt.method == 'Nominal DFE low taps (20 samples)'].bits).to_numpy()
    res = dict(selfcheck=check, seeds=dict(part_a=[FRESH_A, FRESH_A + B_A - 1], part_b=[FRESH_B, FRESH_B + B_B - 1]),
               part_a={}, part_b=[])
    for name in [damped, 'Nominal DFE (0.5, 0.35)', 'No feedback', 'Blind warm DFE (20 samples)', 'MLP-IQ hard', 'MLP-IQ soft']:
        res['part_a'][name] = ci(block_means(A, name).to_numpy())
    res['H1_damped_minus_mlp_hard'] = paired(A, damped, 'MLP-IQ hard')
    res['H1_supported'] = res['H1_damped_minus_mlp_hard']['high'] < 0
    res['damped_minus_mlp_soft'] = paired(A, damped, 'MLP-IQ soft')
    res['damped_minus_blind_warm_ls_dfe'] = paired(A, damped, 'Blind warm DFE (20 samples)')
    res['H2_exploratory_ber'] = ci(explo)
    res['H2_fresh_minus_exploratory'] = welch(block_means(A, damped).to_numpy(), explo)
    res['H2_no_detectable_optimism'] = res['H2_fresh_minus_exploratory']['low'] <= 0
    res['H3_damped_minus_nominal'] = paired(A, damped, 'Nominal DFE (0.5, 0.35)')
    res['H3_supported'] = res['H3_damped_minus_nominal']['high'] < 0
    grid = {k: float(block_means(A, k).mean()) for k in A.method.unique() if k.startswith('grid ')}
    order = sorted(grid, key=grid.get)
    res['diagnostic_grid'] = dict(ber=grid, rank_of_0_3_0_2=order.index('grid 0.3/0.2') + 1, size=len(order),
                                  best=order[0], best_ber=grid[order[0]])

    S = label_conditions(S)
    rp = pd.read_csv(O / 'RelayNet_Robustness_paired.csv')
    for (axis, v), g in S.groupby(['axis', 'value'], sort=False):
        entry = dict(axis=axis, value=v, dfe_damped=ci(block_means(g, 'DFE damped').to_numpy())['mean'],
                     mlp_frozen_hard=ci(block_means(g, 'MLP frozen hard').to_numpy())['mean'])
        for ref in ['MLP frozen hard', 'MLP matched hard']:
            if ref not in g.method.unique():
                continue
            p = paired(g, 'DFE damped', ref)
            old = rp[(rp.axis == axis) & (rp.value == v) & (rp.comparison == f'{ref} minus DFE damped')]
            old_delta = float(-old.delta.iloc[0]) if len(old) else None
            entry[ref] = dict(fresh=p, committed_delta=old_delta,
                              same_sign=None if old_delta is None else bool(np.sign(old_delta) == np.sign(p['mean'])))
        res['part_b'].append(entry)
    (OUT / 'validation_damped_dfe_summary.json').write_text(json.dumps(res, indent=1, default=float))
    write_md(res)
    print(json.dumps({k: res[k] for k in ['H1_supported', 'H2_no_detectable_optimism', 'H3_supported']}))


def write_md(res):
    f = lambda d: f"{d['mean']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}]"
    L = ['# Damped DFE (0.3, 0.2): fresh-draw validation', '',
         'Generated by `validate_damped_dfe.py`; do not hand-edit.', '',
         f"Part A: {B_A} fresh composite blocks (seeds {FRESH_A}-{FRESH_A + B_A - 1}), 10 dB per hop, 19,790 scored bits each.", '',
         '| Method | BER | 95% interval |', '|---|---|---|']
    for k, v in res['part_a'].items():
        L.append(f"| {k} | {v['mean']:.5f} | [{v['low']:.5f}, {v['high']:.5f}] |")
    L += ['', '| Test | Paired difference (BER) | Blocks where damped DFE lower | Outcome |', '|---|---|---|---|',
          f"| H1 damped − MLP-IQ hard | {f(res['H1_damped_minus_mlp_hard'])} | {res['H1_damped_minus_mlp_hard']['frac_blocks_a_lower']:.3f} | {'supported' if res['H1_supported'] else 'NOT supported'} |",
          f"| damped − MLP-IQ soft | {f(res['damped_minus_mlp_soft'])} | {res['damped_minus_mlp_soft']['frac_blocks_a_lower']:.3f} | — |",
          f"| damped − LS-trained blind warm DFE | {f(res['damped_minus_blind_warm_ls_dfe'])} | {res['damped_minus_blind_warm_ls_dfe']['frac_blocks_a_lower']:.3f} | — |",
          f"| H3 damped − nominal (0.5, 0.35) | {f(res['H3_damped_minus_nominal'])} | {res['H3_damped_minus_nominal']['frac_blocks_a_lower']:.3f} | {'supported' if res['H3_supported'] else 'NOT supported'} |",
          '', f"H2 selection optimism: exploratory BER {res['H2_exploratory_ber']['mean']:.5f} (50 original blocks); "
          f"fresh minus exploratory {f(res['H2_fresh_minus_exploratory'])} (Welch). "
          f"{'No detectable optimism.' if res['H2_no_detectable_optimism'] else 'Optimism detected: the exploratory value is too low.'}", '',
          f"Diagnostic grid (not used to change anything): (0.3, 0.2) ranks {res['diagnostic_grid']['rank_of_0_3_0_2']} of "
          f"{res['diagnostic_grid']['size']}; best grid point {res['diagnostic_grid']['best']} at {res['diagnostic_grid']['best_ber']:.5f}.", '',
          f"Part B: robustness sweep, {B_B} fresh blocks per condition (seeds {FRESH_B}-{FRESH_B + B_B - 1}).", '',
          '| Condition | DFE damped | MLP frozen hard | damped − frozen hard (fresh) | committed sign agrees | damped − matched hard (fresh) | committed sign agrees |',
          '|---|---|---|---|---|---|---|']
    for e in res['part_b']:
        fr = e.get('MLP frozen hard'); ma = e.get('MLP matched hard')
        L.append(f"| {e['axis']} = {e['value']:g} | {e['dfe_damped']:.5f} | {e['mlp_frozen_hard']:.5f} | "
                 f"{f(fr['fresh'])} | {fr['same_sign']} | "
                 f"{f(ma['fresh']) if ma else '—'} | {ma['same_sign'] if ma else '—'} |")
    (OUT / 'validation_damped_dfe_summary.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
