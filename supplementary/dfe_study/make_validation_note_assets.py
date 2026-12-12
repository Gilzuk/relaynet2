"""Figures, tables and in-text numbers for the standalone validation note.

The note ("Fresh-draw validation of the fixed damped DFE") reports the pre-registered run of
validate_damped_dfe.py. Every number it prints comes from this script, which reads only the
committed outputs of that run plus the committed 50-block sweep:

    validation_damped_dfe_composite.csv   Part A, 1,000 fresh composite blocks
    validation_damped_dfe_sweep.csv       Part B, 200 fresh blocks per sweep condition
    validation_damped_dfe_summary.json    intervals and decisions computed by the run
    RelayNet_Robustness_paired.csv        committed 50-block sweep intervals (for comparison)

It recomputes nothing statistical that the run did not already compute, except the per-block
values plotted in Figure 1 (block means over training seeds, as the run's paired test uses).
It writes into validation_note/:

    fig_blocks.pdf   per-block BER, damped DFE vs MLP-IQ hard, and the paired differences
    fig_grid.pdf     diagnostic grid of fixed feedback ratios on the fresh blocks
    fig_sweep.pdf    sweep: fresh 200-block intervals beside the committed 50-block ones
    tab_part_a.tex   Part A BER table
    tab_tests.tex    pre-registered paired tests
    tab_sweep.tex    Part B table
    values.tex       \\newcommand macros for every number quoted in the prose

    python make_validation_note_assets.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
OUT = O / 'validation_note'
DAMPED = 'Damped DFE (0.3, 0.2)'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Serif', 'pdf.fonttype': 42})
SAVE = dict(metadata={'CreationDate': None, 'ModDate': None})
GREY, BLUE, BROWN, TEAL = '#8a8a8a', '#1B4D79', '#9B7040', '#167D79'

# Reference condition of the sweep: it appears once on each of the four axes with identical data.
REF = {('SNR', 10.0), ('Saturation', 1.2), ('Taps', 3.0), ('Uncertainty', 1.0)}
SYMBOL = {'Saturation': 'A', 'Taps': 'L', 'Uncertainty': 'u'}


def cond_label(axis, v):
    """Row label, valid both as LaTeX and as matplotlib mathtext."""
    if (axis, v) in REF:
        return 'Reference'
    val = '\\infty' if np.isinf(v) else f'{v:g}'
    return f'SNR ${val}$ dB' if axis == 'SNR' else f'${SYMBOL[axis]} = {val}$'


def ordered_conditions(part_b):
    """Reference first, then the non-reference rows of each axis in sweep order."""
    ref = next(e for e in part_b if (e['axis'], e['value']) in REF)
    return [ref] + [e for e in part_b if (e['axis'], e['value']) not in REF]


def committed(rp, axis, v, ref):
    """Committed 50-block interval for DFE damped minus `ref`, sign-flipped from the CSV."""
    q = rp[(rp.axis == axis) & (rp.value == v) & (rp.comparison == f'{ref} minus DFE damped')]
    if not len(q):
        return None
    q = q.iloc[0]
    return dict(mean=-q.delta, low=-q.upper, high=-q.lower)


def fig_blocks(A, res):
    A = A.assign(ber=A.errors / A.bits)
    g = A[A.method.isin([DAMPED, 'MLP-IQ hard'])].groupby(['method', 'block']).ber.mean().unstack(0)
    d, mlp = g[DAMPED], g['MLP-IQ hard']
    diff = d - mlp
    h1 = res['H1_damped_minus_mlp_hard']
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.1))
    lim = [0.025, 0.115]
    a.plot(lim, lim, color=GREY, lw=1, ls='--', label='Equal BER')
    a.scatter(mlp, d, s=6, color=BLUE, alpha=.45, lw=0, label='One fresh block')
    a.set(xlim=lim, ylim=lim, xlabel='MLP-IQ hard, block BER', ylabel='Damped DFE, block BER')
    a.set_aspect('equal'); a.legend(fontsize=8, loc='upper left', frameon=False)
    a.set_title('(a) 1,000 fresh blocks', fontsize=10)
    b.hist(diff, bins=40, color=BLUE, alpha=.75)
    b.axvline(0, color='k', lw=1)
    b.axvline(h1['mean'], color=BROWN, lw=1.5, label=f"Mean {h1['mean']:+.4f}".replace('-', '\u2212'))
    b.axvspan(h1['low'], h1['high'], color=BROWN, alpha=.25, label='95% interval')
    b.set(xlabel='Damped DFE $-$ MLP-IQ hard (BER)', ylabel='Blocks')
    b.legend(fontsize=8, frameon=False, loc='upper left')
    b.set_title('(b) Paired differences', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'fig_blocks.pdf', **SAVE); plt.close(fig)
    return diff


def fig_grid(res):
    ber = res['diagnostic_grid']['ber']
    b1 = sorted({float(k.split()[1].split('/')[0]) for k in ber})
    b2 = sorted({float(k.split()[1].split('/')[1]) for k in ber})
    M = np.array([[ber[f'grid {x:.1f}/{y:.1f}'] for x in b1] for y in b2])
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    im = ax.imshow(M, origin='lower', cmap='Blues_r', aspect='auto',
                   norm=matplotlib.colors.LogNorm(vmin=M.min(), vmax=M.max()))
    for i, y in enumerate(b2):
        for j, x in enumerate(b1):
            dark = M[i, j] < np.sqrt(M.min() * M.max())
            ax.text(j, i, f'{M[i, j]:.4f}', ha='center', va='center', fontsize=7.5,
                    color='white' if dark else 'black')
    j, i = b1.index(0.3), b2.index(0.2)
    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=BROWN, lw=2.2))
    ax.set_xticks(range(len(b1)), [f'{x:.1f}' for x in b1])
    ax.set_yticks(range(len(b2)), [f'{y:.1f}' for y in b2])
    ax.set(xlabel=r'$\beta_1$', ylabel=r'$\beta_2$')
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, label='BER, 1,000 fresh blocks')
    fig.tight_layout(); fig.savefig(OUT / 'fig_grid.pdf', **SAVE); plt.close(fig)


def fig_sweep(rows, rp):
    labels = [cond_label(e['axis'], e['value']) for e in rows]
    y = np.arange(len(rows))[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 5.0), sharey=True)
    for ax, ref, title in [(axs[0], 'MLP frozen hard', '(a) Damped DFE $-$ MLP frozen hard'),
                           (axs[1], 'MLP matched hard', '(b) Damped DFE $-$ MLP matched hard')]:
        for yy, e in zip(y, rows):
            old = committed(rp, e['axis'], e['value'], ref)
            new = e.get(ref)
            if old is not None:
                ax.errorbar(old['mean'], yy + .17, xerr=[[old['mean'] - old['low']], [old['high'] - old['mean']]],
                            fmt='o', ms=3.5, color=GREY, lw=1.2, capsize=0)
            if new is not None:
                f = new['fresh']
                ax.errorbar(f['mean'], yy - .17, xerr=[[f['mean'] - f['low']], [f['high'] - f['mean']]],
                            fmt='s', ms=3.5, color=BLUE, lw=1.4, capsize=0)
        ax.axvline(0, color='k', lw=.9)
        ax.set_xscale('symlog', linthresh=1e-3, linscale=.6)
        ax.set_xticks([-0.1, -0.01, -0.001, 0, 0.001, 0.01, 0.1])
        ax.set_xticklabels(['$-10^{-1}$', '$-10^{-2}$', '$-10^{-3}$', '0', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$'],
                           fontsize=8)
        ax.set_xlim(-0.15, 0.15)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis='x', alpha=.25)
        for b in [len(rows) - 1.5, len(rows) - 7.5, len(rows) - 11.5, len(rows) - 14.5]:
            ax.axhline(b, color=GREY, lw=.5, alpha=.6)
    axs[0].set_yticks(y, labels, fontsize=8.5)
    axs[0].set_xlabel('BER difference (negative: DFE lower)', fontsize=9)
    axs[1].set_xlabel('BER difference (negative: DFE lower)', fontsize=9)
    from matplotlib.lines import Line2D
    axs[1].legend([Line2D([], [], color=GREY, marker='o', ms=3.5, lw=1.2),
                   Line2D([], [], color=BLUE, marker='s', ms=3.5, lw=1.4)],
                  ['Committed, 50 blocks', 'Fresh, 200 blocks'],
                  fontsize=8, loc='lower right', frameon=True, framealpha=.9)
    fig.tight_layout(); fig.savefig(OUT / 'fig_sweep.pdf', **SAVE); plt.close(fig)


def interval(d, nd=5):
    return f"${d['mean']:+.{nd}f}$ & $[{d['low']:+.{nd}f},\\,{d['high']:+.{nd}f}]$"


def tables(res, rows, rp):
    pa = res['part_a']
    L = [r'\begin{tabular}{lcc}\toprule', r'Method & BER & 95\% interval\\\midrule']
    names = {DAMPED: r'Damped DFE $(0.3,0.2)$, fixed', 'Nominal DFE (0.5, 0.35)': r'Nominal DFE $(0.5,0.35)$, fixed',
             'No feedback': 'Fixed DFE, no feedback', 'Blind warm DFE (20 samples)': 'LS-trained blind DFE ($Q=20$)',
             'MLP-IQ hard': 'MLP-IQ $22\\to7\\to1$, hard', 'MLP-IQ soft': 'MLP-IQ $22\\to7\\to1$, soft'}
    for k, lab in names.items():
        v = pa[k]
        L.append(f"{lab} & ${v['mean']:.5f}$ & $[{v['low']:.5f},\\,{v['high']:.5f}]$\\\\")
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_part_a.tex').write_text('\n'.join(L) + '\n')

    def row(lab, d, outcome):
        return f"{lab} & {interval(d)} & ${d['frac_blocks_a_lower']:.3f}$ & {outcome}\\\\"
    yes = lambda b: 'supported' if b else 'not supported'
    L = [r'\begin{tabular}{lrccl}\toprule',
         r'Comparison & Mean & 95\% interval & DFE lower & Outcome\\\midrule',
         row(r'H1: damped $-$ MLP-IQ hard', res['H1_damped_minus_mlp_hard'], yes(res['H1_supported'])),
         row(r'H3: damped $-$ nominal $(0.5,0.35)$', res['H3_damped_minus_nominal'], yes(res['H3_supported'])),
         row(r'damped $-$ MLP-IQ soft', res['damped_minus_mlp_soft'], 'not pre-specified'),
         row(r'damped $-$ LS-trained blind DFE', res['damped_minus_blind_warm_ls_dfe'], 'not pre-specified'),
         r'\bottomrule\end{tabular}']
    (OUT / 'tab_tests.tex').write_text('\n'.join(L) + '\n')

    def cell(d):
        if d is None:
            return r'\multicolumn{1}{c}{--}'
        return f"${d['mean'] * 1e3:+.2f}$ $[{d['low'] * 1e3:+.2f},{d['high'] * 1e3:+.2f}]$"

    def pt(d):
        return r'\multicolumn{1}{c}{--}' if d is None else f"${d['mean'] * 1e3:+.2f}$"
    L = [r'\begin{tabular}{lcc ll ll}\toprule',
         r' & \multicolumn{2}{c}{BER, fresh} & \multicolumn{2}{c}{DFE $-$ MLP frozen hard ($\times10^{-3}$)}'
         r' & \multicolumn{2}{c}{DFE $-$ MLP matched hard ($\times10^{-3}$)}\\'
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'Condition & DFE & MLP fr. & Fresh [95\%] & Comm. & Fresh [95\%] & Comm.\\\midrule']
    prev = None
    for e in rows:
        axis = 'Reference' if (e['axis'], e['value']) in REF else e['axis']
        if prev is not None and axis != prev:
            L.append(r'\addlinespace[2pt]')
        prev = axis
        fr, ma = e.get('MLP frozen hard'), e.get('MLP matched hard')
        L.append(' & '.join([cond_label(e['axis'], e['value']), f"${e['dfe_damped']:.5f}$",
                             f"${e['mlp_frozen_hard']:.5f}$",
                             cell(fr['fresh'] if fr else None), pt(committed(rp, e['axis'], e['value'], 'MLP frozen hard')),
                             cell(ma['fresh'] if ma else None), pt(committed(rp, e['axis'], e['value'], 'MLP matched hard'))])
                 + r'\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_sweep.tex').write_text('\n'.join(L) + '\n')


def values(res, rows, diff, A, rp):
    v = {}
    pa = res['part_a']

    def put(name, d, nd=5, signed=False):
        s = '+' if signed else ''
        v[name + 'Mean'] = f"{d['mean']:{s}.{nd}f}"
        v[name + 'Low'] = f"{d['low']:{s}.{nd}f}"
        v[name + 'High'] = f"{d['high']:{s}.{nd}f}"
    put('Damped', pa[DAMPED]); put('Nominal', pa['Nominal DFE (0.5, 0.35)']); put('NoFb', pa['No feedback'])
    put('LsDfe', pa['Blind warm DFE (20 samples)']); put('MlpHard', pa['MLP-IQ hard']); put('MlpSoft', pa['MLP-IQ soft'])
    put('HOne', res['H1_damped_minus_mlp_hard'], signed=True)
    put('HThree', res['H3_damped_minus_nominal'], signed=True)
    put('VsSoft', res['damped_minus_mlp_soft'], signed=True)
    put('VsLs', res['damped_minus_blind_warm_ls_dfe'], signed=True)
    put('Explo', res['H2_exploratory_ber'])
    put('HTwo', res['H2_fresh_minus_exploratory'], signed=True)
    v['HTwoHighPct'] = f"{100 * res['H2_fresh_minus_exploratory']['high'] / res['H2_exploratory_ber']['mean']:.1f}"
    v['HTwoDof'] = f"{res['H2_fresh_minus_exploratory']['dof']:.0f}"
    v['HOneFrac'] = f"{100 * res['H1_damped_minus_mlp_hard']['frac_blocks_a_lower']:.1f}"
    v['VsLsFrac'] = f"{100 * res['damped_minus_blind_warm_ls_dfe']['frac_blocks_a_lower']:.1f}"
    v['NBlocksA'] = f"{A.block.nunique():,}"
    v['NDfeNotLower'] = f"{int((diff >= 0).sum())}"
    v['MaxDiff'] = f"{diff.max():+.5f}"
    v['RatioMlpDfe'] = f"{pa['MLP-IQ hard']['mean'] / pa[DAMPED]['mean']:.2f}"
    g = res['diagnostic_grid']
    v['GridRank'], v['GridSize'] = str(g['rank_of_0_3_0_2']), str(g['size'])
    second = sorted(g['ber'].items(), key=lambda kv: kv[1])[1]
    v['GridSecond'] = second[0].split()[1].replace('/', ', ')
    v['GridSecondBer'] = f'{second[1]:.5f}'
    fr = [e['MLP frozen hard'] for e in rows]
    ma = [e['MLP matched hard'] for e in rows if 'MLP matched hard' in e]
    v['NCond'], v['NMatched'] = str(len(rows)), str(len(ma))
    v['NFrozenAgree'] = str(sum(x['same_sign'] for x in fr))
    v['NMatchedAgree'] = str(sum(x['same_sign'] for x in ma))
    sig = lambda xs, s: sum((x['fresh']['high'] < 0) if s < 0 else (x['fresh']['low'] > 0) for x in xs)
    v['NFrozenDfeSig'], v['NFrozenMlpSig'] = str(sig(fr, -1)), str(sig(fr, +1))
    v['NMatchedDfeSig'], v['NMatchedMlpSig'] = str(sig(ma, -1)), str(sig(ma, +1))
    v['NMatchedInconcl'] = str(len(ma) - sig(ma, -1) - sig(ma, +1))
    v['NFrozenInconcl'] = str(len(fr) - sig(fr, -1) - sig(fr, +1))
    resolved = []
    for e in rows:
        for key, tag in [('MLP frozen hard', 'frozen'), ('MLP matched hard', 'matched')]:
            old = committed(rp, e['axis'], e['value'], key)
            if old is None or key not in e:
                continue
            f = e[key]['fresh']
            if old['low'] <= 0 <= old['high'] and not f['low'] <= 0 <= f['high']:
                resolved.append(f"{cond_label(e['axis'], e['value'])} ({tag})")
    v['NResolved'] = str(len(resolved))
    v['Resolved'] = ' and '.join(resolved) if len(resolved) <= 2 else ', '.join(resolved[:-1]) + ' and ' + resolved[-1]
    ref = rows[0]
    v['RefDfe'], v['RefMlp'] = f"{ref['dfe_damped']:.5f}", f"{ref['mlp_frozen_hard']:.5f}"
    words = {str(i): w for i, w in enumerate('zero one two three four five six seven eight nine ten eleven'.split())}
    L = ['% Generated by make_validation_note_assets.py from the committed validation outputs. Do not hand-edit.']
    for k, val in v.items():
        L.append(f'\\newcommand{{\\v{k}}}{{{val}}}')
        if val in words and k.startswith('N'):
            L.append(f'\\newcommand{{\\w{k}}}{{{words[val]}}}')
    (OUT / 'values.tex').write_text('\n'.join(L) + '\n')


def main():
    OUT.mkdir(exist_ok=True)
    res = json.loads((O / 'validation_damped_dfe_summary.json').read_text())
    A = pd.read_csv(O / 'validation_damped_dfe_composite.csv')
    rp = pd.read_csv(O / 'RelayNet_Robustness_paired.csv')
    rows = ordered_conditions(res['part_b'])
    diff = fig_blocks(A, res)
    fig_grid(res)
    fig_sweep(rows, rp)
    tables(res, rows, rp)
    values(res, rows, diff, A, rp)


if __name__ == '__main__':
    main()
