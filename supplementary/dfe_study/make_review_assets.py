"""Tables, figure and in-text numbers for the review checks, as quoted by the IEEE paper.

Reads only committed outputs:
    review_checks_part_r.csv, review_checks_part_s.csv, review_checks_summary.json   (review_checks.py)
    validation_damped_dfe_summary.json   (fixed-nominal-SNR saturation rows, 200 fresh blocks per A)
and recomputes no statistic those runs did not compute, apart from block counts and the arithmetic
counts, which follow from the detector dimensions (conventions of make_paper_assets.complexity).
Writes into paper/:
    review_values.tex          \\rv... macros
    tab_review_composite.tex   1000 validation blocks: relay and destination BER, cost
    tab_review_saturation.tex  saturation at fixed nominal and at fixed effective SNR
    fig_review_relay.pdf       relay BER (and destination BER) per detector on the 1000 blocks

    python make_review_assets.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
OUT = O / 'paper'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Serif', 'pdf.fonttype': 42})
SAVE = dict(metadata={'CreationDate': None, 'ModDate': None})

# Arithmetic per symbol, conventions of make_paper_assets.complexity: projection onto the phase axis 2,
# a W->H->1 network W*H + H, differential product 1.
PROJ, DIFF = 2, 1
MULT = {'MLP-IQ hard': 22 * 7 + 7, 'MLP-IQ soft': 22 * 7 + 7,
        'PC-MLP': PROJ + 11 * 14 + 14 + DIFF, 'PC-MLP + feedback': PROJ + 13 * 12 + 12 + DIFF,
        'Blind warm DFE (20 samples)': PROJ + 13 + DIFF, 'Damped DFE (0.3, 0.2)': PROJ + 1 + 2 + DIFF,
        'Analytic DFE': PROJ + 2 + DIFF, 'First-order DFE': PROJ + 2 + DIFF,
        'Nominal DFE (0.5, 0.35)': PROJ + 1 + 2 + DIFF, 'No feedback': PROJ + 1 + DIFF}
PARAMS = {'PC-MLP': 11 * 14 + 14, 'PC-MLP + feedback': 13 * 12 + 12}

ROWS = [  # (method in the CSV, label, group)
    ('MLP-IQ hard', r'MLP-IQ, raw I/Q, hard', 'learned'),
    ('MLP-IQ soft', r'MLP-IQ, raw I/Q, soft', 'learned'),
    ('PC-MLP', r'PC-MLP, blind phase', 'learned'),
    ('PC-MLP + feedback', r'PC-MLP + feedback', 'learned'),
    ('No feedback', r'Linear, no feedback', 'family'),
    ('Nominal DFE (0.5, 0.35)', r'DFE, linear midpoint taps', 'family'),
    ('Damped DFE (0.3, 0.2)', r'DFE, fixed ratios $(0.3,0.2)$', 'family'),
    ('First-order DFE', r'DFE, first-order threshold', 'family'),
    ('Analytic DFE', r'DFE, analytic threshold', 'family'),
    ('Blind warm DFE (20 samples)', r'DFE, LS-trained', 'family'),
    ('Oracle linear DFE', r'Linear DFE, exact taps', 'oracle'),
    ('Oracle nonlinear DFE, blind phase', r'Nonlinear DFE, exact taps', 'oracle'),
    ('Oracle nonlinear DFE', r'Nonlinear DFE, exact taps, phase', 'oracle'),
    ('Oracle MLSE', r'MLSE', 'oracle'),
    ('Oracle bit-MAP BCJR', r'Bit-MAP BCJR', 'oracle'),
    ('Ideal relay', r'Ideal relay ($P_R=0$)', 'ref'),
]


def f5(x):
    return f'{x:.5f}'


def sgn5(x):
    return f'{x:+.5f}'.replace('-', '$-$').replace('+', '$+$')


def block_means(df, col='ber'):
    return df.groupby(['method', 'block'])[col].mean().unstack(0)


def main():
    res = json.loads((O / 'review_checks_summary.json').read_text())
    val = json.loads((O / 'validation_damped_dfe_summary.json').read_text())
    R = pd.read_csv(O / 'review_checks_part_r.csv')
    R['ber'] = R.errors / R.bits; R['rber'] = R.relay_errors / R.bits
    B = block_means(R); RB = block_means(R[R.relay_errors >= 0], 'rber')
    nb = len(B); ref = B['MLP-IQ hard']; v = {}

    # ---------------------------------------------------------------- macros, Part R
    names = {'MLP-IQ hard': 'MlpHard', 'MLP-IQ soft': 'MlpSoft', 'PC-MLP': 'Pc', 'PC-MLP + feedback': 'PcFb',
             'No feedback': 'NoFb', 'Nominal DFE (0.5, 0.35)': 'Nominal', 'Damped DFE (0.3, 0.2)': 'Damped',
             'First-order DFE': 'First', 'Analytic DFE': 'Analytic', 'Blind warm DFE (20 samples)': 'Ls',
             'Oracle linear DFE': 'OrLin', 'Oracle nonlinear DFE, blind phase': 'OrNlBlind',
             'Oracle nonlinear DFE': 'OrNl', 'Oracle MLSE': 'OrMlse', 'Oracle bit-MAP BCJR': 'OrMap',
             'Ideal relay': 'Ideal'}
    for meth, key in names.items():
        e = res['part_r'][meth]
        v[f'rv{key}'] = f5(e['destination']['mean'])
        if 'relay' in e:
            v[f'rv{key}Relay'] = f5(e['relay']['mean'])
        if meth in MULT:
            v[f'rv{key}Mult'] = str(MULT[meth])
        if meth != 'MLP-IQ hard':
            v[f'rv{key}Beats'] = str(int((B[meth] < ref).sum()))
    v['rvBlocks'] = str(nb)
    v['rvPTwoTheory'] = f5(res['P2_theory_10dB'])
    # closed-form BER of a hard +-1 relay output over the compensated Rayleigh BPSK hop (noise var 1/(2 gamma))
    for snr, key in [(0, 'Zero'), (5, 'Five'), (10, 'Ten'), (15, 'Fifteen'), (20, 'Twenty')]:
        g = 10 ** (snr / 10); v[f'rvPTwo{key}'] = f5(.5 * (1 - math.sqrt(g / (1 + g))))
    assert abs(float(v['rvPTwoTen']) - res['P2_theory_10dB']) < 5e-6
    c = res['coefficients']
    for k, key in [('analytic', 'Analytic'), ('first_order', 'First'), ('damped_on_z', 'Damped'), ('linear_midpoint', 'Lin')]:
        v[f'rvC{key}One'], v[f'rvC{key}Two'] = f'{c[k][0]:.3f}', f'{c[k][1]:.3f}'
    h0 = 1 / math.sqrt(1 + .5 ** 2 + .35 ** 2)
    v['rvHZero'] = f'{h0:.3f}'; v['rvSlope'] = f'{(1 + (h0 / 1.2) ** 2) ** -1.5:.3f}'
    v['rvRatioAnalyticOne'] = f"{c['analytic'][0] / c['linear_midpoint'][0]:.2f}"
    v['rvRatioAnalyticTwo'] = f"{c['analytic'][1] / c['linear_midpoint'][1]:.2f}"
    v['rvRatioDampedOne'] = f"{c['damped_on_z'][0] / c['linear_midpoint'][0]:.2f}"
    v['rvRatioDampedTwo'] = f"{c['damped_on_z'][1] / c['linear_midpoint'][1]:.2f}"
    relay_ratio = res['part_r']['MLP-IQ hard']['relay']['mean'] / res['part_r']['Damped DFE (0.3, 0.2)']['relay']['mean']
    dest_ratio = res['part_r']['MLP-IQ hard']['destination']['mean'] / res['part_r']['Damped DFE (0.3, 0.2)']['destination']['mean']
    v['rvRelayRatio'], v['rvDestRatio'] = f'{relay_ratio:.2f}', f'{dest_ratio:.2f}'
    ls_ratio = res['part_r']['MLP-IQ hard']['relay']['mean'] / res['part_r']['Blind warm DFE (20 samples)']['relay']['mean']
    v['rvRelayRatioLs'] = f'{ls_ratio:.2f}'
    d = res['descriptive']
    for k, key in [('analytic_minus_damped', 'AnaDamp'), ('first_order_minus_damped', 'FirstDamp'),
                   ('ls_dfe_minus_mlp_hard', 'LsMlp'), ('damped_minus_mlp_hard', 'DampMlp'),
                   ('pc_mlp_minus_mlp_hard', 'PcMlp'), ('pc_mlp_fb_minus_mlp_hard', 'PcFbMlp'),
                   ('oracle_bcjr_minus_ls_dfe', 'MapLs'), ('oracle_nl_dfe_blind_minus_analytic', 'NlAna')]:
        v[f'rvD{key}'], v[f'rvD{key}Lo'], v[f'rvD{key}Hi'] = sgn5(d[k]['mean']), sgn5(d[k]['low']), sgn5(d[k]['high'])
    rel_gain = lambda a: f"{100 * (1 - res['part_r'][a]['destination']['mean'] / res['part_r']['MLP-IQ hard']['destination']['mean']):.1f}"
    v['rvGainDamped'], v['rvGainLs'], v['rvGainAnalytic'] = rel_gain('Damped DFE (0.3, 0.2)'), rel_gain('Blind warm DFE (20 samples)'), rel_gain('Analytic DFE')
    # share of the MLP-IQ deficit to the LS DFE recovered by phase compensation
    gap = res['part_r']['MLP-IQ hard']['destination']['mean'] - res['part_r']['Blind warm DFE (20 samples)']['destination']['mean']
    v['rvPcRecovered'] = f"{100 * (res['part_r']['MLP-IQ hard']['destination']['mean'] - res['part_r']['PC-MLP']['destination']['mean']) / gap:.0f}"
    seeds = R[R.method.isin(['PC-MLP', 'PC-MLP + feedback'])].groupby(['method', 'seed']).ber.mean()
    v['rvPcSeedLo'], v['rvPcSeedHi'] = f5(seeds['PC-MLP'].min()), f5(seeds['PC-MLP'].max())
    v['rvPcFbSeedLo'], v['rvPcFbSeedHi'] = f5(seeds['PC-MLP + feedback'].min()), f5(seeds['PC-MLP + feedback'].max())
    v['rvPcParams'], v['rvPcFbParams'] = str(PARAMS['PC-MLP']), str(PARAMS['PC-MLP + feedback'])
    # seed-paired: each PC-MLP + feedback against the LS DFE fitted to the same training draws
    pair = []
    for sd in sorted(R.seed[R.method == 'PC-MLP + feedback'].unique()):
        g = R[R.seed == sd].pivot_table(index='block', columns='method', values='ber')
        pair.append(g['PC-MLP + feedback'] - g['Blind warm DFE (20 samples)'])
    pm = [x.mean() for x in pair]
    assert all(x < 0 for x in pm)
    v['rvPairMin'], v['rvPairMax'] = f'{min(abs(x) for x in pm):.5f}', f'{max(abs(x) for x in pm):.5f}'
    v['rvPairSeeds'] = str(len(pm))
    T = res['tests']
    word = dict(zip('123456789', ['One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))
    for k in T:
        e = T[k]; w = word[k[1:]]
        v[f'rvT{w}'], v[f'rvT{w}Lo'], v[f'rvT{w}Hi'] = sgn5(e['mean']), sgn5(e['low']), sgn5(e['high'])
        p = e['p_holm']
        v[f'rvT{w}P'] = r'$<10^{-10}$' if p < 1e-10 else (f'{p:.2g}' if p < 1 else '1')
    v['rvTSupported'] = str(sum(T[k]['supported'] for k in T)); v['rvTCount'] = str(len(T))

    # ---------------------------------------------------------------- macros, Part S
    S = res['part_s']
    for A, key in [('0.45', 'A'), ('0.7', 'B'), ('1.2', 'C'), ('2.4', 'D'), ('inf', 'E')]:
        e = S[A]; b = e['ber']
        v[f'rvS{key}Nom'] = f"{e['hop1_nominal_snr']:.2f}"
        for meth, mk in [('DFE damped', 'Damped'), ('DFE midpoint', 'Mid'), ('Nonlinear DFE midpoint', 'Nl'),
                         ('MLP frozen hard', 'Frozen'), ('MLP retrained hard', 'Retr')]:
            v[f'rvS{key}{mk}'] = f5(b[meth]['mean'])
        for dk, dn in [('retrained_minus_damped', 'RD'), ('nonlinear_minus_retrained', 'NR')]:
            v[f'rvS{key}{dn}'], v[f'rvS{key}{dn}Lo'], v[f'rvS{key}{dn}Hi'] = sgn5(e[dk]['mean']), sgn5(e[dk]['low']), sgn5(e[dk]['high'])

    # fixed nominal SNR: validation Part B (200 fresh blocks); its rows hold damped minus matched (retrained, one seed)
    nominal = {}
    for row in val['part_b']:
        if row['axis'] == 'Saturation':
            key = 'inf' if (isinstance(row['value'], str) or math.isinf(float(row['value']))) else f"{float(row['value']):g}"
            nominal[key] = row
    eff_nominal = {'0.45': 1.09, '0.7': 3.96, '1.2': 6.71, '2.4': 8.83, 'inf': 10.0}  # reported by the sweep (tab_saturation.tex)

    # ---------------------------------------------------------------- table: composite, 1000 blocks
    L = [r'\begin{tabular}{@{}lccrr@{}}\toprule',
         r'Detector & Relay BER & Destination BER & Mult. & Below MLP\\\midrule']
    heads = {'learned': r'\multicolumn{5}{@{}l}{\emph{Learned, family training data}}\\',
             'family': r'\multicolumn{5}{@{}l}{\emph{Model-based, family knowledge}}\\',
             'oracle': r'\multicolumn{5}{@{}l}{\emph{Privileged: each block\textquotesingle s taps, $A$, $\sigma^2$ (and phase where stated)}}\\',
             'ref': r'\multicolumn{5}{@{}l}{\emph{Reference}}\\'}
    last = None
    for meth, label, grp in ROWS:
        if grp != last:
            if last is not None:
                L.append(r'\addlinespace[2pt]')
            L.append(heads[grp]); last = grp
        e = res['part_r'][meth]; dd = e['destination']
        rel = f5(e['relay']['mean']) if 'relay' in e else '--'
        dest = f"{f5(dd['mean'])} $\\pm${(dd['high'] - dd['low']) / 2:.5f}"
        mult = str(MULT.get(meth, '--'))
        beats = '--' if meth == 'MLP-IQ hard' else f"{int((B[meth] < ref).sum())}"
        L.append(f'{label} & {rel} & {dest} & {mult} & {beats}\\\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_review_composite.tex').write_text('\n'.join(L) + '\n')

    # ---------------------------------------------------------------- table: saturation
    L = [r'\begin{tabular}{@{}l rccc rcccccc@{}}\toprule',
         r' & \multicolumn{4}{c}{Fixed nominal hop-1 SNR 10~dB (one network)} & \multicolumn{7}{c}{Fixed effective hop-1 SNR 10~dB (three networks)}\\\cmidrule(lr){2-5}\cmidrule(l){6-12}',
         r'$A$ & Eff. & Fixed DFE & MLP & MLP $-$ fixed & Nominal & Fixed DFE & Nonlinear DFE & MLP & MLP $-$ fixed & '
         r'Nonlinear $-$ MLP & 95\% interval\\\midrule']
    for A, key in [('0.45', 'A'), ('0.7', 'B'), ('1.2', 'C'), ('2.4', 'D'), ('inf', 'E')]:
        e = S[A]; b = e['ber']; row = nominal[A]
        if A == '1.2':                      # the base MLP is the network trained for A = 1.2
            mlp_nom, dnom = row['mlp_frozen_hard'], sgn5(row['mlp_frozen_hard'] - row['dfe_damped'])
        else:
            q = row['MLP matched hard']['fresh']; mlp_nom, dnom = row['dfe_damped'] - q['mean'], sgn5(-q['mean'])
        rd, nr = e['retrained_minus_damped'], e['nonlinear_minus_retrained']
        Alab = r'$\infty$' if A == 'inf' else A
        L.append(f"{Alab} & {eff_nominal[A]:.2f} & {f5(row['dfe_damped'])} & {f5(mlp_nom)} & {dnom} & "
                 f"{e['hop1_nominal_snr']:.2f} & {f5(b['DFE damped']['mean'])} & {f5(b['Nonlinear DFE midpoint']['mean'])} & "
                 f"{f5(b['MLP retrained hard']['mean'])} & {sgn5(rd['mean'])} & {sgn5(nr['mean'])} & "
                 f"[{sgn5(nr['low'])}, {sgn5(nr['high'])}]\\\\")
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_review_saturation.tex').write_text('\n'.join(L) + '\n')
    for A, key in [('0.45', 'A'), ('0.7', 'B'), ('2.4', 'D'), ('inf', 'E')]:
        v[f'rvN{key}RD'] = sgn5(-nominal[A]['MLP matched hard']['fresh']['mean'])

    # ---------------------------------------------------------------- figure: relay BER per detector
    bars = [('Oracle linear DFE', 'Linear DFE, exact taps', 'oracle'),
            ('MLP-IQ hard', 'MLP-IQ, raw I/Q', 'learned'),
            ('PC-MLP', 'PC-MLP, blind phase', 'learned'),
            ('Damped DFE (0.3, 0.2)', 'DFE, fixed ratios', 'family'),
            ('Analytic DFE', 'DFE, analytic threshold', 'family'),
            ('Blind warm DFE (20 samples)', 'DFE, LS-trained', 'family'),
            ('PC-MLP + feedback', 'PC-MLP + feedback', 'learned'),
            ('Oracle nonlinear DFE, blind phase', 'Nonlinear DFE, exact taps', 'oracle'),
            ('Oracle bit-MAP BCJR', 'Bit-MAP BCJR', 'oracle')]
    col = {'learned': '#9B7040', 'family': '#1B4D79', 'oracle': '#167D79'}
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    for i, (meth, label, grp) in enumerate(bars):
        e = res['part_r'][meth]; y = len(bars) - 1 - i
        ax.barh(y, e['relay']['mean'], color=col[grp], height=.62)
        mult = MULT.get(meth)
        ax.text(e['relay']['mean'] + .0012, y, f"{e['destination']['mean']:.4f}", va='center', fontsize=6.8, color='#333333')
        ax.text(-.0012, y, label + (f' ({mult})' if mult else ''), va='center', ha='right', fontsize=7)
    ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlim(0, .098); ax.set_xlabel('Relay BER $P_R$ (hop 1); destination BER at bar end', fontsize=7.5)
    ax.tick_params(axis='x', labelsize=7); ax.grid(True, axis='x', alpha=.25)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col['learned'], label='learned'), Patch(color=col['family'], label='model-based, family'),
                       Patch(color=col['oracle'], label='privileged (exact taps)')], fontsize=6.3, loc='lower right', frameon=False)
    fig.savefig(OUT / 'fig_review_relay.pdf', bbox_inches='tight', pad_inches=.02, **SAVE); plt.close(fig)

    # ---------------------------------------------------------------- write macros
    def tex_key(k):
        assert not any(ch.isdigit() for ch in k), k
        return k
    lines = ['% Generated by make_review_assets.py from review_checks outputs; do not hand-edit.']
    for k, val_ in v.items():
        lines.append(f'\\newcommand{{\\{tex_key(k)}}}{{{val_}}}')
    (OUT / 'review_values.tex').write_text('\n'.join(lines) + '\n')
    print(f'{len(v)} macros; tables and figure written')


if __name__ == '__main__':
    main()
