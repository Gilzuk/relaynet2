"""Figures, tables and in-text numbers for the standalone DFE paper.

The paper ("Decision-feedback equalizers versus a learned two-hop relay on channels with memory")
reports the DFE study and its pre-registered fresh-draw validation as one self-contained text that
starts where the M.Sc. thesis ended. Every number it prints comes from this script, which reads
only committed outputs of the study:

    RelayNet_DFE_summary.csv              fixed three-tap ISI channel
    RelayNet_Composite_DFE_summary.csv    random composite channel, pilot-free and pilot-based
    RelayNet_Composite_DFE_paired.csv     paired block-level intervals for the composite run
    RelayNet_DFE_NoTraining.csv           fixed-coefficient DFE on the 50 development blocks
    RelayNet_Robustness_summary.csv       sensitivity sweep, 50 blocks per condition
    RelayNet_Robustness_paired.csv        paired intervals for the sweep
    validation_damped_dfe_composite.csv   pre-registered test, 1,000 fresh composite blocks
    validation_damped_dfe_summary.json    intervals and decisions computed by that run
    dfe_low_snr_summary.json              0 dB / 5 dB check: BERs, intervals and decisions of that run

It recomputes no statistic the runs did not already compute, apart from the per-block values in
fig_blocks.pdf (block means over training seeds, as the paired test uses), the arithmetic counts,
which follow from the network and filter dimensions, and the closed-form BPSK error rate on the
compensated Rayleigh hop, which it checks against the low-SNR run's genie relay. It writes into paper/:

    fig_fixed_isi.pdf  fig_pilots.pdf  fig_sensitivity.pdf  fig_blocks.pdf  fig_sweep.pdf
    tab_fixed_isi.tex  tab_composite_free.tex  tab_composite_pilots.tex  tab_fresh.tex
    tab_tests.tex  tab_saturation.tex  tab_low_snr.tex  tab_low_snr_tests.tex  tab_complexity.tex
    values.tex         \\v... macros, the validation note's own definitions (same code)
    paper_values.tex   \\pv... macros for every other number quoted in the prose

    python make_paper_assets.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import make_validation_note_assets as V

O = Path(__file__).resolve().parent
OUT = O / 'paper'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
SAVE = dict(metadata={'CreationDate': None, 'ModDate': None})
GREY, BLUE, BROWN, TEAL, PLUM = '#8a8a8a', '#155db1', '#bb4e12', '#167D79', '#8F4866'  # blue/orange shared with the IEEE paper's other figures

# Architectures (Sections 3 and 6 of the paper); the counts below are arithmetic from these.
W_ISI, H_ISI = 11, 13          # fixed-ISI MLP: 11 real inputs, 13 tanh hidden units, 1 tanh output
W_IQ, H_IQ = 22, 7             # composite MLP-IQ: 11 complex samples as 22 reals, 7 hidden units
FF, FB = 11, 2                 # trained DFE: 11 feed-forward and 2 feedback coefficients
W_PC, H_PC = 11, 14            # PC-MLP: 11 phase-compensated real inputs, 14 tanh units, bias-free
W_PF, H_PF = FF + FB, 12       # PC-MLP + feedback (= the learned DFE of Study D2), bias-free
L_VIT = 3                      # Study D2 nonlinear Viterbi: three taps, BPSK, 2**(L-1) = 4 states

ISI = [('Slicer-DF', 'Symbol-wise DF'), ('Linear-LS', 'Linear LS'), ('LMS', 'Linear LMS'),
       ('MLP-soft', 'MLP, soft'), ('MLP-hard', 'MLP, hard'), ('DFE-LMS', 'DFE-LMS'), ('DFE-LS', 'DFE-LS')]
FREE = [('Differential DF', 'Differential detection, symbol-wise'),
        ('Diff-DFE-LS', r'DFE-LS on the differential statistic'),
        ('MLP-differential hard', r'MLP on the differential statistic, hard'),
        ('MLP-IQ soft', r'MLP-IQ $22\to7\to1$, soft'),
        ('MLP-IQ hard', r'MLP-IQ $22\to7\to1$, hard'),
        ('Blind warm DFE (full block)', r'LS-trained DFE, blind phase, whole block'),
        ('Blind warm DFE (20 samples)', r'LS-trained DFE, blind phase, $Q=20$')]
PILOT = [('Pilot LMS', 'Cold linear'), ('Pilot DFE-LMS', 'Cold DFE'),
         ('Warm LMS', 'Warm linear'), ('Warm DFE-LMS', 'Warm DFE')]


def sci(x, nd=2):
    """LaTeX number: fixed point at or above 0.01, otherwise m x 10^e."""
    if x == 0:
        return '$0$'
    if x >= 0.01:
        return f'${x:.4f}$'
    e = int(np.floor(np.log10(x)))
    return f'${x / 10 ** e:.{nd}f}\\times10^{{{e}}}$'


def mult_mlp(w, h):
    return w * h + h


def params_mlp(w, h):
    return w * h + h + h + 1


# ---------------------------------------------------------------- fixed ISI
def fixed_isi(v):
    d = pd.read_csv(O / 'RelayNet_DFE_summary.csv')
    ber = d.pivot_table(index='snr_db', columns='method', values='destination_ber')
    err = d.pivot_table(index='snr_db', columns='method', values='destination_errors')
    bits = int(d.bits.iloc[0])
    assert (d.bits == bits).all()
    mult = {'Slicer-DF': 0, 'Linear-LS': FF, 'LMS': FF, 'MLP-soft': mult_mlp(W_ISI, H_ISI),
            'MLP-hard': mult_mlp(W_ISI, H_ISI), 'DFE-LMS': FF + FB, 'DFE-LS': FF + FB}

    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    style = {'Slicer-DF': (GREY, '-', 'o'), 'Linear-LS': (BROWN, '-', 'v'), 'LMS': (BROWN, ':', 'v'),
             'MLP-soft': (BLUE, ':', 's'), 'MLP-hard': (BLUE, '-', 's'), 'DFE-LMS': (TEAL, ':', 'D'),
             'DFE-LS': (TEAL, '-', 'D')}
    for k, lab in ISI:
        c, ls, m = style[k]
        y = ber[k].where(err[k] > 0)
        ax.semilogy(ber.index, y, ls=ls, marker=m, color=c, lw=1.6, ms=4, label=lab)
    ax.set(xlabel='Nominal SNR per hop (dB)', ylabel='Destination BER', xticks=np.arange(0, 17, 2))
    ax.grid(alpha=.22, which='both')
    ax.legend(ncol=2, fontsize=8.5, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / 'fig_fixed_isi.pdf', **SAVE); plt.close(fig)

    L = [r'\begin{tabular}{lcccrr}\toprule',
         r' & \multicolumn{3}{c}{Destination BER} & Errors at & Real mult.\\\cmidrule(lr){2-4}',
         r'Method & 4 dB & 8 dB & 12 dB & 12 dB & per symbol\\\midrule']
    for k, lab in ISI:
        L.append(f'{lab} & {sci(ber.at[4, k])} & {sci(ber.at[8, k])} & {sci(ber.at[12, k])} & '
                 f'{int(err.at[12, k]):,} & {mult[k]}\\\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_fixed_isi.tex').write_text('\n'.join(L) + '\n')

    dfe = ber[['DFE-LS', 'DFE-LMS']]
    mlp = ber[['MLP-hard', 'MLP-soft']]
    # SNRs at which at least one of the four detectors made an error; above them all four are error-free.
    grid = [s for s in ber.index if (err.loc[s, ['DFE-LS', 'DFE-LMS', 'MLP-hard', 'MLP-soft']] > 0).any()]
    mlp_better = [s for s in grid if (mlp.min(axis=1)[s] < dfe.min(axis=1)[s])]
    dfe_better = [s for s in grid if (dfe.max(axis=1)[s] < mlp.min(axis=1)[s])]
    # The two sets must split the SNR grid into a low and a high range, or the prose is wrong.
    assert mlp_better + dfe_better == grid
    assert mlp_better == [s for s in grid if s <= max(mlp_better)]
    v['IsiAllZero'] = f'{min(s for s in ber.index if s not in grid):g}'
    v['IsiMlpLast'], v['IsiDfeFirst'] = f'{max(mlp_better):g}', f'{min(dfe_better):g}'
    v['IsiBits'] = f'{bits:,}'
    for k, tag in [('DFE-LS', 'DfeLs'), ('DFE-LMS', 'DfeLms'), ('MLP-hard', 'MlpHard'), ('MLP-soft', 'MlpSoft'),
                   ('Linear-LS', 'LinLs'), ('LMS', 'Lms'), ('Slicer-DF', 'Slicer')]:
        for s in (4, 8, 12):
            v[f'Isi{tag}{["Four", "Eight", "Twelve"][(4, 8, 12).index(s)]}'] = sci(ber.at[s, k]).strip('$')
        v[f'Isi{tag}ErrTwelve'] = f'{int(err.at[12, k]):,}'
    v['IsiRatioHardLms'] = f"{ber.at[12, 'MLP-hard'] / ber.at[12, 'DFE-LMS']:.2f}"
    v['IsiRatioSoftLms'] = f"{ber.at[12, 'MLP-soft'] / ber.at[12, 'DFE-LMS']:.2f}"
    v['IsiRatioHardLs'] = f"{ber.at[12, 'MLP-hard'] / ber.at[12, 'DFE-LS']:.1f}"
    v['IsiRatioLinMlp'] = f"{ber.at[12, 'Linear-LS'] / ber.at[12, 'MLP-hard']:.1f}"
    s8 = d[(d.snr_db == 8)].set_index('method')
    v['IsiEightMlpHardSeeds'] = f"{s8.at['MLP-hard', 'seed_min']:.5f}--{s8.at['MLP-hard', 'seed_max']:.5f}"
    v['IsiEightDfeLmsSeeds'] = f"{s8.at['DFE-LMS', 'seed_min']:.5f}--{s8.at['DFE-LMS', 'seed_max']:.5f}"
    v['IsiDfeZeroFrom'] = f"{min(s for s in ber.index if err.at[s, 'DFE-LS'] == 0 and err.at[s, 'DFE-LMS'] == 0):g}"


# ---------------------------------------------------------------- composite
def composite(v):
    c = pd.read_csv(O / 'RelayNet_Composite_DFE_summary.csv')
    p = pd.read_csv(O / 'RelayNet_Composite_DFE_paired.csv')
    raw = pd.read_csv(O / 'RelayNet_Composite_DFE_raw.csv')
    row = lambda m, P=0: c[(c.method == m) & (c.pilots == P)].iloc[0]
    pair = lambda m, P, ref='MLP-IQ hard': p[(p.method == m) & (p.pilots == P) & (p.reference == ref)].iloc[0]
    pilots = sorted(c[c.pilots > 0].pilots.unique())

    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    sty = {'Pilot LMS': (GREY, ':', 'v'), 'Pilot DFE-LMS': (GREY, '-', 'D'),
           'Warm LMS': (TEAL, ':', 'v'), 'Warm DFE-LMS': (TEAL, '-', 'D')}
    for k, lab in PILOT:
        t = c[c.method == k].sort_values('pilots')
        col, ls, m = sty[k]
        ax.errorbar(t.pilots, t.ber, yerr=t.ci95, color=col, ls=ls, marker=m, ms=4, lw=1.5, capsize=2,
                    label=f'{lab} NLMS')
    for k, lab, col in [('MLP-IQ hard', 'MLP-IQ, hard (no pilots)', BLUE),
                        ('Blind warm DFE (20 samples)', 'LS-trained DFE, blind phase (no pilots)', BROWN)]:
        t = row(k)
        ax.axhline(t.ber, color=col, ls='--', lw=1.4, label=lab)
        ax.axhspan(t.ber - t.ci95, t.ber + t.ci95, color=col, alpha=.12)
    ax.set(xscale='log', yscale='log', xlabel='Known pilot symbols per block, $P$',
           ylabel='Destination BER, common payload')
    ax.set_xticks(pilots, [str(x) for x in pilots])
    ax.grid(alpha=.22, which='both')
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, fontsize=8, frameon=False, loc='lower center')
    fig.tight_layout(rect=[0, .13, 1, 1]); fig.savefig(OUT / 'fig_pilots.pdf', **SAVE); plt.close(fig)

    L = [r'\begin{tabular}{lcc}\toprule', r'Method (no pilots) & BER & 95\% interval\\\midrule']
    for k, lab in FREE:
        t = row(k)
        L.append(f'{lab} & ${t.ber:.5f}$ & $[{t.ber - t.ci95:.5f},\\,{t.ber + t.ci95:.5f}]$\\\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_composite_free.tex').write_text('\n'.join(L) + '\n')

    L = [r'\begin{tabular}{rcccc}\toprule',
         r' & \multicolumn{2}{c}{Cold start (zero)} & \multicolumn{2}{c}{Warm start (LS)}\\'
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'$P$ & Linear NLMS & DFE-NLMS & Linear NLMS & DFE-NLMS\\\midrule']
    for P in pilots:
        L.append(f'{P} & ' + ' & '.join(f'${row(k, P).ber:.5f}$' for k, _ in PILOT) + r'\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_composite_pilots.tex').write_text('\n'.join(L) + '\n')

    put = lambda name, x: v.__setitem__(name, f'{x:.5f}')
    putsig = lambda name, x: v.__setitem__(name, f'{x:+.5f}')
    for k, tag in [('MLP-IQ hard', 'MlpHard'), ('MLP-IQ soft', 'MlpSoft'), ('Blind warm DFE (20 samples)', 'Blind'),
                   ('Blind warm DFE (full block)', 'BlindFull'), ('Differential DF', 'DiffDf'),
                   ('Diff-DFE-LS', 'DiffDfe'), ('MLP-differential hard', 'MlpDiff')]:
        put(f'Co{tag}', row(k).ber)
    for P in (5, 50, 100, 200):
        word = {5: 'Five', 50: 'Fifty', 100: 'Hundred', 200: 'TwoHundred'}[P]
        put(f'CoCold{word}', row('Pilot DFE-LMS', P).ber)
        put(f'CoWarm{word}', row('Warm DFE-LMS', P).ber)
    for tag, (m, P) in {'Blind': ('Blind warm DFE (20 samples)', 0), 'WarmFive': ('Warm DFE-LMS', 5),
                        'ColdHundred': ('Pilot DFE-LMS', 100), 'ColdTwoHundred': ('Pilot DFE-LMS', 200),
                        'ColdFifty': ('Pilot DFE-LMS', 50)}.items():
        q = pair(m, P)
        putsig(f'Pair{tag}Mean', q.paired_difference); putsig(f'Pair{tag}Low', q.ci95_low)
        putsig(f'Pair{tag}High', q.ci95_high)
    # Test-set size, read from the raw rows rather than restated.
    v['CoBlocks'] = str(raw.block.nunique())
    v['CoSeeds'] = str(raw.seed.nunique())
    b = raw[(raw.method == 'MLP-IQ hard')].bits.unique()
    assert len(b) == 1
    v['CoScored'] = f'{int(b[0]):,}'
    # The cold-start DFE is worse than the MLP at every pilot count up to the first whose interval
    # contains zero; the prose states that count.
    first_tie = min(P for P in pilots if pair('Pilot DFE-LMS', P).ci95_low <= 0 <= pair('Pilot DFE-LMS', P).ci95_high)
    assert all(pair('Pilot DFE-LMS', P).ci95_low > 0 for P in pilots if P < first_tie)
    v['CoColdTie'] = str(first_tie)
    assert all(pair('Warm DFE-LMS', P).ci95_high < 0 for P in pilots)


# ---------------------------------------------------------------- fixed DFE, development blocks
def development(v):
    n = pd.read_csv(O / 'RelayNet_DFE_NoTraining.csv')
    g = n.groupby('method')[['errors', 'bits']].sum()
    blocks = n.groupby('method').block.nunique()
    per_block = n.assign(ber=n.errors / n.bits).groupby('method').ber.mean()
    for k, tag in [('Nominal DFE (20 samples)', 'Midpoint'), ('Nominal DFE low taps (20 samples)', 'Damped'),
                   ('No feedback (20 samples)', 'NoFb'), ('Nominal DFE low taps (20000 samples)', 'DampedFull')]:
        v[f'Dev{tag}'] = f'{per_block[k]:.5f}'
    v['DevBlocks'] = str(int(blocks.iloc[0]))


# ---------------------------------------------------------------- sensitivity sweep
SENS = [('DFE damped', 'Fixed DFE, damped', TEAL, '-', 'o'),
        ('DFE midpoint', 'Fixed DFE, midpoints', TEAL, ':', 'o'),
        ('DFE fixed two taps', 'Fixed DFE, damped, two taps only', TEAL, '--', 'x'),
        ('Nonlinear DFE midpoint', 'Nonlinear DFE (knows $A$)', BROWN, '-', '^'),
        ('MLP frozen hard', 'MLP, frozen (hard)', BLUE, '-', 's'),
        ('MLP matched hard', 'MLP, retrained per family (hard)', PLUM, '--', 's')]
AXES = [('SNR', 'Nominal SNR per hop (dB)'), ('Saturation', 'Saturation amplitude $A$'),
        ('Taps', 'ISI taps $L$'), ('Uncertainty', 'Tap-range multiplier $u$')]


def sensitivity(v):
    r = pd.read_csv(O / 'RelayNet_Robustness_summary.csv')
    rp = pd.read_csv(O / 'RelayNet_Robustness_paired.csv')
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2))
    for ax, (axis, xl) in zip(axs.ravel(), AXES):
        t = r[r.axis == axis]
        vals = sorted(t.value.unique())
        pos = np.arange(len(vals))
        for k, lab, col, ls, m in SENS:
            if k == 'DFE fixed two taps' and axis != 'Taps':
                continue        # identical to the damped DFE whenever L = 3
            q = t[t.method == k].set_index('value').reindex(vals)
            ax.errorbar(pos, q.ber, yerr=q.ci95, color=col, ls=ls, marker=m, ms=3.5, lw=1.3, capsize=1.5)
        ax.set_xticks(pos, ['$\\infty$' if np.isinf(x) else f'{x:g}' for x in vals])
        ax.set_yscale('log'); ax.set_xlabel(xl); ax.set_ylabel('Destination BER')
        ax.grid(alpha=.2, which='both')
    handles = [Line2D([], [], color=col, ls=ls, marker=m, ms=3.5, lw=1.3) for _, _, col, ls, m in SENS]
    fig.legend(handles, [s[1] for s in SENS], ncol=3, loc='upper center', fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, .89]); fig.savefig(OUT / 'fig_sensitivity.pdf', **SAVE); plt.close(fig)

    sat = r[r.axis == 'Saturation'].pivot_table(index='value', columns='method', values='ber')
    eff = r[r.axis == 'Saturation'].groupby('value').hop1_effective_snr_db.first()
    cols = [('DFE damped', 'damped'), ('DFE midpoint', 'midpoints'), ('Nonlinear DFE midpoint', 'nonlinear'),
            ('MLP frozen hard', 'frozen'), ('MLP matched hard', 'retrained')]
    L = [r'\begin{tabular}{rr ccc cc}\toprule',
         r' & Effective & \multicolumn{3}{c}{Fixed DFE} & \multicolumn{2}{c}{MLP-IQ, hard}\\'
         r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}',
         r'$A$ & SNR (dB) & Damped & Midpoints & Nonlinear & Frozen & Retrained\\\midrule']
    for a in sorted(sat.index, key=lambda x: (np.isinf(x), x)):
        vals = {k: sat.at[a, k] for k, _ in cols if not np.isnan(sat.at[a, k])}
        best = {k for k in vals if f'{vals[k]:.5f}' == f'{min(vals.values()):.5f}'}   # ties all bold
        cells = []
        for k, _ in cols:
            if k not in vals:
                cells.append(r'\multicolumn{1}{c}{=\,frozen}' if a == 1.2 else '--')
                continue
            s = f'{vals[k]:.5f}'
            cells.append(f'$\\mathbf{{{s}}}$' if k in best else f'${s}$')
        lab = '$\\infty$' if np.isinf(a) else f'{a:g}'
        L.append(f'{lab} & {eff[a]:.2f} & ' + ' & '.join(cells) + r'\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_saturation.tex').write_text('\n'.join(L) + '\n')

    b = lambda axis, val, m: r[(r.axis == axis) & (r.value == val) & (r.method == m)].iloc[0].ber
    pr = lambda axis, val, comp: rp[(rp.axis == axis) & (rp.value == val) & (rp.comparison == comp)].iloc[0]
    f5 = lambda x: f'{x:.5f}'
    v['SeRefDamped'], v['SeRefMlp'] = f5(b('SNR', 10, 'DFE damped')), f5(b('SNR', 10, 'MLP frozen hard'))
    q = pr('SNR', 10, 'MLP frozen hard minus DFE damped')
    v['SeRefDiff'], v['SeRefLow'], v['SeRefHigh'] = f5(q.delta), f5(q.lower), f5(q.upper)
    v['SeTwentyDamped'], v['SeTwentyMlp'] = f5(b('SNR', 20, 'DFE damped')), f5(b('SNR', 20, 'MLP frozen hard'))
    for a, w in [(2.4, 'TwoFour'), (np.inf, 'Inf')]:
        v[f'Se{w}Damped'], v[f'Se{w}Midpoint'] = f5(b('Saturation', a, 'DFE damped')), f5(b('Saturation', a, 'DFE midpoint'))
        assert b('Saturation', a, 'DFE midpoint') < b('Saturation', a, 'DFE damped')
    assert b('Saturation', 1.2, 'DFE damped') < b('Saturation', 1.2, 'DFE midpoint')
    for a, w in [(0.45, 'FourFive'), (0.7, 'Seven')]:
        q = pr('Saturation', a, 'MLP matched hard minus Nonlinear DFE midpoint')
        v[f'SeNl{w}Diff'], v[f'SeNl{w}Low'], v[f'SeNl{w}High'] = f5(q.delta), f5(q.lower), f5(q.upper)
        q = pr('Saturation', a, 'MLP matched hard minus DFE damped')
        v[f'SeMa{w}Diff'] = f5(q.delta)
    # The nonlinear DFE is lower than the retrained MLP at every saturation level where both exist.
    nl = [pr('Saturation', a, 'MLP matched hard minus Nonlinear DFE midpoint') for a in (0.45, 0.7, 2.4, np.inf)]
    assert all(x.lower > 0 for x in nl)
    for L_, w in [(5, 'Five'), (7, 'Seven')]:
        q2, qd = pr('Taps', L_, 'MLP matched hard minus DFE fixed two taps'), pr('Taps', L_, 'MLP matched hard minus DFE damped')
        assert q2.upper < 0 < qd.lower
        v[f'SeTaps{w}TwoDiff'], v[f'SeTaps{w}OrderDiff'] = f5(q2.delta), f5(qd.delta)
    v['SeLOneFrozen'], v['SeLOneDfe'] = f5(b('Taps', 1, 'MLP frozen hard')), f5(b('Taps', 1, 'DFE damped'))
    v['SeLOneMatched'] = f5(b('Taps', 1, 'MLP matched hard'))
    q = pr('Uncertainty', 2.0, 'MLP frozen hard minus DFE damped')
    v['SeUTwoDiff'], v['SeUTwoLow'], v['SeUTwoHigh'] = f5(q.delta), f5(q.lower), f5(q.upper)
    v['SeNConditions'] = str(len(r[['axis', 'value']].drop_duplicates()))


# ---------------------------------------------------------------- fresh-draw validation
FRESH = [(V.DAMPED, r'Fixed DFE, damped $(0.3,0.2)$'),
         ('Nominal DFE (0.5, 0.35)', r'Fixed DFE, midpoints $(0.5,0.35)$'),
         ('No feedback', r'Coherent slicer, no feedback'),
         ('Blind warm DFE (20 samples)', r'LS-trained DFE, blind phase ($Q=20$)'),
         ('MLP-IQ hard', r'MLP-IQ $22\to7\to1$, hard'),
         ('MLP-IQ soft', r'MLP-IQ $22\to7\to1$, soft')]


def fresh(res, rows, rp, v):
    pa = res['part_a']
    L = [r'\begin{tabular}{lcc}\toprule', r'Method & BER & 95\% interval\\\midrule']
    for k, lab in FRESH:
        x = pa[k]
        L.append(f"{lab} & ${x['mean']:.5f}$ & $[{x['low']:.5f},\\,{x['high']:.5f}]$\\\\")
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_fresh.tex').write_text('\n'.join(L) + '\n')

    def line(lab, d, outcome):
        return (f"{lab} & ${d['mean']:+.5f}$ & $[{d['low']:+.5f},\\,{d['high']:+.5f}]$ & "
                f"${100 * d['frac_blocks_a_lower']:.1f}$ & {outcome}\\\\")
    yes = lambda b_: 'supported' if b_ else 'not supported'
    L = [r'\begin{tabular}{lrccl}\toprule',
         r'Paired difference & Mean & 95\% interval & DFE lower (\%) & Outcome\\\midrule',
         line(r'H1: damped $-$ MLP-IQ hard', res['H1_damped_minus_mlp_hard'], yes(res['H1_supported'])),
         line(r'H3: damped $-$ midpoints', res['H3_damped_minus_nominal'], yes(res['H3_supported'])),
         line(r'damped $-$ MLP-IQ soft', res['damped_minus_mlp_soft'], 'not pre-specified'),
         line(r'damped $-$ LS-trained DFE', res['damped_minus_blind_warm_ls_dfe'], 'not pre-specified'),
         r'\bottomrule\end{tabular}']
    (OUT / 'tab_tests.tex').write_text('\n'.join(L) + '\n')

    resolved = []          # comparisons whose 50-block interval contained zero and whose fresh one does not
    for e in rows:
        for key, tag in [('MLP frozen hard', 'frozen MLP'), ('MLP matched hard', 'retrained MLP')]:
            old = V.committed(rp, e['axis'], e['value'], key)
            if old is None or key not in e:
                continue
            f = e[key]['fresh']
            if old['low'] <= 0 <= old['high'] and not f['low'] <= 0 <= f['high']:
                resolved.append(f"{V.cond_label(e['axis'], e['value'])} ({tag})")
    assert len(resolved) == 2
    v['Resolved'] = ' and '.join(resolved)
    labels = [V.cond_label(e['axis'], e['value']) for e in rows]
    y = np.arange(len(rows))[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 5.0), sharey=True)
    for ax, ref, title in [(axs[0], 'MLP frozen hard', '(a) Damped DFE $-$ frozen MLP'),
                           (axs[1], 'MLP matched hard', '(b) Damped DFE $-$ retrained MLP')]:
        for yy, e in zip(y, rows):
            old = V.committed(rp, e['axis'], e['value'], ref)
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
        for bnd in [len(rows) - 1.5, len(rows) - 7.5, len(rows) - 11.5, len(rows) - 14.5]:
            ax.axhline(bnd, color=GREY, lw=.5, alpha=.6)
        ax.set_xlabel('BER difference (negative: DFE lower)', fontsize=9)
    axs[0].set_yticks(y, labels, fontsize=8.5)
    axs[1].legend([Line2D([], [], color=GREY, marker='o', ms=3.5, lw=1.2),
                   Line2D([], [], color=BLUE, marker='s', ms=3.5, lw=1.4)],
                  ['Development, 50 blocks', 'Confirmatory, 200 new blocks'],
                  fontsize=8, loc='lower right', frameon=True, framealpha=.9)
    fig.tight_layout(); fig.savefig(OUT / 'fig_sweep.pdf', **SAVE); plt.close(fig)


# ---------------------------------------------------------------- low SNR, 0 and 5 dB
LOW = [('Genie relay (true bits)', r'Genie relay (forwards the true bits)'),
       ('Differential DF', 'Differential detection, symbol-wise'),
       ('No feedback', r'Coherent slicer, no feedback'),
       ('Nominal DFE (0.5, 0.35)', r'Fixed DFE, midpoints $(0.5,0.35)$'),
       ('Damped DFE (0.3, 0.2)', r'Fixed DFE, damped $(0.3,0.2)$'),
       ('Damped DFE (0.3, 0.2), full block', r'Fixed DFE, damped, whole-block phase'),
       ('LS DFE (20 samples)', r'LS-trained DFE, blind phase, $Q=20$'),
       ('LS DFE (full block)', r'LS-trained DFE, blind phase, whole block'),
       ('MLP-IQ soft', r'MLP-IQ $22\to7\to1$, soft'),
       ('MLP-IQ hard', r'MLP-IQ $22\to7\to1$, hard')]
LOW_MATCHED = [('Matched LS DFE (20 samples)', r'LS-trained DFE, blind phase, $Q=20$'),
               ('Matched MLP-IQ soft', r'MLP-IQ $22\to7\to1$, soft'),
               ('Matched MLP-IQ hard', r'MLP-IQ $22\to7\to1$, hard')]
LOW_TESTS = [('C1', r'LS DFE $-$ MLP, hard'), ('C2', r'damped $-$ MLP, hard'),
             ('C3', r'LS DFE $-$ MLP, hard, both retrained'), ('C4', r'damped $-$ retrained MLP, hard'),
             ('C5a', r'LS DFE $-$ MLP, soft'), ('C5b', r'damped $-$ MLP, soft')]
WORD = {'0': 'Zero', '5': 'Five'}


def tex_key(key):
    """C5a -> CFiveA: LaTeX macro names cannot contain digits."""
    num = {'1': 'One', '2': 'Two', '3': 'Three', '4': 'Four', '5': 'Five', '6': 'Six'}
    return 'C' + num[key[1]] + key[2:].upper()


def low_snr(v):
    res = json.loads((O / 'dfe_low_snr_summary.json').read_text())
    assert not res['dryrun']
    A, B = res['part_a'], res['part_b']
    snrs = ['0', '5']
    L = [r'\begin{tabular}{lcccc}\toprule',
         r' & \multicolumn{2}{c}{0 dB per hop} & \multicolumn{2}{c}{5 dB per hop}\\'
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'Relay detector & Destination & Relay & Destination & Relay\\\midrule']
    row = lambda k, lab: (f'{lab} & ' + ' & '.join(f"${A[s]['ber'][k]['mean']:.5f}$ & ${A[s]['relay_ber'][k]['mean']:.5f}$"
                                                     for s in snrs) + r'\\')
    L += [row(k, lab) for k, lab in LOW]
    L.append(r'\midrule\multicolumn{5}{l}{\emph{Retrained at the test SNR}}\\')
    L += [row(k, lab) for k, lab in LOW_MATCHED]
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_low_snr.tex').write_text('\n'.join(L) + '\n')

    cell = lambda d: f"${d['mean']:+.5f}$ & $[{d['low']:+.5f},\\,{d['high']:+.5f}]$"
    L = [r'\begin{tabular}{lcccc}\toprule',
         r' & \multicolumn{2}{c}{0 dB per hop} & \multicolumn{2}{c}{5 dB per hop}\\'
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'Paired difference & Mean & 95\% interval & Mean & 95\% interval\\\midrule',
         r'\multicolumn{5}{l}{\emph{Channel II, ' + f"{A['0']['ber']['MLP-IQ hard']['n']:,}" + r' blocks per SNR}}\\']
    for key, lab in LOW_TESTS:
        L.append(f'{key[:2]}: {lab} & ' + ' & '.join(cell(A[s]['comparisons'][key]) for s in snrs) + r'\\')
    L.append(r'\midrule\multicolumn{5}{l}{\emph{Channel I, ' + f"{B['0']['ber']['MLP-hard']['n']}" + r' test draws per SNR}}\\')
    for key, lab in [('C6a', r'DFE-LS $-$ MLP, hard'), ('C6b', r'DFE-LMS $-$ MLP, hard')]:
        L.append(f'C6: {lab} & ' + ' & '.join(cell(B[s]['comparisons'][key]) for s in snrs) + r'\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_low_snr_tests.tex').write_text('\n'.join(L) + '\n')

    # The prose states these outcomes; if a rerun changed one, the text would be wrong.
    for s in snrs:
        for key, _ in LOW_TESTS:
            want = 'MLP lower' if (s, key) == ('0', 'C4') else 'DFE lower'
            assert A[s]['comparisons'][key]['outcome'] == want, (s, key)
        assert all(B[s]['comparisons'][k]['outcome'] == 'MLP lower' for k in ('C6a', 'C6b'))
        # Whole-block phase helps both DFEs; retraining at the test SNR helps the MLP more than the LS DFE.
        dg = A[s]['diagnostics']
        assert dg['phase window, damped']['high'] < 0 and dg['phase window, LS']['high'] < 0
        assert dg['matched minus family, MLP hard']['mean'] < dg['matched minus family, LS DFE']['mean'] < 0
        # The genie relay is the closed-form BPSK error rate on the compensated Rayleigh hop.
        g = 10 ** (int(s) / 10); theory = .5 * (1 - np.sqrt(g / (1 + g)))
        gen = A[s]['ber']['Genie relay (true bits)']
        assert gen['low'] <= theory <= gen['high']
        assert f'{theory:.5f}' == f"{gen['mean']:.5f}"     # the prose says they agree to the digits shown
        w = WORD[s]
        f5 = lambda x: f'{x:.5f}'
        for k, tag in [('Genie relay (true bits)', 'Genie'), ('Damped DFE (0.3, 0.2)', 'Damped'),
                       ('Damped DFE (0.3, 0.2), full block', 'DampedFull'), ('LS DFE (20 samples)', 'Ls'),
                       ('LS DFE (full block)', 'LsFull'), ('MLP-IQ hard', 'MlpHard'), ('MLP-IQ soft', 'MlpSoft'),
                       ('Matched LS DFE (20 samples)', 'MaLs'), ('Matched MLP-IQ hard', 'MaMlpHard'),
                       ('Nominal DFE (0.5, 0.35)', 'Midpoint'), ('Differential DF', 'DiffDf')]:
            v[f'Lo{w}{tag}'] = f5(A[s]['ber'][k]['mean'])
        v[f'Lo{w}Theory'] = f5(theory)
        relays = [k for k in A[s]['relay_ber'] if k != 'Genie relay (true bits)']
        # Ranges over every non-genie relay, rounded outward so "between x and y" is true.
        lo2, hi2 = (lambda x: f'{np.floor(100 * x) / 100:.2f}'), (lambda x: f'{np.ceil(100 * x) / 100:.2f}')
        v[f'Lo{w}RelayMin'] = lo2(min(A[s]['relay_ber'][k]['mean'] for k in relays))
        v[f'Lo{w}RelayMax'] = hi2(max(A[s]['relay_ber'][k]['mean'] for k in relays))
        v[f'Lo{w}DestMin'] = lo2(min(A[s]['ber'][k]['mean'] for k in relays))
        v[f'Lo{w}DestMax'] = hi2(max(A[s]['ber'][k]['mean'] for k in relays))
        for key in [k for k, _ in LOW_TESTS]:
            d = A[s]['comparisons'][key]; t = tex_key(key)
            v[f'Lo{w}{t}Mean'], v[f'Lo{w}{t}Low'], v[f'Lo{w}{t}High'] = (f"{d[x]:+.5f}" for x in ('mean', 'low', 'high'))
            v[f'Lo{w}{t}Frac'] = f"{100 * d['frac_a_lower']:.1f}"
        for key, tag in [('phase window, damped', 'PhaseDamped'), ('phase window, LS', 'PhaseLs'),
                         ('matched minus family, MLP hard', 'GainMlp'), ('matched minus family, LS DFE', 'GainLs')]:
            v[f'Lo{w}{tag}'] = f"{-dg[key]['mean']:.3f}"
        for k, tag in [('DFE-LS', 'DfeLs'), ('DFE-LMS', 'DfeLms'), ('MLP-hard', 'MlpHard'), ('MLP-soft', 'MlpSoft')]:
            v[f'LoIsi{w}{tag}'] = f5(B[s]['ber'][k]['mean'])
        for key in ('C6a', 'C6b'):
            d = B[s]['comparisons'][key]; t = tex_key(key)
            v[f'LoIsi{w}{t}Mean'] = f"{d['mean']:+.5f}"
    # With a whole-block phase the damped DFE is below the retrained MLP at 0 dB (means only; not a test).
    assert A['0']['ber']['Damped DFE (0.3, 0.2), full block']['mean'] < A['0']['ber']['Matched MLP-IQ hard']['mean']
    v['LoBlocks'] = f"{A['0']['ber']['MLP-IQ hard']['n']:,}"
    v['LoTrials'] = str(B['0']['ber']['MLP-hard']['n'])
    v['LoSeedsA'] = ', '.join(f"{res['seeds']['part_a'][s][0]:,}--{res['seeds']['part_a'][s][1]:,}" for s in snrs)
    v['LoSeedsB'] = ', '.join(f"{res['seeds']['part_b'][s][0]:,}--{res['seeds']['part_b'][s][1]:,}" for s in snrs)


# ---------------------------------------------------------------- arithmetic
def complexity(v):
    m_isi, m_iq = mult_mlp(W_ISI, H_ISI), mult_mlp(W_IQ, H_IQ)
    m_dfe = FF + FB
    m_coh = 2 + m_dfe + 1          # projection onto the phase axis, filters, differential product
    m_fixed = 2 + 1 + FB + 1       # projection, scaling, two feedback products, differential product
    m_pc = 2 + W_PC * H_PC + H_PC + 1   # projection, bias-free hidden and output layers, differential product
    m_pf = 2 + W_PF * H_PF + H_PF + 1
    # transfer200/nonlinear_viterbi.cpp: one real projection, 2**L squared residuals against branch
    # amplitudes fixed once per block from the nominal taps and A, then the differential product.
    m_vit = 2 + 2 ** L_VIT + 1
    pv = (O / 'paper' / 'review_values.tex').read_text()
    assert r'\newcommand{\rvPcMult}{%d}' % m_pc in pv and m_pc == m_pf, 'PC-MLP count disagrees with review_values.tex'
    rows = [('Linear LS / LMS (fixed ISI)', FF, 0, FF, 5, '--'),
            ('DFE-LS / DFE-LMS (fixed ISI)', m_dfe, 0, m_dfe, 5, '--'),
            (f'MLP ${W_ISI}\\to{H_ISI}\\to1$ (fixed ISI)', m_isi, H_ISI + 1, params_mlp(W_ISI, H_ISI), 5, '--'),
            ('LS-trained DFE, blind phase (composite)', m_coh, 0, m_dfe, 5, '$Q=20$ samples'),
            ('Fixed DFE, two feedback ratios (composite)', m_fixed, 0, '$3^{*}$', 0, '$Q=20$ samples'),
            (f'MLP-IQ ${W_IQ}\\to{H_IQ}\\to1$ (composite)', m_iq, H_IQ + 1, params_mlp(W_IQ, H_IQ), 5, '--'),
            (f'PC-MLP ${W_PC}\\to{H_PC}\\to1$, blind phase (composite)', m_pc, H_PC + 1, W_PC * H_PC + H_PC, 5,
             '$Q=20$ samples'),
            (f'PC-MLP + feedback ${W_PF}\\to{H_PF}\\to1$ (composite)', m_pf, H_PF + 1, W_PF * H_PF + H_PF, 5,
             '$Q=20$ samples'),
            ('Nonlinear Viterbi, 4 states, lag 5 (Study D2)', m_vit, 0, f'${2 ** L_VIT}^{{\\dagger}}$', 5,
             '$Q=20$ samples')]
    L = [r'\begin{tabular}{lrrrrl}\toprule',
         r'Detector & Mult. & tanh & Coeff. & Look-ahead & Phase\\\midrule']
    for r in rows:
        L.append(' & '.join(str(x) for x in r) + r'\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_complexity.tex').write_text('\n'.join(L) + '\n')
    v['CxMlpIsi'], v['CxMlpIq'], v['CxDfe'], v['CxCoh'], v['CxFixed'] = map(str, (m_isi, m_iq, m_dfe, m_coh, m_fixed))
    v['CxParIsi'], v['CxParIq'] = str(params_mlp(W_ISI, H_ISI)), str(params_mlp(W_IQ, H_IQ))
    v['CxRatioIsi'], v['CxRatioIq'] = f'{m_isi / m_dfe:.0f}', f'{m_iq / m_coh:.1f}'
    v['CxVit'], v['CxRatioVit'] = str(m_vit), f'{m_pf / m_vit:.1f}'
    v['CxLms'], v['CxNlms'] = str(2 * m_dfe + 1), str(3 * m_dfe + 1)


def main():
    OUT.mkdir(exist_ok=True)
    v = {}
    fixed_isi(v)
    composite(v)
    development(v)
    sensitivity(v)
    low_snr(v)
    complexity(v)
    res = json.loads((O / 'validation_damped_dfe_summary.json').read_text())
    A = pd.read_csv(O / 'validation_damped_dfe_composite.csv')
    rp = pd.read_csv(O / 'RelayNet_Robustness_paired.csv')
    rows = V.ordered_conditions(res['part_b'])
    fresh(res, rows, rp, v)
    V.OUT = OUT                       # the validation note's own figure and macros, written here
    diff = V.fig_blocks(A, res)
    V.values(res, rows, diff, A, rp)
    L = ['% Generated by make_paper_assets.py from the committed DFE study outputs. Do not hand-edit.']
    L += [f'\\newcommand{{\\pv{k}}}{{{val}}}' for k, val in v.items()]
    (OUT / 'paper_values.tex').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
