"""Figure for the defense deck's hidden backup slide on the fresh-draw validation (deck v26).

Reads only the committed outputs of validate_damped_dfe.py and writes
deck_backup_fresh_draw.png (8.3 x 4.95 in at 200 dpi, the picture frame of backup slide 62):

    (a) per-block BER on the 1,000 fresh composite blocks: fixed DFE (0.3, 0.2) against
        the hard-output MLP-IQ, which is averaged over its three training seeds as in the
        paired test;
    (b) mean BER with 95% block-level intervals for each Part A method (summary JSON),
        plus the exploratory value of the fixed DFE on the 50 original blocks.

    python plot_deck_backup_validation.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

O = Path(__file__).resolve().parent
DAMPED = 'Damped DFE (0.3, 0.2)'
TEAL, NAVY, BROWN, BLUE, GREY = '#007c80', '#18354b', '#9b6a47', '#3d76a3', '#8a8a8a'


def main():
    res = json.loads((O / 'validation_damped_dfe_summary.json').read_text())
    A = pd.read_csv(O / 'validation_damped_dfe_composite.csv')
    A['ber'] = A.errors / A.bits
    g = A[A.method.isin([DAMPED, 'MLP-IQ hard'])].groupby(['method', 'block']).ber.mean().unstack(0)
    n_lower = int((g[DAMPED] < g['MLP-IQ hard']).sum())

    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.3, 4.95), gridspec_kw={'width_ratios': [1, 1.02]})

    lim = [0.025, 0.115]
    a.plot(lim, lim, color=GREY, ls='--', lw=1.2)
    a.scatter(g['MLP-IQ hard'], g[DAMPED], s=7, color=TEAL, alpha=.45, lw=0)
    a.text(0.098, 0.112, 'equal BER', color=GREY, fontsize=10, ha='right', va='top')
    a.text(0.03, 0.108, f'DFE lower in\n{n_lower} of {len(g):,} blocks', fontsize=12, color=NAVY,
           va='top', fontweight='bold')
    a.set(xlim=lim, ylim=lim, xlabel='MLP-IQ hard, block BER', ylabel='Fixed DFE, block BER')
    a.set_xticks([0.04, 0.06, 0.08, 0.10]); a.set_yticks([0.04, 0.06, 0.08, 0.10])
    a.set_aspect('equal')
    a.set_title('(a) 1,000 new blocks', fontsize=12.5, loc='left')

    pa = res['part_a']
    rows = [('Nominal DFE (0.5, 0.35)', pa['Nominal DFE (0.5, 0.35)'], BROWN, 'o', True),
            ('MLP-IQ soft', pa['MLP-IQ soft'], BLUE, 'o', True),
            ('MLP-IQ hard', pa['MLP-IQ hard'], BLUE, 'o', True),
            ('Fixed DFE (0.3, 0.2)', pa[DAMPED], TEAL, 'o', True),
            ('same DFE, 50 original blocks', res['H2_exploratory_ber'], GREY, 'o', False),
            ('LS-trained blind DFE', pa['Blind warm DFE (20 samples)'], NAVY, 'o', True)]
    for i, (label, d, color, marker, filled) in enumerate(rows):
        y = len(rows) - 1 - i
        b.errorbar(d['mean'], y, xerr=[[d['mean'] - d['low']], [d['high'] - d['mean']]], fmt=marker, ms=7,
                   color=color, mfc=color if filled else 'white', mew=1.6, capsize=3, lw=1.6)
        b.text(d['high'] + 0.003, y, f"{d['mean']:.5f}", va='center', fontsize=11, color=color)
    b.set_yticks(range(len(rows))[::-1], [r[0] for r in rows], fontsize=11)
    b.set_xlim(0.03, 0.122)
    b.set_xticks([0.04, 0.06, 0.08, 0.10])
    b.set_xlabel('BER')
    b.grid(axis='x', alpha=.25)
    b.set_title('(b) Mean BER, 95% interval', fontsize=12.5, loc='left')
    fig.tight_layout(w_pad=1.2)
    fig.savefig(O / 'deck_backup_fresh_draw.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
