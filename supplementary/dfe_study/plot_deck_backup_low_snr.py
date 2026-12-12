"""Figure for the defense deck's hidden backup slide on the low-SNR check (deck v27).

Reads only dfe_low_snr_summary.json, the committed output of dfe_low_snr.py, and writes
deck_backup_low_snr.png (8.3 x 4.95 in at 200 dpi, the picture frame of backup slides 62-63):

    (a) composite channel: mean destination BER at 0 and 5 dB per hop for the genie relay (the second-hop
        floor), the fixed and LS-trained DFEs and the hard-output MLP-IQ, each as trained and, where the
        protocol retrains it, retrained at the test SNR;
    (b) every pre-registered paired comparison (C1-C6), DFE minus MLP, with its 95% interval at both SNRs.

    python plot_deck_backup_low_snr.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = Path(__file__).resolve().parent
TEAL, NAVY, BLUE, GREY = '#007c80', '#18354b', '#3d76a3', '#8a8a8a'
SNRS = ('0', '5')
STYLE = {'0': dict(mfc='white', mew=1.6), '5': dict(mew=1.6)}       # open: 0 dB, filled: 5 dB

LEVELS = [('Genie relay (hop-2 floor)', 'Genie relay (true bits)', GREY),
          ('Fixed DFE (0.3, 0.2)', 'Damped DFE (0.3, 0.2)', TEAL),
          ('LS DFE', 'LS DFE (20 samples)', NAVY),
          ('LS DFE, retrained', 'Matched LS DFE (20 samples)', NAVY),
          ('MLP-IQ hard', 'MLP-IQ hard', BLUE),
          ('MLP-IQ hard, retrained', 'Matched MLP-IQ hard', BLUE)]
TESTS = [('a', 'C1', 'LS DFE − MLP'),
         ('a', 'C2', 'Fixed DFE − MLP'),
         ('a', 'C3', 'Retr. LS DFE − retr. MLP'),
         ('a', 'C4', 'Fixed DFE − retr. MLP'),
         ('a', 'C5a', 'LS DFE − soft MLP'),
         ('a', 'C5b', 'Fixed DFE − soft MLP'),
         ('b', 'C6a', 'Fixed ISI: DFE-LS − MLP'),
         ('b', 'C6b', 'Fixed ISI: DFE-LMS − MLP')]


def main():
    res = json.loads((O / 'dfe_low_snr_summary.json').read_text())
    assert not res['dryrun']

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.3, 4.95), gridspec_kw={'width_ratios': [0.8, 1.2]})

    for i, (label, key, color) in enumerate(LEVELS):
        y = len(LEVELS) - 1 - i
        for snr in SNRS:
            d = res['part_a'][snr]['ber'][key]
            # 95% block-level intervals are narrower than the markers (half-width at most 0.0018).
            assert d['high'] - d['low'] < 0.004, (key, snr)
            a.plot(d['mean'], y, 'D' if 'retrained' in label else 'o', ms=7, color=color, **STYLE[snr])
    a.set_yticks(range(len(LEVELS))[::-1], [r[0] for r in LEVELS], fontsize=10)
    a.set_xlim(0, 0.44)
    a.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    a.set_xlabel('Mean destination BER')
    a.grid(axis='x', alpha=.25)
    for snr, x in (('5', 0.215), ('0', 0.415)):
        a.text(x, len(LEVELS) - 0.35, f'{snr} dB', ha='center', fontsize=11, fontweight='bold', color=NAVY)
    a.set_ylim(-0.6, len(LEVELS) - 0.1)
    a.set_title('(a) Composite channel', fontsize=12, loc='left')

    for i, (part, c, label) in enumerate(TESTS):
        y = len(TESTS) - 1 - i
        for snr in SNRS:
            d = res[f'part_{part}'][snr]['comparisons'][c]
            color = BLUE if d['outcome'] == 'MLP lower' else TEAL
            assert d['outcome'] in ('DFE lower', 'MLP lower'), (c, snr, d['outcome'])
            b.errorbar(d['mean'], y + (0.14 if snr == '0' else -0.14),
                       xerr=[[d['mean'] - d['low']], [d['high'] - d['mean']]], fmt='o', ms=6, color=color,
                       capsize=2.5, lw=1.4, **STYLE[snr])
    b.axvline(0, color=GREY, lw=1)
    b.axhline(1.5, color=GREY, lw=0.6, ls=':')
    b.set_yticks(range(len(TESTS))[::-1], [t[2] for t in TESTS], fontsize=10)
    b.set_xlim(-0.036, 0.021)
    b.set_xticks([-0.03, -0.02, -0.01, 0, 0.01, 0.02])
    b.set_xticklabels(['−0.03', '−0.02', '−0.01', '0', '+0.01', '+0.02'], fontsize=10)
    b.set_xlabel('BER difference DFE − MLP, 95% interval')
    b.text(-0.0015, -0.95, '← DFE lower', color=TEAL, fontsize=10, va='center', ha='right')
    b.text(0.0015, -0.95, 'MLP lower →', color=BLUE, fontsize=10, va='center')
    b.set_ylim(-1.35, len(TESTS) - 0.4)
    b.grid(axis='x', alpha=.25)
    b.set_title('(b) Pre-registered tests', fontsize=12, loc='left')

    h0 = plt.Line2D([], [], marker='o', ls='', color=NAVY, mfc='white', mew=1.6, ms=7, label='0 dB per hop')
    h5 = plt.Line2D([], [], marker='o', ls='', color=NAVY, mew=1.6, ms=7, label='5 dB per hop')
    fig.legend(handles=[h0, h5], loc='lower left', ncol=2, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.01, 0.0))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.05, 1, 1))
    fig.savefig(O / 'deck_backup_low_snr.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
