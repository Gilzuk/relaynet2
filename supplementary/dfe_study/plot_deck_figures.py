"""Deck figures for defense slides 22 and 23, rebuilt from the committed CSVs.

The figures used in deck v24 (RelayNet_DFE_paired_BER.png, RelayNet_Composite_DFE_defense.png)
were supplied without the code that drew them. This script reconstructs them from
RelayNet_DFE_summary.csv and RelayNet_Composite_DFE_summary.csv: same series, same values,
same size (200 dpi), colours sampled from the supplied PNGs. It writes new files and leaves
the supplied PNGs untouched:

    deck_slide22_fixed_isi.png   fixed ISI, destination BER vs per-hop Es/N0
    deck_slide23_composite.png   composite channel, BER vs pilot budget at 10 dB

Zero-error points are omitted (a log axis cannot show them; they are not zero BER).
Error bars are the summary CSV's ci95 (block-level t intervals, conditional on the
three training seeds).
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullFormatter

O = Path(__file__).resolve().parent


def slide22():
    d = pd.read_csv(O / 'RelayNet_DFE_summary.csv')
    fig, ax = plt.subplots(figsize=(8.3, 4.7))
    for name, color, marker, ls in [('LMS', '#1f77b4', 'o', '-'), ('DFE-LMS', '#ff7f0e', 's', '-'),
                                    ('DFE-LS', '#2ca02c', 'D', '-'), ('MLP-hard', '#d62728', '^', '-'),
                                    ('MLP-soft', '#9467bd', 'v', '--')]:
        t = d[(d.method == name) & (d.destination_errors > 0)].sort_values('snr_db')
        ax.semilogy(t.snr_db, t.destination_ber, color=color, marker=marker, ls=ls, lw=2, ms=6, label=name)
    ax.set_xticks(range(0, 17, 2))
    ax.set_xlabel('Per-hop $E_s/N_0$ (dB)'); ax.set_ylabel('Destination BER')
    ax.grid(True, alpha=.3); ax.legend(ncol=2, loc='lower left')
    fig.tight_layout(); fig.savefig(O / 'deck_slide22_fixed_isi.png', dpi=200); plt.close(fig)


def slide23():
    d = pd.read_csv(O / 'RelayNet_Composite_DFE_summary.csv')
    one = lambda name: d[d.method == name].iloc[0]
    fig, ax = plt.subplots(figsize=(8.1, 4.5))
    ax.axhline(one('MLP-IQ hard').ber, color='#3d76a3', ls='--', lw=2, label='MLP-hard, no pilots')
    ax.axhline(one('Blind warm DFE (20 samples)').ber, color='#163a4c', ls=':', lw=2, label='Blind DFE, no pilots')
    for name, label, color in [('Pilot DFE-LMS', 'DFE-LMS, cold start', '#9b6a47'),
                               ('Warm DFE-LMS', 'DFE-LMS, warm start', '#007c80')]:
        t = d[d.method == name].sort_values('pilots')
        ax.errorbar(t.pilots, t.ber, yerr=t.ci95, color=color, marker='o', ms=5, lw=2, capsize=3, label=label)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.yaxis.set_minor_formatter(NullFormatter())  # as in the supplied figure: decade labels only
    ticks = sorted(d[d.method == 'Pilot DFE-LMS'].pilots.unique())
    ax.set_xticks(ticks, [str(int(p)) for p in ticks])
    ax.set_xlabel('Known pilot symbols per block'); ax.set_ylabel('Destination BER')
    ax.grid(True, which='both', alpha=.25); ax.legend(loc='upper right', frameon=False)
    fig.tight_layout(); fig.savefig(O / 'deck_slide23_composite.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    slide22(); slide23()
