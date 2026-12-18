"""Figure for snr_sweep.py, drawn from its committed CSVs only.

Usage: python snr_sweep_plot.py
Top row: frame error rate (percent of relay frames with any bit error) against SNR, every receiver at
its tuned step. Bottom row: NN94* - DFE22* in correct relay frames (percentage points) with the 95%
bootstrap interval. y scales differ between the bottom panels.
Output: snr_sweep.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                # noqa: E402
import pandas as pd                            # noqa: E402

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c8c8c8",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "text.color": "#191919"})
BLUE, ORANGE, GRID, MUTED = "#257de0", "#f47230", "#e6e6e6", "#666666"
STYLE = {"DFE22": (BLUE, "-", "DFE, 22 inputs (75 ops/symbol)"), "DFE46": (BLUE, "--", "DFE, 46 inputs (147)"),
         "NN22": (ORANGE, "-", "NN, 46 weights (144)"), "NN94": (ORANGE, "--", "NN, 94 weights (264)")}

S = pd.read_csv(HERE / "snr_sweep_summary.csv")
T = pd.read_csv(HERE / "snr_sweep_tests.csv").query("comparison == 'NN94* - DFE22*' and metric == 'correct_pp'")
fig, ax = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
for c, hz in enumerate((5, 20, 70)):
    a = ax[0, c]
    for r, (col, ls, lab) in STYLE.items():
        d = S.query("hz == @hz and receiver == @r").sort_values("snr")
        a.semilogy(d.snr, 100 - d.correct_pct_tuned, color=col, ls=ls, lw=1.8, label=lab)
    a.set_title(f"{hz} Hz Doppler", fontsize=10)
    a.set_ylim(0.03, 150)
    a.grid(True, which="major", color=GRID, lw=.8)
    a.set_axisbelow(True)
    if c == 0:
        a.set_ylabel("relay frames with errors (%)")
    b = ax[1, c]
    d = T.query("hz == @hz").sort_values("snr")
    b.fill_between(d.snr, d.ci95_low, d.ci95_high, color="#bdbdbd", lw=0, alpha=.6, label="95% interval")
    b.plot(d.snr, d.estimate, color="#191919", lw=1.8, label="NN 94 weights − DFE 22 inputs,\nboth tuned")
    b.axhline(0, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    b.grid(True, color=GRID, lw=.8)
    b.set_axisbelow(True)
    b.set_xlabel("SNR (dB)")
    b.set_xticks(range(0, 21, 4))
    if c == 0:
        b.set_ylabel("NN 94 weights − DFE 22 inputs\ncorrect frames (points)")
    for s in ("top", "right"):
        a.spines[s].set_visible(False); b.spines[s].set_visible(False)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, 1.0))
fig.text(.5, -.01, "Each receiver at its decision-directed step tuned per SNR and Doppler (trials 2600-3599); "
         "test trials 6600-8599. Bottom row: grey band = 95% bootstrap interval; above zero the network has more "
         "correct frames; the panels have different y scales.", ha="center", fontsize=7.5, color=MUTED, wrap=True)
fig.tight_layout(rect=(0, .02, 1, .95))
fig.savefig(HERE / "snr_sweep.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
