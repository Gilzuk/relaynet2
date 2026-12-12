"""Seminar backup figure: the post-thesis DFE study on the composite channel, in the seminar deck's style.

Reads only ``supplementary/dfe_study/RelayNet_Composite_DFE_summary.csv`` (written by
``RelayNet_Composite_DFE.py``) and draws the hidden backup slide 11 of the composite-distortions
seminar deck v2. Same series and values as defense-deck figure ``deck_slide23_composite.png``;
this version matches slide 8 of the seminar (background, font, frame size 7.75 x 4.13 in) and labels
the log y-axis with plain numbers.

Series: MLP-IQ hard and the blind DFE (no pilots) as horizontal lines with their 95% bands;
DFE-LMS from a cold start (zero taps) and from a warm start (taps trained offline on the family)
against the pilot budget, with 95% intervals. Intervals are the summary CSV's ci95 (block-level t
intervals over 50 blocks, conditional on the three training seeds).

Usage: python supplementary/seminar/plot_seminar_dfe_backup.py
Writes: supplementary/seminar/seminar_dfe_backup.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "supplementary" / "dfe_study" / "RelayNet_Composite_DFE_summary.csv"
OUT = Path(__file__).resolve().parent / "seminar_dfe_backup.png"

BG = "#F7F6F2"
ORANGE = "#B65431"
TEAL = "#007C80"
PURPLE = "#5B4B8A"
INK = "#142B3A"
MUTED = "#526775"
GRID = "#CED8D7"

# Values the slide and its notes quote; the script stops if the data disagree.
EXPECTED = {("MLP-IQ hard", 0): "0.0527", ("Blind warm DFE (20 samples)", 0): "0.0376",
            ("Warm DFE-LMS", 5): "0.0379", ("Pilot DFE-LMS", 5): "0.461"}


def main():
    d = pd.read_csv(DATA)
    row = {(r.method, int(r.pilots)): r for r in d.itertuples()}
    for (m, p), s in EXPECTED.items():
        digits = len(s.split(".")[1])
        assert f"{row[(m, p)].ber:.{digits}f}" == s, (m, p, row[(m, p)].ber)

    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "font.size": 13,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })
    fig, ax = plt.subplots(figsize=(7.75, 4.13), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    for key, color, ls, label in [(("MLP-IQ hard", 0), TEAL, (0, (6, 3)), "MLP, no pilots"),
                                  (("Blind warm DFE (20 samples)", 0), PURPLE, (0, (1.5, 2)),
                                   "Blind DFE, no pilots")]:
        r = row[key]
        ax.axhspan(r.ber - r.ci95, r.ber + r.ci95, color=color, alpha=0.14, lw=0, zorder=1)
        ax.axhline(r.ber, color=color, ls=ls, lw=2.2, zorder=2, label=label)
    for name, color, label in [("Pilot DFE-LMS", ORANGE, "DFE-LMS, cold start"),
                               ("Warm DFE-LMS", PURPLE, "DFE-LMS, warm start")]:
        t = d[d.method == name].sort_values("pilots")
        ax.errorbar(t.pilots, t.ber, yerr=t.ci95, color=color, marker="o", ms=6, lw=2.2, capsize=4,
                    capthick=1.4, elinewidth=1.4, zorder=3, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    pilots = sorted(int(p) for p in d[d.method == "Pilot DFE-LMS"].pilots.unique())
    ax.set_xticks(pilots, [str(p) for p in pilots])
    ax.xaxis.set_minor_locator(NullLocator())
    yt = [0.03, 0.05, 0.1, 0.2, 0.5]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.set_yticklabels([f"{y:g}" for y in yt])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.028, 0.6)
    ax.set_xlim(4.2, 240)
    ax.set_xlabel("Known pilot symbols per block", color=INK)
    ax.set_ylabel("Destination BER (log scale)", color=INK)
    ax.grid(axis="y", which="major", color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    leg = ax.legend(loc="upper right", frameon=False, fontsize=12)
    for t in leg.get_texts():
        t.set_color(INK)

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, dpi=200, facecolor=BG, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
