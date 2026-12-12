"""Seminar figure: LS + Viterbi BER at four pilot budgets against the pilot-free MLP.

Reads only the committed thesis data for Fig. 6.5(a),
``e6_unknown_channel_results/e6_partial_ported_results.npy`` (written by
``e6_partial_ported.py``), and draws slide 8 of the composite-distortions
seminar deck (``seminar/RelayNet_Seminar_Composite_Distortions_v2.pptx`` in the
private defense-notes repository).

Differences from the figure in the seminar deck's first version:
  * 95% intervals at all four plotted budgets, not only at 5 and 10 pilots;
  * the MLP reference carries its own 95% band;
  * value labels sit beside the points instead of on the error bars;
  * the figure has the exact aspect ratio of its frame on the slide (7.75 x 4.13 in).

The x-axis is categorical: it shows 4 of the 6 budgets tested (50 and 800 pilots
are omitted; both lie within 0.0017 of the 200-pilot value). The intervals are
the script's own: 1.96 x standard deviation / sqrt(n) over the 50 channel draws
(LS + Viterbi) or over all trials of the three trained MLPs (MLP reference).

Usage: python supplementary/seminar/plot_seminar_pilot_sweep.py
Writes: supplementary/seminar/seminar_pilot_sweep.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "e6_unknown_channel_results" / "e6_partial_ported_results.npy"
OUT = Path(__file__).resolve().parent / "seminar_pilot_sweep.png"

SHOWN = [5, 10, 20, 200]
BG = "#F7F6F2"
ORANGE = "#B65431"
TEAL = "#007C80"
INK = "#142B3A"
MUTED = "#526775"
GRID = "#CED8D7"

# The values the slide text quotes; the script stops if the data disagree.
EXPECTED = {5: "0.1235", 10: "0.0545", 20: "0.0335", 200: "0.0283"}
EXPECTED_MLP = "0.0486"


def main():
    d = np.load(DATA, allow_pickle=True).item()
    assert d["op_snr"] == 10.0 and d["n_trials"] == 50 and d["n_bits"] == 20000 and d["n_train"] == 3
    assert sorted(d["pilots"]) == [5, 10, 20, 50, 200, 800]
    a = d["panel_a"]
    mlp, mlp_ci = d["mlp_ref"]
    for p, s in EXPECTED.items():
        assert f"{a[p][0]:.4f}" == s, (p, a[p][0])
    assert f"{mlp:.4f}" == EXPECTED_MLP, mlp
    # The omitted budgets are close to the 200-pilot point (stated in the docstring).
    for p in (50, 800):
        assert abs(a[p][0] - a[200][0]) < 0.0017, p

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

    x = np.arange(len(SHOWN))
    y = np.array([a[p][0] for p in SHOWN])
    e = np.array([a[p][1] for p in SHOWN])

    ax.axhspan(mlp - mlp_ci, mlp + mlp_ci, color=TEAL, alpha=0.16, lw=0, zorder=1)
    ax.axhline(mlp, color=TEAL, ls=(0, (6, 3)), lw=2.2, zorder=2,
               label="MLP, no test-block pilots (mean of 3 nets)")
    ax.errorbar(x, y, yerr=e, color=ORANGE, lw=2.4, marker="o", ms=7, capsize=5,
                capthick=1.6, elinewidth=1.6, zorder=3, label="LS + Viterbi, pilots on the x-axis")

    for xi, yi, p in zip(x, y, SHOWN):
        ax.annotate(EXPECTED[p], (xi, yi), xytext=(9, 3), textcoords="offset points",
                    ha="left", va="bottom", color=ORANGE, fontsize=13, fontweight="bold", zorder=4)

    ax.set_xticks(x, [str(p) for p in SHOWN])
    ax.set_xlim(-0.45, len(SHOWN) - 0.35)
    ax.set_ylim(0, 0.17)
    ax.set_yticks(np.arange(0, 0.17, 0.04))
    ax.set_xlabel("Pilots per block (4 of the 6 budgets tested)", color=INK)
    ax.set_ylabel("Destination payload BER", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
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
