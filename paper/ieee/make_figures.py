"""Paper versions of the figures the defense deck (V32) and the seminar (v11) added.

Run from the repository root:  python paper/ieee/make_figures.py

Writes into paper/ieee/figures/:
  fig_chain.pdf        hop 1 of the composite channel, one seeded realization stage by stage
                       (defense V32 slide 6, seminar v11 slide 11); reads
                       supplementary/seminar/seminar_constellations.json. Illustration, not BER data.
  fig_levels.pdf       (a) the four noiseless channel-2 levels for x = +1 against the zero
                       threshold (V32 slide 20); (b) the Rapp curve with the channel-3 levels
                       (V32 slides 24-25). Computed from the stated taps and amplifier law.
  fig_pilot_sweep.pdf  LS + Viterbi BER against the pilot budget with 95% intervals at every
                       point and the pilot-free MLP with its band (seminar v11 slide 18, V32
                       slide 30); reads e6_unknown_channel_results/e6_partial_ported_results.npy,
                       the committed data of thesis Fig. 6.5(a), all six budgets.
  figure_values.tex    the numbers the paper quotes from these figures, as macros.

Every quoted number is asserted against the value the decks and the thesis (main) print, so a
change in the data stops the script instead of changing the paper silently. PDFs carry no
creation date; rerunning gives identical files.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
CONST = ROOT / "supplementary" / "seminar" / "seminar_constellations.json"
PILOTS = ROOT / "e6_unknown_channel_results" / "e6_partial_ported_results.npy"

COLW = 3.45   # IEEE column width, inches
TEXTW = 7.16  # IEEE text width, inches
INK, TEAL, ORANGE, GREY = "#142B3A", "#007C80", "#B65431", "#7A8A93"

plt.rcParams.update({
    "font.family": "Liberation Serif",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "pdf.fonttype": 42,
})
SAVE = dict(metadata={"CreationDate": None, "Creator": None, "Producer": None},
            bbox_inches="tight", pad_inches=0.02)


def rapp(r, a_sat=1.2):
    return r / np.sqrt(1 + (r / a_sat) ** 2)


def levels(taps):
    """Noiseless sample for x[k] = +1 under the four histories (x[k-1], x[k-2])."""
    h = np.asarray(taps, float) / np.linalg.norm(taps)
    hist = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    return h, [(s1, s2, h[0] + s1 * h[1] + s2 * h[2]) for s1, s2 in hist]


def fig_chain(values):
    d = json.loads(CONST.read_text())
    p = d["params"]
    assert p["seed"] == 2026 and p["snr_db"] == 10.0 and p["theta_rad"] == 0.65 and p["pa_sat"] == 1.2
    assert p["taps_unnormalized"] == [1.0, 0.5, 0.35]
    ideal = np.array(d["ideal"])
    isi = np.array(d["after_isi"])
    pa = np.array(d["after_compression"])
    rot = np.array(d["after_rotation"])
    rx = np.array(d["received"])
    # The largest level and what the amplifier leaves of it (stated in the caption).
    assert f"{isi[:, 0].max():.2f}" == "1.58" and f"{pa[:, 0].max():.2f}" == "0.96"

    fig, axs = plt.subplots(1, 4, figsize=(TEXTW, 2.05), sharex=True, sharey=True)
    panels = [
        ("(a) DBPSK symbols", ideal, None),
        ("(b) after three-tap ISI", isi, None),
        ("(c) after the Rapp amplifier", pa, None),
        ("(d) after phase and AWGN", rot, rx),
    ]
    for ax, (title, pts, cloud) in zip(axs, panels):
        ax.axhline(0, color=GREY, lw=0.4, zorder=0)
        ax.axvline(0, color=GREY, lw=0.4, zorder=0)
        if cloud is not None:
            ax.scatter(cloud[:, 0], cloud[:, 1], s=2.2, color=TEAL, alpha=0.45, lw=0, zorder=1)
        ax.scatter(pts[:, 0], pts[:, 1], s=14, color=ORANGE if cloud is None else INK,
                   edgecolor="white", lw=0.4, zorder=2)
        ax.set_title(title, pad=3)
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_aspect("equal")
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.set_xlabel("in-phase")
    axs[0].set_ylabel("quadrature")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "fig_chain.pdf", **SAVE)
    plt.close(fig)
    values.update({
        "ChainTapsRaw": ", ".join(f"{t:g}" for t in p["taps_unnormalized"]),
        "ChainTapsNorm": ", ".join(f"{t:.2f}" for t in p["taps_normalized"]),
        "ChainTheta": "0.65",
        "ChainLevelTop": f"{isi[:, 0].max():.2f}",
        "ChainLevelTopPa": f"{pa[:, 0].max():.2f}",
        "ChainNsym": str(len(rx)),
    })


def fig_levels(values):
    # Layer 2 (defense V32: channel 2): fixed ISI, h proportional to [1, 0.7, 0.5]  (V32 slide 20; thesis Eq. for the floor).
    h2, lv2 = levels([1.0, 0.7, 0.5])
    assert [f"{v:.3f}" for *_, v in lv2] == ["1.668", "0.910", "0.606", "-0.152"]
    assert [f"{t:.3f}" for t in h2] == ["0.758", "0.531", "0.379"]
    # Fixed composite (defense V32: channel 3), h proportional to [1, 0.6, 0.4], then the Rapp amplifier (V32 slide 24).
    h3, lv3 = levels([1.0, 0.6, 0.4])
    pos = [v for *_, v in lv3 if v > 1e-12]
    after = [rapp(v) for v in pos]
    shrink = [100 * (1 - a / v) for v, a in zip(pos, after)]
    assert [f"{v:.2f}" for v in pos] == ["1.62", "0.97", "0.65"]
    assert [f"{a:.2f}" for a in after] == ["0.96", "0.76", "0.57"]
    assert [f"{s:.0f}" for s in shrink] == ["41", "22", "12"]
    assert abs(lv3[3][2]) < 1e-12  # the fourth history cancels exactly: h0 = h1 + h2

    fig, (a, b) = plt.subplots(1, 2, figsize=(COLW, 1.75), gridspec_kw={"width_ratios": [1, 1.15]})
    # (a) four levels on a line, threshold at zero.
    a.axvline(0, color=INK, lw=0.8, ls=(0, (3, 2)))
    for i, (s1, s2, v) in enumerate(lv2):
        c = ORANGE if v < 0 else TEAL
        a.plot([0, v], [i, i], color=c, lw=0.9, alpha=0.5)
        a.scatter([v], [i], s=16, color=c, zorder=3)
        a.text(v + (0.12 if v >= 0 else -0.12), i, f"{v:.3f}".replace("-", "\u2212"), va="center",
               ha="left" if v >= 0 else "right", fontsize=6.5, color=c)
    a.set_yticks(range(4), [f"{'+' if s1 > 0 else '−'}1, {'+' if s2 > 0 else '−'}1" for s1, s2, _ in lv2])
    a.set_ylim(3.6, -0.6)
    a.set_xlim(-1.0, 2.45)
    a.set_xticks([0, 1, 2])
    a.set_xlabel("noiseless sample")
    a.set_ylabel("$x[k-1],\\,x[k-2]$", labelpad=1)
    a.set_title("(a) layer 2, $x[k]=+1$", pad=3)
    # (b) the amplifier squeezes the channel-3 levels.
    r = np.linspace(0, 2.2, 200)
    b.plot(r, r, color=GREY, lw=0.7, ls=(0, (4, 2)), label="linear")
    b.plot(r, rapp(r), color=TEAL, lw=1.2, label="Rapp, $A=1.2$")
    b.axhline(1.2, color=GREY, lw=0.5, ls=":")
    for v, w in zip(pos, after):
        b.plot([v, v], [0, w], color=ORANGE, lw=0.6, ls=":")
        b.plot([0, v], [w, w], color=ORANGE, lw=0.6, ls=":")
        b.scatter([v], [w], s=14, color=ORANGE, zorder=3)
    b.set_xlim(0, 2.2)
    b.set_ylim(0, 1.6)
    b.set_xticks([0, 0.5, 1, 1.5, 2])
    b.set_yticks([0, 0.5, 1, 1.5])
    b.set_xlabel("amplifier input $r$")
    b.set_ylabel("output $g_A(r)$", labelpad=1)
    b.set_title("(b) fixed composite", pad=3)
    b.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2)
    for ax in (a, b):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(OUT / "fig_levels.pdf", **SAVE)
    plt.close(fig)
    values.update({
        "TapsTwo": ", ".join(f"{t:.3f}" for t in h2),
        "LvTwoA": f"{lv2[0][2]:.3f}", "LvTwoB": f"{lv2[1][2]:.3f}",
        "LvTwoC": f"{lv2[2][2]:.3f}", "LvTwoD": f"{lv2[3][2]:.3f}",
        "LvThreeA": f"{pos[0]:.2f}", "LvThreeB": f"{pos[1]:.2f}", "LvThreeC": f"{pos[2]:.2f}",
        "LvThreeAout": f"{after[0]:.2f}", "LvThreeBout": f"{after[1]:.2f}", "LvThreeCout": f"{after[2]:.2f}",
        "LvThreeAshr": f"{shrink[0]:.0f}", "LvThreeBshr": f"{shrink[1]:.0f}", "LvThreeCshr": f"{shrink[2]:.0f}",
    })


def fig_pilot_sweep(values):
    d = np.load(PILOTS, allow_pickle=True).item()
    assert d["op_snr"] == 10.0 and d["n_trials"] == 50 and d["n_bits"] == 20000 and d["n_train"] == 3
    a = d["panel_a"]
    budgets = sorted(a)
    assert budgets == [5, 10, 20, 50, 200, 800]
    mlp, mlp_ci = d["mlp_ref"]
    # Values and 95% half-widths the thesis (main, Sec. 6.3 and Fig. 6.5) and both decks quote.
    expect = {5: ("0.1235", "0.0304"), 10: ("0.0545", "0.0108"), 20: ("0.0335", None),
              50: (None, "0.0011"), 200: ("0.0283", None)}
    for p, (m, e) in expect.items():
        if m:
            assert f"{a[p][0]:.4f}" == m, (p, a[p][0])
        if e:
            assert f"{a[p][1]:.4f}" == e, (p, a[p][1])
    assert f"{mlp:.4f}" == "0.0486"

    x = np.array(budgets, float)
    y = np.array([a[p][0] for p in budgets])
    e = np.array([a[p][1] for p in budgets])
    fig, ax = plt.subplots(figsize=(COLW, 2.25))
    ax.axhspan(mlp - mlp_ci, mlp + mlp_ci, color=TEAL, alpha=0.18, lw=0)
    ax.axhline(mlp, color=TEAL, ls=(0, (5, 2.5)), lw=1.2, label="MLP, no pilots (3 nets)")
    ax.errorbar(x, y, yerr=e, color=ORANGE, marker="o", ms=3.5, capsize=2.5, elinewidth=0.9,
                capthick=0.9, label="LS + Viterbi, $P$ pilots")
    for p in (5, 10, 20, 200):
        ax.annotate(f"{a[p][0]:.4f}", (p, a[p][0]), xytext=(4, 3), textcoords="offset points",
                    fontsize=6.5, color=ORANGE)
    ax.set_xscale("log")
    ax.set_xticks(x, [str(p) for p in budgets])
    ax.minorticks_off()
    ax.set_xlim(3.8, 1100)
    ax.set_ylim(0, 0.165)
    ax.set_xlabel("pilots per block $P$")
    ax.set_ylabel("destination payload BER")
    ax.grid(axis="y", color="#D5DCDC", lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_pilot_sweep.pdf", **SAVE)
    plt.close(fig)
    values.update({"PilotMlpCI": f"{mlp_ci:.4f}"})


def main():
    values = {}
    fig_chain(values)
    fig_levels(values)
    fig_pilot_sweep(values)
    lines = ["% Generated by paper/ieee/make_figures.py from committed data; do not edit."]
    lines += [f"\\newcommand{{\\fv{k}}}{{{v}}}" for k, v in values.items()]
    (OUT / "figure_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote", ", ".join(["fig_chain.pdf", "fig_levels.pdf", "fig_pilot_sweep.pdf", "figure_values.tex"]))


if __name__ == "__main__":
    main()
