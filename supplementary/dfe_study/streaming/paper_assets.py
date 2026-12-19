r"""Tables, macros and the figure of the streaming trials in the IEEE paper, from committed CSVs only.

Usage: python supplementary/dfe_study/streaming/paper_assets.py   (from anywhere)
Writes into paper/ieee/figures/:
  stream_values.tex   macros \st... used in the text of main.tex and supplementary.tex
  stream_table.tex    rows of the main paper's Table (tuned receivers, correct frames, 14 dB)
  stream_tests.tex    rows of the supplement's table of paired differences against DFE-22
  stream_timing.tex   rows of the supplement's table of processor speed needed (counted operations)
  stream_snr.pdf      supplement figure: tuned SNR sweep, frame errors and NN2 - DFE-22
Nothing is simulated here; every number is read from the CSVs named below.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                # noqa: E402
import numpy as np                             # noqa: E402
import pandas as pd                            # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "paper" / "ieee" / "figures"
HZ = (5, 20, 70)
WORD = {5: "Five", 20: "Twenty", 70: "Seventy"}
mac = []


def m(name, value):
    mac.append(f"\\newcommand{{\\st{name}}}{{{value}}}")


def pp(x):
    """Percentage points, two decimals rounded half up (as in VERIFY.md), true minus sign."""
    from decimal import Decimal, ROUND_HALF_UP
    s = str(Decimal(f"{x:.10f}").quantize(Decimal("0.01"), ROUND_HALF_UP))
    s = "0.00" if s == "-0.00" else s
    return ("$-$" + s[1:]) if s.startswith("-") else s


def ci(lo, hi):
    return f"[{pp(lo)}, {pp(hi)}]"


# ---------------------------------------------------------------- repeated host timing
R = pd.read_csv(HERE / "repeat_timing_summary.csv")
nn_fr2 = R.query("method == 'NN2' and metric == 'one_slot_FR2_120kHz'")
dfe_one = R.query("method == 'DFE' and metric in ('one_slot_FR1_30kHz', 'one_slot_FR2_120kHz')")
nn_ns = R.query("method == 'NN2' and metric == 'ns_per_symbol'")
dfe_ns = R.query("method == 'DFE' and metric == 'ns_per_symbol'")
# the original run lies outside the ten repeats in every one-slot and per-symbol-time cell
assert not R[R.metric.str.startswith("one_slot") | (R.metric == "ns_per_symbol")].author_inside_range.any()
m("RepNNlo", f"{nn_fr2['min'].min() / 2:g}"); m("RepNNhi", f"{nn_fr2['max'].max() / 2:g}")
m("RepDFElo", f"{dfe_one['min'].min() / 2:g}"); m("RepDFEhi", f"{dfe_one['max'].max() / 2:g}")
m("NsNNlo", f"{nn_ns['min'].min():.1f}"); m("NsNNhi", f"{nn_ns['max'].max():.1f}")
m("NsDFE", f"{dfe_ns['median'].median():.1f}")

# ---------------------------------------------------------------- simulated timing (operation counts)
S = pd.read_csv(HERE / "sim_timing_thresholds.csv")
s4 = S.query("tanh_slots == 4 and division_slots == 4").set_index("criterion")
m("Ratio", f"{s4.loc['one_slot_FR2_120kHz', 'ratio']:.2f}")
m("RatioLo", f"{S.ratio.min():.2f}"); m("RatioHi", f"{S.ratio.max():.2f}")
rows = []
for crit, label in [("keep_pace", "Keep pace with the stream"), ("one_slot_FR1_30kHz", "One slot, 30 kHz (FR1)"),
                    ("one_slot_FR2_120kHz", "One slot, 120 kHz (FR2)"), ("pipelined_FR1_30kHz", "Pipelined, 30 kHz"),
                    ("pipelined_FR2_120kHz", "Pipelined, 120 kHz")]:
    r = s4.loc[crit]
    rows.append(f"{label} & {r.dfe_gslots:.2f} & {r.nn2_gslots:.2f} & {r.ratio:.2f}\\\\")
(OUT / "stream_timing.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- new trials 600-2599
N = pd.read_csv(HERE / "new_seeds_summary.csv").set_index("hz")
for hz in HZ:
    r = N.loc[hz]
    m(f"New{WORD[hz]}", pp(r.pooled_pp)); m(f"New{WORD[hz]}CI", ci(r.ci95_low, r.ci95_high))
    m(f"NewRuns{WORD[hz]}", int(r.runs_positive))
    m(f"NewBerDFE{WORD[hz]}", f"{r.ber_dfe * 1e3:.2f}"); m(f"NewBerNN{WORD[hz]}", f"{r.ber_nn2 * 1e3:.2f}")
    m(f"Orig{WORD[hz]}", pp(r.original_pp))

# ---------------------------------------------------------------- equal cost (small_net) and inputs (dfe_inputs)
E = pd.read_csv(HERE / "small_net_summary.csv").set_index("hz")
for hz in HZ:
    r = E.loc[hz]
    m(f"Eq{WORD[hz]}", pp(r.NN22_minus_DFE46_pp)); m(f"Eq{WORD[hz]}CI", ci(r.NN22_minus_DFE46_ci_low, r.NN22_minus_DFE46_ci_high))
D = pd.read_csv(HERE / "dfe_inputs_tests.csv").query("hz == 70").set_index("test")
for key, name in [("replication_S8D6_minus_S17D12", "InRep"), ("M3_fewer_decisions", "InDec"),
                  ("M3_shorter_sample_window", "InWin"), ("M2_genie_S8D6_minus_S17D12", "InGenie")]:
    r = D.loc[key]
    m(name, pp(r.estimate)); m(name + "CI", ci(r.ci95_low, r.ci95_high))
r = D.loc["M1_closure_fraction"]
m("InClose", f"{r.estimate:.2f}"); m("InCloseCI", f"[{r.ci95_low:.2f}, {r.ci95_high:.2f}]")

# ---------------------------------------------------------------- tuned receivers, 14 dB, trials 4600-6599
Sm = pd.read_csv(HERE / "tiny_lstm_summary.csv")
NAME = {"DFE46": "DFE (46 inputs)", "DFE22": "DFE-22", "NN94": "NN2 (94 weights)", "NN22": "NN2-22",
        "TF_full": "Transformer", "TF_causal": "Transformer, causal mask", "LSTM": "LSTM", "BiLSTM": "BiLSTM"}
PARAMS = {"DFE46": 46, "NN94": 94}                         # 46 coefficients; 2 x 46 weights + 2 output weights
assert Sm.query("receiver == 'DFE46'").slots.eq(147).all() and Sm.query("receiver == 'NN94'").slots.eq(264).all()
rows = []
best70 = Sm.query("hz == 70").sort_values("correct_pct", ascending=False).receiver.iloc[0]
assert best70 == "DFE22"
for rcv in NAME:
    g = Sm.query("receiver == @rcv").set_index("hz")
    par = PARAMS.get(rcv, g.params.iloc[0])
    cells = []
    for hz in HZ:
        v = f"{g.loc[hz, 'correct_pct']:.2f}"
        col = Sm.query("hz == @hz").correct_pct
        cells.append(f"\\textbf{{{v}}}" if g.loc[hz, "correct_pct"] == col.max() else v)
    rows.append(f"{NAME[rcv]} & {int(par)} & " + f"{int(g.slots.iloc[0]):,}".replace(",", "{,}") + " & "
                + " & ".join(cells) + "\\\\")
    if rcv == "NN22":
        rows.append("\\midrule")
(OUT / "stream_table.tex").write_text("\n".join(rows) + "\n")
slots = Sm.drop_duplicates("receiver").set_index("receiver").slots
seq = slots[["TF_full", "TF_causal", "LSTM", "BiLSTM"]] / slots["DFE22"]
m("SeqLo", f"{seq.min():.0f}"); m("SeqHi", f"{seq.max():.0f}")
m("NNcost", f"{slots['NN94'] / slots['DFE22']:.1f}")

# paired differences against DFE-22 (each from the CSV of the script that ran the test)
T1 = pd.read_csv(HERE / "tuned_steps_tests.csv").query("metric == 'correct_pp'")
T2 = pd.read_csv(HERE / "tiny_transformer_tests.csv").query("metric == 'correct_pp'")
T3 = pd.read_csv(HERE / "tiny_lstm_tests.csv").query("metric == 'correct_pp'")


def diff(a, hz, against="DFE22"):
    for T in (T1, T2, T3):
        q = T[(T.hz == hz) & (T.comparison == f"{a}* - {against}*")]
        if len(q):
            r = q.iloc[0]; return r.estimate, r.ci95_low, r.ci95_high, int(r.runs_positive)
        q = T[(T.hz == hz) & (T.comparison == f"{against}* - {a}*")]
        if len(q):
            r = q.iloc[0]; return -r.estimate, -r.ci95_high, -r.ci95_low, 10 - int(r.runs_positive)
    raise KeyError(a)


rows = []
for rcv in ("DFE46", "NN94", "NN22", "TF_full", "TF_causal", "LSTM", "BiLSTM"):
    cells = []
    for hz in HZ:
        e, lo, hi, runs = diff(rcv, hz)
        cells.append(f"{pp(e)} {ci(lo, hi)}")
    rows.append(f"{NAME[rcv]} & " + " & ".join(cells) + "\\\\")
(OUT / "stream_tests.tex").write_text("\n".join(rows) + "\n")
e, lo, hi, _ = diff("NN94", 5); m("TunedFive", pp(e)); m("TunedFiveCI", ci(lo, hi))
e, lo, hi, _ = diff("NN22", 5); m("TunedSmallFive", pp(e)); m("TunedSmallFiveCI", ci(lo, hi))
B1 = pd.read_csv(HERE / "tuned_steps_tests.csv").query("metric == 'ber' and hz == 5")
assert (B1.ci95_low < 0).all() and (B1.ci95_high > 0).all()      # BER differences at 5 Hz are unresolved
e, lo, hi, _ = diff("BiLSTM", 70); m("BiSeventy", pp(-e)); m("BiSeventyCI", ci(-hi, -lo))
e, lo, hi, _ = diff("BiLSTM", 70, "NN94"); m("BiNN", pp(e)); m("BiNNCI", ci(lo, hi))
e, lo, hi, _ = diff("TF_full", 70, "TF_causal"); m("MaskSeventy", pp(e))
e, lo, hi, _ = diff("DFE22", 70, "DFE46"); m("ShortSeventy", pp(e)); m("ShortSeventyCI", ci(lo, hi))
e, lo, hi, _ = diff("NN94", 70); m("TunedSeventy", pp(e)); m("TunedSeventyCI", ci(lo, hi))
for rcv, nm in (("TF_full", "TF"), ("LSTM", "LS")):
    e, lo, hi, _ = diff(rcv, 70); m(f"{nm}Seventy", pp(-e))

# ---------------------------------------------------------------- SNR sweep
W = pd.read_csv(HERE / "snr_sweep_tests.csv").query("comparison == 'NN94* - DFE22*'")
c = W.query("metric == 'correct_pp'")
better = {hz: c.query("hz == @hz and ci95_low > 0").snr.tolist() for hz in HZ}
assert better[70] == [] and better[5] == list(range(9, 17)) and better[20] == list(range(10, 15))
m("SnrPeak", pp(c.estimate.max()))
b = W.query("metric == 'ber'")
assert (b.ci95_high > 0).all() and int((b.ci95_low > 0).sum()) == 53
m("SnrBerWorse", int((b.ci95_low > 0).sum())); m("SnrCells", len(b))
Sw = pd.read_csv(HERE / "snr_sweep_summary.csv")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
TEAL, ORANGE = "#006c78", "#bc4305"
STY = {"DFE22": (TEAL, "-", "DFE-22 (75 ops)"), "DFE46": (TEAL, "--", "DFE, 46 inputs (147)"),
       "NN22": (ORANGE, "-", "NN2-22 (144)"), "NN94": (ORANGE, "--", "NN2, 94 weights (264)")}
fig, ax = plt.subplots(2, 3, figsize=(7.05, 3.7), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]},
                       layout="constrained")
for j, hz in enumerate(HZ):
    a = ax[0, j]
    for rcv, (col, ls, lab) in STY.items():
        d = Sw.query("hz == @hz and receiver == @rcv").sort_values("snr")
        a.semilogy(d.snr, 100 - d.correct_pct_tuned, color=col, ls=ls, lw=1.2, label=lab)
    a.set_title(f"{hz} Hz", fontsize=8.5, weight="bold"); a.set_ylim(.03, 150); a.grid(axis="y", alpha=.25)
    if j == 0:
        a.set_ylabel("Frames with errors (%)")
    bx = ax[1, j]
    d = c.query("hz == @hz").sort_values("snr")
    bx.fill_between(d.snr, d.ci95_low, d.ci95_high, color="#bdbdbd", lw=0, alpha=.7)
    bx.plot(d.snr, d.estimate, color="#222222", lw=1.1)
    bx.axhline(0, color="#666666", lw=.8, ls=(0, (4, 3)))
    bx.grid(axis="y", alpha=.25); bx.set_xlabel("SNR per hop (dB)"); bx.set_xticks(range(0, 21, 4))
    if j == 0:
        bx.set_ylabel("NN2 $-$ DFE-22\n(points)")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncol=4, frameon=False, fontsize=7.5)
fig.savefig(OUT / "stream_snr.pdf", metadata={"CreationDate": None})
plt.close(fig)

(OUT / "stream_values.tex").write_text("% generated by supplementary/dfe_study/streaming/paper_assets.py\n"
                                       + "\n".join(mac) + "\n")
print("\n".join(mac))
