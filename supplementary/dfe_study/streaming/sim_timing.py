"""Simulated (not measured) timing for the streaming relay: operation counts and a model processor.

No wall clock is read anywhere. Each receiver's work is counted from stream.cpp, in "slots": one
slot is one multiply, add, compare or multiply-accumulate. A model processor executes S slots per
second. Symbols arrive at the archive's synthetic 10 Msymbol/s in the same chunks as stream.cpp:
64 pilots or 101 payload symbols, plus 12 look-ahead symbols. Processing follows the code exactly:
wait for the chunk, process it symbol by symbol, and decode each 404-symbol frame when its last
symbol is done. Every trial therefore has the same timeline, and a deadline is met either by all
trials or by none. The results are the processor speeds each receiver needs, plus the correct
frames that are ready in time at given speeds. The frame errors come from the detection runs
(trials 400-599 from stream_frames.csv, 600-2599 from frames_600_2599.npz).

Operation counts per symbol (inner loops of stream.cpp; loads, stores, loop control and the
pilot/decision bookkeeping copies are not counted):
  energy E = sum x^2                          46
  forward, per hidden unit                    46
  tanh unit extras, per hidden unit (NN2)      7  (a*v, 1-a*a, v*(.), E-.01, g*g, *(E-.01), +a*a)
  decision and target tests                    2
  error and step: (target-q)*step              2  + 1 division
  update, per hidden unit: eta*g, W += c*x    47  (+1 for v += eta*a in NN2)
  -> DFE (H=1): 143 slots + 1 division
  -> NN2 (H=2): 252 slots + 1 division + 2 tanh
Per 404-symbol frame, the same for both receivers: 404 differential products, 202 x 8 branches x
3 (two signed additions and a compare) = 4848 Viterbi slots, 202 traceback steps, 606 re-encoding
products and 404 output products: 6464 slots.
tanh and division cost T and V slots each. The default is 4 and 4 (a table look-up with
interpolation, a reciprocal by Newton steps). Sensitivity runs use {1, 4, 16} for each.

Deadlines follow nr_budget.py: ready by 2 ms + one slot - one average OFDM symbol (30 kHz FR1,
120 kHz FR2), pipelined: frame i ready by that plus its transmission offset (4096 + 404(i-1))
symbols, quarter-coherence limit 0.423/(4 fD).
Outputs: sim_timing_ops.csv, sim_timing_thresholds.csv, sim_timing_grid.csv,
sim_timing_detection.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TS = 100e-9                                   # s per symbol (10 Msymbol/s)
P, F, FRAME, LOOK = 4096, 38, 404, 12
HZ = (5, 20, 70)
SCS = {"FR1_30kHz": 30, "FR2_120kHz": 120}
FRAME_SLOTS = 404 + 202 * 8 * 3 + 202 + 606 + 404
GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]         # G slots per second


def per_symbol(method, T=4, V=4):
    H = 1 if method == "DFE" else 2
    base = 46 + 46 * H + 2 + 2 + H * 47
    if method == "NN2":
        base += H * 7 + H * 1
    return base + V + (H * T if method == "NN2" else 0)


def deadline_s(scs):
    slot = 15 / scs * 1e-3
    return 2e-3 + slot - slot / 14


def timeline(method, S, T=4, V=4):
    """Ready time of each of the 38 frames (s) on a processor of S slots per second."""
    c, cf = per_symbol(method, T, V) / S, FRAME_SLOTS / S
    now, ready, t = 0.0, [], 0
    while t < P + FRAME * F:
        m = 64 if t < P else 101
        now = max(now, (t + m + LOOK) * TS) + m * c
        t += m
        if t > P and (t - P) % FRAME == 0:
            now += cf
            ready.append(now)
    return np.array(ready)


OFFSET = (P + FRAME * np.arange(F)) * TS      # transmission offset of frame i in the outgoing burst


def checks(method, S, T=4, V=4):
    r = timeline(method, S, T, V)
    out = {"last_ready_ms": r[-1] * 1e3}
    for name, scs in SCS.items():
        out[f"one_slot_{name}"] = bool(r[-1] <= deadline_s(scs))
        out[f"pipelined_{name}"] = bool((r - OFFSET).max() <= deadline_s(scs))
    for hz in HZ:
        out[f"frames_in_time_{hz}Hz"] = int((r <= .423 / (4 * hz)).sum())
    return out


def threshold(method, test, T=4, V=4):
    lo, hi = 1e7, 1e12                        # slots per second
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if test(timeline(method, mid, T, V)) else (mid, hi)
    return hi / 1e9


CRITERIA = {"one_slot_" + n: (lambda s: (lambda r: r[-1] <= deadline_s(s)))(scs) for n, scs in SCS.items()}
CRITERIA.update({"pipelined_" + n: (lambda s: (lambda r: (r - OFFSET).max() <= deadline_s(s)))(scs)
                 for n, scs in SCS.items()})
CRITERIA.update({f"all_frames_by_quarter_coherence_{hz}Hz": (lambda h: (lambda r: r[-1] <= .423 / (4 * h)))(hz)
                 for hz in (5, 20)})

if __name__ == "__main__":
    ops = [dict(method=m, slots_per_symbol=per_symbol(m), frame_slots=FRAME_SLOTS,
                slots_per_payload_symbol=per_symbol(m) + FRAME_SLOTS / FRAME,
                keep_pace_gslots=(per_symbol(m) + FRAME_SLOTS / FRAME) / TS / 1e9) for m in ("DFE", "NN2")]
    pd.DataFrame(ops).to_csv(HERE / "sim_timing_ops.csv", index=False, float_format="%.6g")

    rows = []
    for T in (1, 4, 16):
        for V in (1, 4, 16):
            for name, test in CRITERIA.items():
                d, n = threshold("DFE", test, T, V), threshold("NN2", test, T, V)
                rows.append(dict(tanh_slots=T, division_slots=V, criterion=name, dfe_gslots=d, nn2_gslots=n, ratio=n / d))
            kp = {m: (per_symbol(m, T, V) + FRAME_SLOTS / FRAME) / TS / 1e9 for m in ("DFE", "NN2")}
            rows.append(dict(tanh_slots=T, division_slots=V, criterion="keep_pace", dfe_gslots=kp["DFE"],
                             nn2_gslots=kp["NN2"], ratio=kp["NN2"] / kp["DFE"]))
    TH = pd.DataFrame(rows)
    TH.to_csv(HERE / "sim_timing_thresholds.csv", index=False, float_format="%.6g")

    G = pd.DataFrame([dict(gslots=S, method=m, **checks(m, S * 1e9)) for S in GRID for m in ("DFE", "NN2")])
    G.to_csv(HERE / "sim_timing_grid.csv", index=False, float_format="%.6g")

    # Correct frames ready by the quarter-coherence limit, pooled over trials 400-2599.
    old = pd.read_csv(HERE / "stream_frames.csv")
    e_old = np.stack([np.stack([old.query("hz==@hz and method==@m").sort_values(["trial", "frame"])
                                .errors.to_numpy().reshape(-1, F) for m in ("DFE", "NN2")], 1) for hz in HZ], 1)
    new = np.load(HERE / "frames_600_2599.npz")
    assert list(new["hz"]) == list(HZ) and list(new["methods"]) == ["DFE", "NN2"]
    ok = np.concatenate([e_old, new["errors"]]) == 0          # [trial, hz, method, frame]
    det = []
    speeds = [("each receiver at its keep-pace speed", None)] + [(f"{S:g} G slots/s", S) for S in GRID]
    for label, S in speeds:
        for h, hz in enumerate(HZ):
            K = {}
            for k, m in enumerate(("DFE", "NN2")):
                lim = .423 / (4 * hz)
                # Keeping pace exactly: frame i is ready when its last symbol and the look-ahead arrive.
                r = OFFSET + (FRAME + LOOK) * TS if S is None else timeline(m, S * 1e9)
                K[m] = int((r <= lim).sum())
            x = (ok[:, h, 1, :K["NN2"]].sum(1) - ok[:, h, 0, :K["DFE"]].sum(1)) / F * 100
            boot = np.random.default_rng([20261218, h, len(det)]).choice(x, (20000, len(x))).mean(1)
            lo, hi = np.quantile(boot, [.025, .975])
            det.append(dict(processor=label, hz=hz, trials=len(x), frames_in_time_dfe=K["DFE"],
                            frames_in_time_nn2=K["NN2"], nn2_minus_dfe_pp=x.mean(), ci95_low=lo, ci95_high=hi))
    D = pd.DataFrame(det)
    D.to_csv(HERE / "sim_timing_detection.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(pd.DataFrame(ops).to_string(index=False))
        print(TH.query("tanh_slots==4 and division_slots==4").to_string(index=False))
        print(TH.groupby("criterion").ratio.agg(["min", "max"]).to_string())
        print(G.to_string(index=False))
        print(D.to_string(index=False))
