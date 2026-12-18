# Streaming FR1/FR2 experiment: verification on a second host

`README.md`, the scripts, `stream.cpp` and the CSVs at this level are the author's archive
`RelayNet_Streaming_FR1_FR2.zip`, committed unchanged. Status: **exploratory**, not
pre-registered. It is not yet used in the paper or the thesis.

`run_stream.py` does not run from this directory. It needs a working copy of
`supplementary/dfe_study/transfer200` at commit `ca42e5e0` on `chatgpt/ieee-saturation-revision`,
with these files copied in (see `README.md`). `factory_link.py`, `compact_factory.py` and
`factory_46.csv` here differ from that commit's versions. This archive covers fresh trials
400–599 at 14 dB only, and the destination always uses the classical DFE. `nr_budget.py` and
`decompose.py` only post-process CSVs and run here.

## What was checked (2026-12-18)

1. `nr_budget.py` rerun on the archive's traces reproduces `nr_summary.csv`, `pipeline_30.csv` and
   `pipeline_120.csv` byte for byte. Every number in the author's four result tables matches these
   files (one-slot budget: 30 kHz SCS for FR1, 120 kHz for FR2, one OFDM symbol of margin).
2. The benchmark was rerun on the session container (`rerun_container/`, host in `host.txt`).
   Per-frame bit errors, lock points and correct-frame counts are identical to the author's run,
   frame by frame. `decompose.py` asserts this. Only wall-clock times differ.
3. `decompose.py` separates detection from timing. It writes `decompose_summary.csv` and
   `decompose_paired.csv`.

## Findings

- **Detection.** Learned (NN2) minus classical, in percentage points of correct frames, with paired
  bootstrap 95% intervals: +0.28 [0.01, 0.58] at 5 Hz, +0.08 [−0.42, 0.54] at 20 Hz and
  −1.22 [−2.34, −0.38] at 70 Hz. These are identical on both hosts.
- **Timing.** The classical receiver keeps pace with the synthetic 10 Msymbol/s stream: its last frame
  is ready 8 µs after its samples arrive. The learned receiver needs 116.6–118.9 ns per symbol on the
  author's host and 112.0–112.1 ns here, more than the 100 ns symbol period. Its backlog grows through the
  2 ms burst, to a median of 324–368 µs on the author's host and 234 µs here.
- **One-slot deadline percentages depend on the host.**

  | | FR1 classical | FR1 learned | FR2 classical | FR2 learned |
  |---|---|---|---|---|
  | Author's host | 95–96.5% | 68.5–72.5% | 88.5–94% | 8.5–17% |
  | This container | 100% | 85–88.5% | 99–100% | 36.5–42% |

- **Pipelined deadlines are met by every trial on this host (100%).** On the author's host 1–3% miss.
  Typical frame residuals (ready time minus transmission offset) have medians of 0.10–0.12 ms for the
  classical receiver and 0.37–0.41 ms for the learned one. The misses have residuals of 2.2–8.0 ms. These
  are delays of about 2 ms or more, they hit both receivers, and they are consistent with host stalls.
  The schedule starts forwarding only after the 2 ms receive burst, so a receiver whose backlog
  stays below that budget passes. Pipelined pass rates measure host jitter, not the receivers.
- **70 Hz.** At the quarter-coherence limit (1.51 ms) the loss of correct frames is
  −14.6 pp [−16.7, −12.5] on the author's host and −11.1 pp [−12.3, −10.0] here. Of this, only
  −1.2 pp is detection. The rest is frames finished after the limit because of the processing backlog.
- **Lock.** Both receivers lock at a median of 512 symbols. With 128-symbol windows and three
  consecutive clean windows, 512 is the earliest lock observed: 144–150 of 200 trials per cell lock
  there. Lock speed in symbols is therefore indistinguishable at this resolution. The
  54.5 µs vs 61.5–69 µs difference is processing lag, not faster convergence. 9–11 trials per cell
  never meet the lock criterion.

## Wording this supports

Supported: "On one CPU thread, the 94-weight network falls behind a 10 Msymbol/s stream by 12–19%
per symbol, while the linear DFE keeps pace. Its detection matches the DFE at 5 and 20 Hz and is
1.2 points worse at 70 Hz. When forwarding is scheduled after the receive burst, both meet the
deadline. Deadline percentages without pipelining depend on the processor."

Not supported:

- the pass percentages as properties of the receivers;
- that pipelining makes the network approach the classical receiver (pipelining relaxes the
  deadline for both);
- FR2 conclusions about mobility. The channel and Doppler grid are the same for both FR labels;
  only the slot length changes, so 70 Hz is about 2.7 km/h at 28 GHz but 22 km/h at 3.5 GHz.
