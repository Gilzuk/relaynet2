# Streaming FR1/FR2 experiment: verification, replication and simulated timing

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

## Ten repetitions on one host (`repeat_timing.py`)

The author asked whether the gap between the two hosts is chance. `repeat_timing.py` reran the
benchmark ten times on the session container: same code, same 1,200 trials, same seeds, one
process per run. Bit errors were identical in every run (asserted), so only timing varies. Outputs
are `repeat_timing_runs.csv` (per run), `repeat_timing_summary.csv` (range over runs and the
author's value) and `repeat_timing_trials.csv.gz` (per trial).

- **Systematic in every run.** The classical receiver keeps pace: 100.37–100.42 ns per symbol
  against the 100 ns period. The learned receiver never does: its run medians range from 101.2 to
  111.5 ns per symbol.
- **Chance, for the learned receiver's deadline percentages.** On the same machine its one-slot
  pass rate ranges over 36–94% (median 69%) for FR2 at 120 kHz and 81.5–100% (median 98%) for FR1
  at 30 kHz. The classical receiver stays at 98.5–100% in both. A run's speed moves all three
  Doppler values together, within 2.1 ns per symbol, and its speed ranks its FR2 pass count
  (Spearman −0.92). This points to the host's state during the run, not the channel. 190–194 of
  the 200 trials miss the FR2 deadline in some runs and pass in others.
- **Why the learned receiver is so sensitive.** Backlogged from the start, its last frame is ready
  after about 19,460 symbols × its per-symbol time. The FR2 deadline therefore holds up to
  108.7 ns per symbol and the FR1 deadline up to 126.6. The learned receiver runs at 101–119 ns,
  across the FR2 threshold, so a few percent of CPU speed decides the outcome. The classical
  receiver is far below either threshold.
- **The author's run lies outside all ten runs in every one-slot and per-symbol-time cell.** (Of the
  pipelined cells, one is inside: the DFE at 70 Hz, FR1, 199 of 200.) Learned FR2 passed 17–34 trials,
  against a minimum of 72–77 here. Classical one-slot passed 177–193, against a minimum of 197. The
  author's host was systematically slower or busier during that run. One run on one machine cannot
  tell which.
- **Pipelined.** At least 198 of 200 in every run and cell, for both receivers.

## New channels and noise: 2,000 fresh trials (`new_seeds.py`)

The ten repetitions above reuse the same seeds and test timing only. To test whether the detection
result is chance, `new_seeds.py` ran trials 600–2599: ten runs of 200, with channels, bits and
noise never used before (all earlier runs used IDs ≤ 599). The protocol, metric and verdict rule
were committed before the first run (`c1362e51`). Outputs: `new_seeds_trials.csv.gz`,
`new_seeds_runs.csv`, `new_seeds_summary.csv`.

Primary metric: NN2 − DFE in correct relay frames (percentage points of 38), pooled, with paired
bootstrap 95% intervals.

| Doppler | Original, trials 400–599 | New, trials 600–2599 | Runs with NN2 ahead | Verdict |
|---|---|---|---|---|
| 5 Hz | +0.28 [0.01, 0.58] | +0.16 [0.10, 0.23] | 9 of 10 | replicated |
| 20 Hz | +0.08 [−0.42, 0.54] | +0.03 [−0.06, 0.11] | 5 of 10 | consistent (no difference) |
| 70 Hz | −1.22 [−2.34, −0.38] | −1.86 [−2.22, −1.51] | 0 of 10 | replicated (all 10 runs exclude zero) |

**Post hoc** (`new_seeds_posthoc.py`, added after reading the result, because frame counts and BER
disagree at 5 Hz):

- Relay BER on the new trials. The learned receiver is higher at every Doppler:
  - 5 Hz: 1.86e-3 vs 1.63e-3, difference [3.1e-5, 4.7e-4];
  - 20 Hz: 2.56e-3 vs 2.15e-3, difference [1.3e-4, 7.8e-4];
  - 70 Hz: 1.01e-2 vs 4.6e-3.
- Most trials have no errors at all: 96–97% at 5 and 20 Hz, and 87–91% at 70 Hz. The worst 5% of
  trials hold 93–100% of all errors.
- At 5 Hz the learned receiver has fewer bit errors in 54 trials and more in 22. Its losses are
  larger, so it wins more often but loses more bits overall.
- Per run, BER varies by a factor of up to 70 at 5 Hz (6.1e-5 to 4.2e-3 for the DFE). A single
  200-trial run is a noisy estimate.
- Frames correct and ready by the quarter-coherence limit fall 5.7 points at 70 Hz on these runs,
  against 11.1 and 14.6 on earlier runs. This metric depends on host timing.

## Simulated timing, no wall clock (`sim_timing.py`)

At the author's request, timing is now modelled rather than measured. Decisions do not depend on
time, so they are reused unchanged: frames for trials 400–599 come from `stream_frames.csv`, and
for 600–2599 from `frames_600_2599.npz`. `frame_errors.py` recomputed those by batch decoding and
asserts they match `new_seeds_trials.csv.gz` for every trial.

**Model.**
- Work is counted from `stream.cpp` in slots. One slot is one multiply, add, compare or MAC.
- Each symbol costs 147 slots for the DFE (143 plus a division) and 264 for NN2 (252, plus a
  division and two tanh).
- Each 404-symbol frame costs 6,464 slots for both receivers, mostly the Viterbi decoder. That is
  16 slots per payload symbol.
- tanh and division cost 4 slots each by default.
- A model processor runs S slots per second. Symbols arrive at 10 Msymbol/s in the same chunks
  and with the same look-ahead as the code.
- Every trial has the same timeline, so each deadline is met by all trials or by none.

**Processor speed each receiver needs** (G slots/s; tanh and division at 4 slots):

| Criterion | DFE | NN2 | NN2 / DFE |
|---|---|---|---|
| Keep pace with the stream | 1.63 | 2.80 | 1.72 |
| One-slot deadline, FR1 30 kHz | 1.26 | 2.19 | 1.73 |
| One-slot deadline, FR2 120 kHz | 1.48 | 2.55 | 1.73 |
| Pipelined, FR1 30 kHz | 0.71 | 1.23 | 1.73 |
| Pipelined, FR2 120 kHz | 0.77 | 1.34 | 1.73 |

With tanh and division each set to 1, 4 or 16 slots, the ratio stays between 1.63 and 1.90. All
thresholds scale linearly with the symbol rate. The table is in `sim_timing_thresholds.csv`.

**What follows.**
- On any processor between 1.48 and 2.55 G slots/s, the DFE meets the FR2 one-slot deadline in
  every trial and NN2 in none. Above 2.55 both meet it; below 1.48 neither does.
- Pipelining halves the speed both receivers need. It does not close the 1.73× gap.
- Correct frames ready by the quarter-coherence limit (2,200 trials, `sim_timing_detection.csv`):
  - When each receiver keeps pace, the difference is the detection difference alone:
    +0.17 [0.11, 0.24] points at 5 Hz, +0.03 [−0.06, 0.12] at 20 Hz, and −0.59 [−0.76, −0.44] at
    70 Hz, where only the first 27 frames can arrive in time.
  - At 70 Hz on slower processors, the frames that miss the limit dominate: −10.6 points at
    2.5 G slots/s and −23.2 at 2.0 (`sim_timing_grid.csv`).

**Cross-check only, not used above.** The wall-clock runs put NN2 at 101–119 ns per symbol, which
in this model is 2.35–2.77 G slots/s. That range straddles NN2's FR2 threshold of 2.55, which is
why the measured pass rates swung between runs.

## A neural receiver at the DFE's cost (`small_net.py`, protocol 68cbff93)

At the author's request: a network with fewer weights and the same operation count as the DFE.

**Design.**
- 2 tanh units and 22 inputs: 46 weights, the same number as the DFE.
- Cost in the model above: 5D + 22 + V + 2T = 144 slots per symbol, against the DFE's 147 (0.98×).
  D = 22 is the largest input count that does not cost more than the DFE.
- Same kernel, initialisation, step sizes and decoder as NN2. Only the input vector changes. Nothing
  is tuned.
- Six 22-input layouts were fixed in the protocol before any of them was run. Selection on trials
  400–599 by mean correct frames over the three Doppler values.
- Layouts B and F tied exactly (22,266 of 22,800 frames). The tie rule chose B: 8 samples
  y[t−1..t+6] and 6 past decisions. On that mean all six layouts were within 0.08 points of each other. At 70 Hz
  all six reached 96.25–96.45% against the DFE's 97.62%.
- Check: the same build with the 46-input layout reproduces `stream_frames.csv` (trials 400–599)
  and `frames_600_2599.npz` (trials 600–2599) frame by frame.

**Test on trials 600–2599** (correct relay frames, %; `small_net_summary.csv`):

| Doppler | DFE, 46 inputs | NN2, 94 weights | NN22, 46 weights | DFE, same 22 inputs | NN22 − DFE46 (points) [95% CI] | runs > 0 |
|---|---|---|---|---|---|---|
| 5 Hz | 98.62 | 98.78 | 98.69 | 98.61 | +0.08 [−0.02, +0.16] | 8/10 |
| 20 Hz | 98.54 | 98.57 | 98.51 | 98.57 | −0.04 [−0.14, +0.06] | 5/10 |
| 70 Hz | 97.47 | 95.61 | 95.63 | 98.14 | −1.84 [−2.21, −1.50] | 0/10 |

Relay BER ×10⁻³, same column order:
- 5 Hz: 1.63, 1.86, 1.86, 1.65.
- 20 Hz: 2.15, 2.56, 2.59, 2.06.
- 70 Hz: 4.62, 10.10, 9.96, 3.37.

NN22 − DFE46 BER ×10⁻³: +0.22 [0.03, 0.46], +0.44 [0.14, 0.83], +5.33 [4.19, 6.56].

**Reading, per the protocol.**
- Correct frames: as good as the DFE at 5 Hz and at 20 Hz; worse at 70 Hz.
- BER: worse at all three Doppler values.
- Shrinking NN2 to the DFE's cost loses its small edge at 5 Hz: NN22 − NN94 = −0.08
  [−0.18, −0.02]. Elsewhere the two networks are equal: −0.06 [−0.16, +0.01] at 20 Hz and
  +0.02 [−0.16, +0.19] at 70 Hz. The 70 Hz loss therefore does not come from network size.
- Against a linear DFE on the same 22 inputs, NN22 is +0.08 [0.03, 0.15] at 5 Hz,
  −0.07 [−0.16, +0.02] at 20 Hz and −2.50 [−2.95, −2.09] at 70 Hz.

**Timing** (`small_net_timing.csv`).
- With tanh and division at 4 slots, NN22 needs 0.98× the DFE's processor for every criterion:
  - FR2 one-slot deadline: 1.45 against 1.48 G slots/s;
  - keeping pace: 1.60 against 1.63.
- With tanh at 1 or 4 slots the ratio is 0.94–0.98. At 16 slots per tanh it is 1.12–1.13.

**Post hoc** (`small_net_posthoc.py`, written after the results above were seen):
- Layout F on the test trials gives the same result as B. F − B is between −0.09 and −0.01 points,
  and every interval includes zero. NN22F − DFE46 is +0.07 [−0.03, +0.16], −0.07 [−0.17, +0.02]
  and −1.93 [−2.29, −1.58]. The tie-break did not decide anything.
- The 22-input linear DFE costs 75 slots per symbol, about half the 46-input DFE's 147. Against the
  46-input DFE:
  - 5 Hz: −0.01 [−0.09, +0.06] points;
  - 20 Hz: +0.03 [−0.04, +0.09] points;
  - 70 Hz: +0.66 [0.50, 0.84] points, positive in 10 of 10 runs. BER 3.37 against 4.62 ×10⁻³,
    difference −1.26 [−1.71, −0.86] ×10⁻³.
  
  So at 70 Hz the 46-input DFE is not the best linear receiver here: fewer weights track the
  fast channel better. This comparison was not planned. It is a hypothesis for a pre-registered
  test, not a result.

## Why the DFE does better with fewer inputs (`dfe_inputs.py`, protocol c9638037)

The post hoc finding above was tested on 2,000 new trials, 2600–4599. Three explanations were
tested, with reading rules fixed in the protocol. All variants are the committed DFE kernel. Only
the inputs, the decision-directed step μ, or the source of past decisions and targets change. The
base 46- and 22-input builds reproduce the committed frames of trials 600–699.

**Replicated.** 22-input DFE − 46-input DFE, correct relay frames:
- 70 Hz: +0.68 [0.51, 0.88] points, positive in 10 of 10 runs.
- 5 Hz: 0.00 [−0.05, +0.05].
- 20 Hz: +0.03 [−0.02, +0.09].

At 70 Hz, BER is 3.59 against 5.36 ×10⁻³ and soft-output MSE 0.077 against 0.082.

**M1, adaptation speed: the main cause.**
- NLMS divides the step by the input energy E. Each past decision adds 1 to E. With 46 inputs
  E = 20.3, and the 12 decisions supply 12 of it. With 22 inputs E = 9.9. So at the same μ, each
  weight of the 46-input DFE moves about half as far per symbol.
- Doubling the 46-input DFE's step (μ 0.1, the same μ/E as the 22-input DFE at 0.05) recovers
  +0.49 [0.36, 0.64] points at 70 Hz.
- That is a closure fraction of 0.72 [0.64, 0.81]. The lower bound is above 0.5, so by the protocol
  the gap is mostly adaptation speed.
- The gap grows along the burst, as slow tracking predicts. Averaged from
  `dfe_inputs_position.csv`, it is +0.22 points in frames 1–5, +0.41 in frames 11–19 and +1.23 in
  frames 30–38. The pilots are only at the start.

**M3, which inputs: the decisions.**
- Cutting the past decisions from 12 to 6 gives +0.63 [0.48, 0.80] points at 70 Hz.
- Cutting the sample window from 17 to 8 gives +0.05 [−0.01, +0.10].
- 17 samples with 6 decisions (97.91%) does as well as the 22-input DFE (97.97%).
- In this channel 96% of a symbol's energy lands in the samples 0–3 symbols after it (measured
  before `small_net.py`, trials 600–639). For a window that starts at y[t−4], the decisions 8–12
  symbols back therefore have almost nothing to cancel. They raise E, which slows adaptation, and
  add weights that only wander.

**M2, decision errors: not the main cause.**
- With genie decisions (true past symbols and true training targets, same steps), the 22-input DFE
  is still ahead by +0.39 [0.28, 0.50] points at 70 Hz. By the protocol, the gap exists without
  decision errors.
- Decision errors cost the 46-input DFE more: +1.19 points from the genie, against +0.90 for the
  22-input DFE. That accounts for roughly 0.3 of the 0.68.

**What is left.**
- At equal μ/E (46 inputs at μ 0.1 against 22 inputs at μ 0.05), the 22-input DFE is still ahead:
  - 70 Hz: +0.19 [0.11, 0.27] points;
  - 5 Hz: +0.12 [0.06, 0.19];
  - 20 Hz: +0.10 [0.05, 0.16].
- The rest is consistent with the extra, nearly useless weights adding noise. This part was not
  tested separately.

**Step curves** (descriptive; `dfe_inputs_variants.csv`).
- At 70 Hz both DFEs want a larger step: the best is μ 0.2 for 46 inputs (97.87%) and μ 0.1 for 22
  inputs (98.26%).
- At 5 Hz a larger step costs: μ 0.1 is 0.12 points below μ 0.05 for 46 inputs.
- The committed μ = 0.05 is therefore a compromise across Doppler values.
- Across input counts at μ 0.05, the result is an inverted U at 70 Hz:
  - D = 11: 97.41% (too short a window; also 1.2 points worse at 5 Hz);
  - D = 16: 97.92%;
  - D = 22: 97.97%;
  - D = 30: 97.81%;
  - D = 38: 97.57%;
  - D = 46: 97.29%.

**What this means for the comparisons above.**
- The 46-input DFE in the archive is not the best linear receiver at 70 Hz. Its step is slow for
  that Doppler, and half of its past decisions add cost without information.
- A 22-input DFE costs half as much (75 slots per symbol) and is as good or better at every
  Doppler value tested.
- The neural receivers' 70 Hz deficit is a separate effect. NN22 uses the same 6 decisions, and it
  loses to the 46-input DFE by as much as NN2 does (`small_net.py`).

## Neural receivers against the 22-input DFE, every step tuned (`tuned_steps.py`, protocol 30ef7c33)

At the author's request: the network against the 22-input DFE, with the step adapted to each Doppler
value. For fairness every receiver got the same tuning.

**Design.**
- Grid: decision-directed step μ ∈ {0.0125, 0.025, 0.05, 0.1, 0.2}.
- Tuning on trials 2600–4599: per receiver and Doppler value, the μ with the most correct frames.
- Test on new trials 4600–6599.
- Choosing μ per Doppler value assumes the receiver knows the Doppler. That is the best case,
  given to every receiver alike.
- Checks: on the tuning trials, DFE22 and DFE46 reproduce `dfe_inputs_frames.npz` at every step.
  NN94 and NN22 at μ 0.05 reproduce the committed frames of trials 600–699.

**Chosen steps** (5 / 20 / 70 Hz):
- DFE22: 0.0125 / 0.05 / 0.1.
- DFE46: 0.025 / 0.05 / 0.2.
- NN22: 0.05 / 0.05 / 0.2.
- NN94: 0.025 / 0.05 / 0.2.

At 70 Hz both networks and DFE46 chose the edge of the grid. The networks' tuning curves were still
rising there (NN94: 95.62 → 96.10 → 96.36% at 0.05, 0.1, 0.2), so a larger step might help them
more. This was not tested.

**Test, trials 4600–6599, tuned steps** (correct relay frames %, BER ×10⁻³; `tuned_steps_summary.csv`):

| Doppler | DFE22 (75 slots) | DFE46 (147) | NN22 (144) | NN94 (264) | NN94* − DFE22* (points) [95% CI] | runs > 0 |
|---|---|---|---|---|---|---|
| 5 Hz | 99.13 / 0.67 | 99.16 / 0.66 | 99.21 / 0.78 | 99.27 / 0.83 | +0.14 [+0.06, +0.23] | 9/10 |
| 20 Hz | 99.01 / 0.95 | 99.02 / 0.97 | 98.99 / 1.09 | 99.04 / 1.15 | +0.03 [−0.07, +0.13] | 6/10 |
| 70 Hz | 98.33 / 2.94 | 97.84 / 4.64 | 96.05 / 9.78 | 95.97 / 10.45 | −2.36 [−2.83, −1.91] | 0/10 |

**Reading, per the protocol.**
- NN94 against DFE22, correct frames: better at 5 Hz, as good at 20 Hz, worse at 70 Hz.
- NN94 − DFE22 BER ×10⁻³: +0.16 [−0.01, +0.40] at 5 Hz (includes zero), +0.20 [0.06, 0.37] at 20 Hz
  and +7.51 [5.87, 9.27] at 70 Hz.

**Secondary.**
- NN22 − DFE22: +0.08 [0.01, 0.15] at 5 Hz, −0.02 [−0.11, +0.07] at 20 Hz and −2.28 [−2.74, −1.85]
  at 70 Hz. BER is higher at 20 and 70 Hz.
- DFE22 − DFE46, both tuned: −0.03 [−0.10, +0.03] at 5 Hz, −0.01 [−0.09, +0.06] at 20 Hz and
  +0.50 [0.34, 0.67] at 70 Hz (10 of 10 runs). This is the third set of trials on which the smaller
  DFE is ahead at 70 Hz, now with both DFEs at their best step.
- What tuning gives at 70 Hz: +0.80 [0.62, 1.00] points for NN94 and +0.23 [0.12, 0.34] for DFE22.
  At 5 and 20 Hz it gives nothing that the intervals separate from zero.

**What this means.**
- With every receiver at its own best step, the 94-weight network beats the cheap DFE only at
  5 Hz: +0.14 points of correct frames, with no separable difference in BER, at 3.5 times the
  operations.
- At 20 Hz the two are equal in correct frames, and the network's BER is higher.
- At 70 Hz the network is 2.4 points behind with 3.5 times the BER. The gap is larger than against
  the archive's 46-input DFE, because the linear receiver improves more from a better
  configuration than the network does.

## The tuned comparison at every SNR from 0 to 20 dB (`snr_sweep.py`, protocol 8eca7ce4)

At the author's request: the tuned-step comparison at every whole-number SNR from 0 to 20 dB.

**Design.**
- Same receivers, kernels and step grid as `tuned_steps.py`.
- The step is tuned per SNR, Doppler value and receiver on trials 2600–3599. The test uses new
  trials 6600–8599.
- Each trial has the same channel, data and noise at every SNR. Only the noise scale changes, as
  in `factory_link.py`.
- Check: at 14 dB the tuning trials reproduce `tuned_steps_frames.npz` for all 20 receiver–step
  variants.
- The figure is `snr_sweep.png`, drawn by `snr_sweep_plot.py` from the committed CSVs.

**Primary: NN94 − DFE22, both tuned, correct relay frames** (`snr_sweep_tests.csv`; 63 cells, read
by runs of neighbouring SNRs, not by single cells):

| Doppler | Network worse | As good | Network better | As good | Extremes [95% CI] |
|---|---|---|---|---|---|
| 5 Hz | 0–7 dB | 8 dB | 9–16 dB | 17–20 dB | −4.26 [−4.58, −3.94] at 4 dB; +0.67 [0.46, 0.88] at 10 dB |
| 20 Hz | 0–8 dB | 9 dB | 10–14 dB | 15–20 dB | −4.64 [−5.00, −4.29] at 5 dB; +0.39 [0.22, 0.58] at 12 dB |
| 70 Hz | 0–20 dB | — | — | — | −7.11 [−7.57, −6.66] at 5 dB; −0.32 [−0.50, −0.17] at 20 dB |

- **BER.** The network never has a lower BER than DFE22 in any of the 63 cells. It is higher in 53
  and the same in 10: at 14 and 16–20 dB at 5 Hz, and at 16 and 18–20 dB at 20 Hz. So even in the
  SNR range where the network has more error-free frames, its frames with errors carry more of them.
- **NN22 − DFE22.** Same pattern with a smaller window. Better at 10–17 dB at 5 Hz (peak +0.37
  [0.20, 0.55] at 11 dB) and at 12–13 dB at 20 Hz. Worse at every SNR at 70 Hz.
- **DFE22 − DFE46, both tuned.** The 22-input DFE is better at every SNR at 70 Hz (21 of 21;
  largest +1.58 points at 5 dB) and at low SNR at 5 and 20 Hz. It is the same at high SNR, apart from
  one isolated cell: −0.14 [−0.28, −0.01] at 11 dB, 5 Hz.
- **Grid edges.** The tuned step sat at the top of the grid (0.2) in these cells:
  - both networks at 70 Hz from 11 dB, and in two cells each at 20 Hz;
  - DFE46 at 70 Hz from 14 dB, and DFE22 at 70 Hz from 16 dB.
  
  At those SNRs a larger step was not tried, for any receiver.

**What this means.**
- The network's only advantage is a window of mid SNR: 9–16 dB at 5 Hz and 10–14 dB at 20 Hz. It is
  at most 0.67 points of correct frames, with BER no better.
- Below that window the network loses up to 4–5 points. At 70 Hz it loses at every SNR. Above the
  window the two are equal.
- All of this costs 3.5 times the operations per symbol.

## The smallest transformer encoder, with and without mask (`tiny_transformer.py`, protocol 9c67f485)

At the author's request: a transformer encoder made as small as possible, with small attention
heads, once with an attention mask and once without.

**Design.**
- **Model.** The model is in `online_harness.py`; the deviations from the thesis transformer are
  listed in the script's docstring.
  - Input: the same 22 inputs as DFE22, as 14 tokens (6 past decisions, then the samples y[t−1..t+6]).
  - Size: d_model 4, 2 heads of size 2, one layer, feed-forward width 8, pre-norm.
  - Output: a linear read-out over all tokens, starting at zero. 241 parameters.
  - TF_full has no mask, as in the thesis model. TF_causal has a causal mask in time order.
- **Training.** The kernel's own online rule, applied to all parameters: 0.5 on pilots, then
  decision-directed with step μ.
  - The PyTorch harness reproduces the C++ DFE22 and NN22 frame for frame on trials 4600–4609 at
    all three Doppler values. This is asserted at the start of the run.
- **Step and test.** μ is tuned on trials 2600–2799 (200 trials, because the model is slow to
  simulate). The test uses trials 4600–6599 at 14 dB, paired with the tuned receivers of
  `tuned_steps.py`.
  - Those receivers were tuned on 2,000 trials; their μ is in `tuned_steps_choice.csv`.
  - The `tuned_mu` column of `tiny_transformer_summary.csv` is filled for the transformers only.
- **Run.** The run took 49 minutes on 4 CPUs.

**Results, correct relay frames, percentage points of 38** (`tiny_transformer_tests.csv`;
2,000 paired trials, 95% CI):

| Doppler | TF_full* − DFE22* | TF_causal* − DFE22* | TF_full* − NN94* | TF_full* − TF_causal* |
|---|---|---|---|---|
| 5 Hz | −0.43 [−0.60, −0.28] | −0.71 [−0.94, −0.51] | −0.57 [−0.76, −0.40] | +0.29 [0.14, 0.44] |
| 20 Hz | −0.84 [−1.08, −0.62] | −1.27 [−1.58, −1.00] | −0.87 [−1.13, −0.64] | +0.43 [0.25, 0.64] |
| 70 Hz | −4.81 [−5.51, −4.14] | −5.66 [−6.41, −4.93] | −2.46 [−3.12, −1.80] | +0.84 [0.47, 1.24] |

- **Runs.** Every difference against DFE22 or NN94 is negative in all 10 runs of 200 trials. TF_full
  beats TF_causal in 9, 9 and 10 runs.
- **BER.** Relay BER is higher than DFE22's for both variants at every Doppler value. For TF_full it
  is 0.00105, 0.00186 and 0.0179, against 0.00067, 0.00095 and 0.0029 for DFE22.
- **Cost.** About 22,182 slots per symbol (the backward pass counted as twice the forward). That is
  about 300 times DFE22 (75) and 84 times NN94 (264).
- **Grid edge.** At 5 and 20 Hz both variants chose the smallest step on the grid, 0.0125, so a
  smaller step was not tried there. On the tuning trials, going from 0.025 to 0.0125 gained 0.18 to
  0.43 points. A smaller step might narrow the gap at those two Doppler values; this run cannot say
  by how much. At 70 Hz both chose 0.05, inside the grid.

**What this means.**
- A one-layer transformer with 241 parameters, on the same 22 inputs and trained by the same online
  rule, is worse than the 22-input DFE at all three Doppler values.
  - It is also worse than the 94-weight network.
  - Its loss grows with Doppler: under half a point at 5 Hz, almost 5 points at 70 Hz.
- Without the mask the transformer is better than with it at every Doppler value. So letting each
  token attend to later tokens helps, but not enough to reach the DFE.
- **Interpretation (not tested here).** This is consistent with what the earlier sections found:
  receivers with more adaptive parameters track a fast-changing channel more slowly under this
  update rule.
  - The LSTM test below limits this reading. The bidirectional LSTM has 369 parameters and still has
    more correct frames than the 94-weight network at 70 Hz. So the parameter count alone does not set
    how fast a receiver tracks.

## The smallest LSTM block, one-directional and bidirectional (`tiny_lstm.py`, protocol d0dc6f70)

At the author's request, after the transformer: a small LSTM block.

**Design.**
- **Inputs, training and trials.** The same as the transformer: the same 14 tokens of the 22 inputs,
  the same online rule, step grid, tuning trials (2600–2799) and test trials (4600–6599, paired).
- **Model.**
  - One LSTM layer with hidden size 4 per direction, the transformer's width.
  - The state is reset at every symbol, so the window is the only memory.
  - Weights are drawn uniformly in ±0.5 (torch.nn.LSTM's default) from a fixed seed; the forget-gate
    bias is 1.
  - A linear read-out over all 14 hidden states starts at zero. There is no linear skip from the
    inputs.
- **Variants.**
  - LSTM: one direction, in time order; 185 parameters, about 11,542 slots per symbol.
  - BiLSTM: both directions, the sliding bidirectional detector of Farsad and Goldsmith; 369
    parameters, about 23,070 slots.
- **Checks.**
  - The batched model gives the hidden states of torch.nn.LSTM to 2.8 × 10⁻¹⁷.
  - The harness check against the C++ kernel passed again.
- **Run.** A container restart stopped the first run after 12 of 18 tuning jobs. Nothing from that run
  was looked at. The script then gained a per-job cache (0ba90020; method unchanged) and the run was
  repeated from the start. It took 45 minutes.

**Results, correct relay frames, percentage points of 38** (`tiny_lstm_tests.csv`; 2,000 paired
trials, 95% CI):

| Doppler | LSTM* − DFE22* | BiLSTM* − DFE22* | LSTM* − NN94* | BiLSTM* − NN94* | BiLSTM* − LSTM* |
|---|---|---|---|---|---|
| 5 Hz | −0.32 [−0.45, −0.21] | −0.21 [−0.29, −0.13] | −0.46 [−0.63, −0.31] | −0.35 [−0.47, −0.24] | +0.11 [0.04, 0.19] |
| 20 Hz | −0.53 [−0.70, −0.37] | −0.33 [−0.46, −0.22] | −0.56 [−0.75, −0.39] | −0.36 [−0.52, −0.22] | +0.20 [0.11, 0.29] |
| 70 Hz | −3.21 [−3.75, −2.69] | −1.77 [−2.17, −1.39] | −0.85 [−1.30, −0.41] | **+0.59 [0.17, 1.02]** | +1.44 [1.13, 1.76] |

- **Against the transformers.** LSTM* − TF_causal* is +0.39, +0.74 and +2.45. BiLSTM* − TF_full* is
  +0.22, +0.50 and +3.04. Every interval excludes zero.
- **Runs.** Every difference against DFE22 is negative in all 10 runs. BiLSTM beats NN94 at 70 Hz in
  8 of 10 runs.
- **BER.** Relay BER is higher than DFE22's for both variants at every Doppler value. For BiLSTM it is
  0.00091, 0.00138 and 0.0080, against 0.00067, 0.00095 and 0.0029.
- **Tuned steps.**
  - Most are inside the grid: 0.025 at 5 and 20 Hz, 0.05 at 70 Hz.
  - The exception is the one-directional LSTM at 20 Hz. Steps 0.0125, 0.025 and 0.05 tied on correct
    frames, and the BER rule picked 0.0125, the bottom of the grid.

**Correct frames at 70 Hz, all tuned receivers on the same trials** (`tiny_lstm_summary.csv`):

| DFE22 | DFE46 | BiLSTM | NN22 | NN94 | LSTM | TF_full | TF_causal |
|---|---|---|---|---|---|---|---|
| 98.33% | 97.84% | 96.56% | 96.05% | 95.98% | 95.12% | 93.52% | 92.68% |

**What this means.**
- **Against the DFE.** Neither LSTM reaches the 22-input DFE at any Doppler value. The bidirectional
  one comes closest: 0.21 points behind at 5 Hz and 1.77 at 70 Hz, at about 300 times the operations
  per symbol.
- **Among the neural receivers.**
  - The LSTMs are better than the transformers of the same width at every Doppler value.
  - Reading the window in both directions helps at every Doppler value, most at 70 Hz.
  - The bidirectional LSTM is the only neural receiver tested so far that beats the 94-weight network
    anywhere: at 70 Hz, by 0.59 points.
- **On the interpretation.** That result has 369 parameters beating 94. So "more parameters, slower
  tracking" does not explain all of these results. How the parameters enter the output matters too.
  This was not tested further.

## Wording this supports

Supported, from the simulated timing: "Counted from the receiver code, the 94-weight network needs
264 operations per symbol against 147 for the linear DFE, plus 16 per symbol for decoding in both,
so every deadline needs a processor 1.73 times faster. At 10 Msymbol/s with a one-slot deadline at 120 kHz, the network
needs a 2.55 G op/s processor and the DFE 1.48. Pipelined forwarding lowers both requirements by
about half. On 2,000 new trials, the network has 0.16 points more correct frames than the DFE at
5 Hz, the same at 20 Hz, and 1.86 fewer at 70 Hz. Its relay BER is higher at all three Doppler
values (post hoc)."

Supported, from the equal-cost test: "A two-unit tanh receiver with 22 inputs (46 weights,
the DFE's count) costs 0.98 of the DFE per symbol. On 2,000 new trials it matches the DFE's correct
frames at 5 and 20 Hz (+0.08 and −0.04 points, intervals include zero) and has 1.84 points fewer at
70 Hz. Its relay BER is higher at all three Doppler values."

Supported, from the tuned-step test: "With every receiver's step tuned to the Doppler value on separate
trials, the 94-weight network has 0.14 points more correct frames than a 22-input DFE at 5 Hz, the same
at 20 Hz and 2.36 fewer at 70 Hz, at 3.5 times the operations per symbol."

Supported, from the SNR sweep: "Between 0 and 20 dB, with steps tuned per SNR and Doppler value, the
network has more correct frames than a 22-input DFE only between 9 and 16 dB at 5 Hz and between 10 and
14 dB at 20 Hz (at most 0.67 points). It has fewer below that range and at every SNR at 70 Hz, and its
relay BER is never lower."

Supported, from the transformer test: "A one-layer transformer encoder with 241 parameters (d_model 4,
two heads of size 2), given the same 22 inputs and trained online by the same rule, has fewer correct
frames than the 22-input DFE at every Doppler value, from 0.43 points at 5 Hz to 4.8 at 70 Hz without
an attention mask, and more with a causal mask, at about 300 times the operations per symbol."

Supported, from the LSTM test: "A one-layer LSTM with hidden size 4, on the same inputs and trained by
the same rule, also has fewer correct frames than the 22-input DFE at every Doppler value. The
bidirectional version comes closest (0.21 points behind at 5 Hz, 1.77 at 70 Hz) and beats the
94-weight network at 70 Hz by 0.59 points, at about 300 times the DFE's operations per symbol."

Not supported:

- any wall-clock pass percentage as a property of the receivers;
- that a neural receiver at the DFE's cost detects better than the DFE;
- that a small transformer encoder, with or without mask, detects as well as the DFE in this
  online setting (it was worse at every Doppler value; its smallest step was at the grid edge at
  5 and 20 Hz);
- that the transformer or LSTM receivers detect as well as the 22-input DFE in this online setting
  at 14 dB. They were worse at every Doppler value. Only the two-unit networks had more correct frames
  than DFE22: at 5 Hz, the 94-weight network by +0.14 [0.06, 0.23] and the 46-weight one by +0.08
  [0.01, 0.15]. Their BER differences there are unresolved;
- that the parameter count alone explains how fast a receiver tracks (the 369-parameter
  bidirectional LSTM beats the 94-weight network at 70 Hz);
- that the archive's 46-input DFE is the best linear baseline (a 22-input DFE is as good or better);
- that pipelining makes the network approach the classical receiver (pipelining relaxes the
  deadline for both);
- FR2 conclusions about mobility. The channel and Doppler grid are the same for both FR labels;
  only the slot length changes, so 70 Hz is about 2.7 km/h at 28 GHz but 22 km/h at 3.5 GHz.
