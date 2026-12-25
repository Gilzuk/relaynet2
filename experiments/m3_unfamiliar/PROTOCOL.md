# M3: unfamiliar channels, few pilots. Protocol

Committed before any test block was scored. An internal protocol, not an external registration.

## Question
In M2 every receiver was tested on the channel family it was fitted to, with 200 pilots. The remaining place where a learned relay might win is a channel it was not fitted to, with little time to learn it. Two questions decide whether that direction is worth a full study:
1. **Headroom.** How far is the best classical receiver from one that knows the channel?
2. **Neural gain.** Does a neural channel estimator take part of that room?

## Link
Two hops with independent static channels, phase and noise. Five taps, unit power, saturating amplifier, constant phase. Pilots: 10, 25, 50 or 200, with a sequence chosen for each length by the least-squares error of five taps. Payload 2,000 bits, 5-symbol look-ahead, BPSK, uncoded. The same receiver at both nodes. SNR 10 dB per hop (primary) and 15 dB.

| Cell | Channel |
|---|---|
| familiar | the paper's five-tap static family, A = 1.2 |
| covered | random signs and strengths, Rapp A in [0.8, 3]: the broad training set |
| stronger | stronger echoes, A = 0.6: outside the broad set |
| otherlaw | a Saleh amplifier, a law no receiver was told or trained on |

"Unfamiliar" pools covered, stronger and otherlaw. Covered is new to receivers fitted to the paper's family only (narrow).

## Receivers
All know the memory length. The estimators also know the noise level. All settings are chosen on 300 broad validation frames per pilot length, never on the unfamiliar cells.
- **L, N, T**: linear DFE, the paper's compact network, trellis with averaged table, as in M2. Broad training; N and T also narrow.
- **W**: ViterbiNet, broad training, online training with five candidate settings.
- **Trellises that estimate their table from the pilots**, then refine it with every decision by the same Kalman update. Only the estimator differs: `lmmse` (linear, second-order statistics of the broad set), `rapp` (MAP fit of taps and A of a Rapp law), `mixture` (exact Bayes when the prior is a kernel around each of 20,000 broad channels), `neural` (network 32-128-128-16 that corrects the LMMSE estimate, trained on the broad set).
- **genie**: trellis with the true table. A bound, not a receiver.

## Test
2,000 blocks per cell and pilot length (400 for ViterbiNet, whose comparisons use the same 400), at each SNR.

## Measure and comparisons
Destination BER ratio, as a geometric mean over conditions so that no hard cell dominates. Intervals: 10,000 resamples of blocks within conditions, paired across receivers, conditional on the trained receivers. The classical reference is `lmmse` or `rapp`, whichever has the lower validation BER at 10 and 25 pilots.

**Primary**, two, 97.5% intervals, 10 dB, whole frame, unfamiliar cells, 10 and 25 pilots:
1. classical reference against genie
2. neural against the classical reference

Everything else is exploratory, with 95% intervals.

## Stop rule
Continue to a full study only if both hold: (1) the reference is at least 10% above the genie, interval above zero; (2) neural lowers BER by at least 5%, interval below zero. Otherwise stop this direction.

## Known before this commit
Development on separate seeds was inspected, so the direction is partly known. In the last development run (200 blocks per condition, 50 for ViterbiNet) the reference was 35% above the genie [30, 40] and neural was +1.4% [-1.0, +3.8] against it, so the expected decision is stop. In single conditions neural was better at 10 pilots and worse at 25 or more pilots with the other amplifier law.

Changes made in development, all before any test block: the compact network's pilot length was read from a default of 200, which gave it wrong inputs (fixed, and a check added); step sizes and ViterbiNet settings were widened after the first choices sat at the edge of the grid or never trained; the "stronger" cell was made less extreme, because even the genie had 30% BER; the pooled measure changed from the mean BER, which that cell dominated, to the geometric mean of ratios.
