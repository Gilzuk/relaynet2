# M2: the compact neural relay against strong relays

The paper compares its compact network mainly with linear equalizers. M2 adds the three missing competitors on the same saturated two-hop channel: ViterbiNet with online training, a Volterra DFE fitted to the same data, and a coded relay with soft decoding. Rules and definitions: `PROTOCOL.md`, committed in 68256490 before any test block. Channel, frame and families come from `../m1_pilot_selector`.

![Results](results/fig_strong_relays.png)

A line in the right panel ends where no block failed (3,600 blocks per point). Shading: 95% intervals.

## Primary results
| Comparison | BER | Change (98.33% interval) |
|---|---|---|
| Volterra DFE against the network, 10 dB | 0.03445 vs 0.03083 | +11.7% [+11.2, +12.3]: the network is better |
| ViterbiNet against the network, 10 dB | 0.02177 vs 0.03083 | -29.4% [-29.8, -28.9]: ViterbiNet is better |
| Trellis relay that decodes against network relay that forwards symbols, 5 dB coded | 0.0005 vs 0.158 | -99.7% [-99.7, -99.6] |

## What they mean (exploratory comparisons, 95% intervals)
1. **The network beats equalizers that decide symbol by symbol.** At 10 dB it makes 21% fewer errors than the linear DFE, and it beats the Volterra DFE pooled at all three SNRs and in all twelve families at 5 and 10 dB (ten of twelve at 15 dB).
2. **It loses to every trellis receiver**, in all twelve families at all three SNRs.
3. **ViterbiNet does not beat the simple learned table.** Its BER is 10.3% higher than the table's at 10 dB [9.8, 10.7], 1.9% at 5 dB and 7.4% at 15 dB. The table wins mainly on static and slowly varying channels, where it adapts better; on fast channels they are about equal.
4. **Decoding at the relay matters far more than the equalizer.** At 5 dB, the network relay fails 99.8% of blocks when it forwards symbols and 21% when it also decodes. Replacing the network by the trellis then gives 7.7%, and iterating between equalizer and decoder 0.2%. An error-free relay gives 0.1%.
5. **With decoding at both nodes, the network is only slightly better than the linear DFE:** block failures 38.3% against 42.0% at 5 dB, difference -3.7 points [-5.2, -2.2]; no resolved difference at 3 and 7 dB.

## Cost
`results/cost.csv`, one core of this machine; a guide, not a hardware claim.

| Receiver, L = 7 | Stored numbers | Time per 2,208-symbol frame |
|---|---|---|
| linear DFE | 17 | 0.1 ms |
| Volterra DFE | 394 | 1.5 ms |
| network | 216 | 0.8 ms |
| trellis, learned table (64 states) | 64 | 0.7 ms |
| ViterbiNet, frozen / trained online | 11,778 | 2.4 ms / 144 ms |
| relay decoding, one pass / four passes | | 3.4 ms / 13.3 ms |

The learned table is a classical idea and no more expensive than the network even at the longest memory tested. **So on these channels a reduced-state trellis has little left to gain;** it would need longer memory or larger constellations.

## Limits
- One fitted receiver per family and SNR (the network: best of six fits). Intervals do not cover refitting.
- Families are matched: each receiver was trained on the family it is tested on. Unknown or mismatched channels, and very few pilots, are untested.
- A decoding relay waits for a whole frame. The BER does not show that delay.
- ViterbiNet's online training was adapted here (stored examples, sign symmetry); it is not the authors' code. Validation chose the frozen network in 8 of 12 families at 10 dB.
- Simulation with BPSK, L up to 7, one amplifier setting and one code. In the paper (Section VI-E, Supplementary Section S27), not in the thesis.

## Checks
`scripts/checks.py`: trellis identical to M1; both BCJR routines equal exhaustive sums; Volterra DFE equals a NumPy recursion; ViterbiNet causal and independent of batching. On a plain noise channel the code gives BER 2.7e-4 at 3 dB and 1.4e-5 at 4 dB Eb/N0, as expected for this code. The headline BERs were recounted from `counts/`.

## Files
`scripts/run_all.sh` repeats everything (about 45 minutes on 4 cores). `counts/`: errors per block; `results/`: `summary.csv`, `contrasts.csv`, `per_family.csv`, `cost.csv`, `receiver_training_snr*.csv`, figure; `checkpoints/`: receivers at 5 and 10 dB; `manifests/run.json`: hashes and versions.
