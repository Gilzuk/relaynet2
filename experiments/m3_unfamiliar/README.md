# M3: unfamiliar channels, few pilots

Does a learned channel estimator help a relay on channels it was not fitted to, with 10 or 25 pilots? Rules and definitions: `PROTOCOL.md`, committed in 75c36831 before any test block. **Stop rule: stop.**

![Results](results/fig_unfamiliar.png)

BER at the destination, 10 dB per hop, same receiver at both nodes, 2,000 blocks per point (ViterbiNet 400).

## Primary results (10 dB, three unfamiliar channel types, 10 and 25 pilots)
| Comparison | Change in BER (97.5% interval) | Needed | Met |
|---|---|---|---|
| best classical trellis against one that knows the channel | +33.1% [31.4, 34.9] | at least +10% | yes |
| neural estimate against that classical trellis | +1.7% [0.7, 2.7] | at most -5% | no |

## What they mean (exploratory, 95% intervals)
1. **Within the training set there is almost nothing to learn.** An exact Bayesian estimate from 20,000 stored training channels gains at most 4% over the fitted amplifier law.
2. **Most of the room is where the amplifier follows another law:** the classical trellis is 118% above the known channel with 10 pilots and 61% with 25. The network gives no consistent gain there: -11.7% with 10 pilots, +21.0% with 25.
3. **At 15 dB the simple linear (LMMSE) estimate wins.** The network has 10.4% fewer errors than the fitted law, but 16.7% more than the linear estimate [13.2, 20.1]. That comparison was added after the test. The linear estimate assumes no amplifier law, so it suffers less when the law is wrong. At 10 dB the two classical estimates are equal within the interval.
4. **Receivers with stored knowledge fail.** The paper's network has five times the pooled errors of the classical trellis at 10 dB, also after broad training; ViterbiNet with online training is no better.

## Limits
- One neural estimator, trained once per pilot length and SNR. Intervals do not cover retraining.
- Static channels, BPSK, uncoded, memory of five symbols known to every receiver.
- The training range of amplifiers is ours; one other law was tested.
- The direction was known from development runs, see the protocol.
- In the paper (Section VI-E, Supplementary Section S28), not in the thesis.

## Checks
`scripts/checks.py`: Kalman update equals closed-form LMMSE; frozen trellis equals M2; the noiseless channel gives the table; the mixture has the right limit; the Rapp fit recovers its channel; every receiver respects the pilot length. The headline BERs were recounted from `counts/`.

## Files
`scripts/run_all.sh` repeats everything (about 35 minutes on 4 cores). `counts/`: errors per block; `results/`: `summary.csv`, `contrasts.csv`, `verdict.json`, `preparation_snr*.json` (chosen settings), `analysis.txt`, figure, and the last development run (`dev_*`); `manifests/run.json`: hashes and versions. Needs `../m1_pilot_selector` and `../m2_strong_relays`.
