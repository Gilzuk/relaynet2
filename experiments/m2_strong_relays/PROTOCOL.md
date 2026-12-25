# M2: the compact neural relay against strong relays. Protocol

Committed before any test block was scored. An internal protocol, not an external registration.

## Question
The paper compares its compact network mainly with linear equalizers and states that ViterbiNet, a nonlinear classical equalizer fitted to the same data, and coded relays on the saturated channel were not compared. M2 adds these three.

## Link
Channel, amplifier (Rapp, A = 1.2), noise convention, frame (200 pilots, 2,000 scored symbols, 8 tail symbols), pilot phase estimate, 5-symbol look-ahead and the twelve channel families (L = 3, 5, 7; static, T = 1000, 50, 2) are those of `../m1_pilot_selector`. The two hops have independent taps, phase and noise.

## Receivers
| Name | Receiver | Fitted from data | Online |
|---|---|---|---|
| L | linear DFE, 11 samples and L-1 decisions | least squares | normalised LMS |
| V | **Volterra DFE**: L plus cubic products of nearby samples and decisions | least squares | normalised LMS |
| N | **the paper's compact network**: same inputs as L, 12 tanh units | Adam, 30 epochs | LMS on the output layer |
| T | trellis with a learned table of branch means (from M1; no amplifier law) | averages | running average |
| W | **ViterbiNet**: 1-100-50-2^L network scores the trellis states | cross-entropy, Adam, 30 epochs | Adam on all layers |

- Each receiver sees two sets of 81 frames (162,000 symbols each): all at the operating SNR, or the paper's 5/10/15 dB mixture. L, V and N use whichever validates better. T and W need the noise level and use the first.
- N has three random starts per set, W has one. V has three sizes. This favours N, so it cannot explain a loss of N.
- Every receiver's settings (step size, size, start, training set) are chosen per family and SNR on the same 200 validation frames, by single-hop BER.
- **ViterbiNet online training.** Development showed that fine-tuning only on received symbols makes it forget states that a frame has not visited. Every update therefore mixes the symbols received so far, also mirrored in sign, with stored training examples; the mixing weight is chosen in validation, which may also choose the frozen network.

## Uncoded test
The same receiver at the relay and at the destination, hard decisions forwarded. 500 blocks per family (6,000 blocks, 12 million bits) at each of 5, 10 and 15 dB. BER at the relay and at the destination.

## Coded test
Rate 1/2, constraint length 7, terminated, 994 information bits, random interleaver. SNR is per coded symbol. 300 blocks per family (3,600 blocks) at 3, 4, 5, 6 and 7 dB.
- `X_hard`: the relay equalizes with X and forwards symbol decisions without decoding, as in the paper's saturated-channel comparisons.
- `X_dec`: the relay takes soft outputs from X, decodes with BCJR, re-encodes and forwards. T and W run BCJR on the trellis. L and N use a logistic calibration of their output (for N, of 2 atanh of the output).
- `T3`: equalizer and decoder exchange soft information three more times (turbo equalization).
- `perfect`: an error-free relay, the bound for any relay in front of this destination.
- The destination is T3 for every relay, so only the relay changes. `L_dec/L` and `N_dec/N` use the same receiver at both nodes.
- The destination knows the average symbol error rate of its relay, measured on 60 separate frames per family.
- A decoding relay waits for a whole frame. This delay is not charged in the BER and must be reported with the result.

## Comparisons
**Primary**, three, each with a 98.33% interval (Bonferroni):
1. V minus N, destination BER, uncoded, 10 dB
2. W minus N, destination BER, uncoded, 10 dB
3. `T_dec/T3` minus `N_hard/T3`, information BER, coded, 5 dB

Everything else is exploratory, with 95% intervals. Intervals are percentile intervals from 10,000 resamples of blocks within families, paired across receivers. They are conditional on the fitted receivers.

## Known before this commit
Development runs on separate seeds were inspected, so the direction of all three primary results is expected.
- Uncoded, 10 dB, 25 blocks per family, destination BER: L 0.0393, V 0.0350, N 0.0311, W 0.0226, T 0.0203.
- Coded, 5 dB, 25 blocks per family, information BER: `N_hard/T3` 0.16, `N_dec/T3` 0.0021, `T_dec/T3` 0.0007, `T3_dec/T3` no errors.
- Comparison 3 changes two things, the detector and the decoding at the relay. `N_dec/T3` minus `N_hard/T3` and `T_dec/T3` minus `N_dec/T3` separate them. Development suggests that decoding at the relay is by far the larger part.
- **Changes made in development**, all before any test block: symmetric data and stored examples in ViterbiNet's online training; both training sets and three starts for the DFEs, after one start at a single SNR left the compact network worse than the linear DFE in some families; the network's soft output changed from a Gaussian approximation to calibrated 2 atanh; coded SNRs moved from 5-9 to 3-7 dB, because the strong relays made no errors at 7 dB. Volterra models larger than the largest candidate (up to 867 cubic terms) were tried and gave no consistent gain.
