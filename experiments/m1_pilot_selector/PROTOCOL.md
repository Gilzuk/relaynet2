# M1: matched-family pilot-only receiver selection. Protocol

Committed before any selector-training, selector-validation or test block was scored. An internal protocol, not an external registration.

## Interpretation of the plan
- **Twelve families.** Memory L = 3, 5, 7 crossed with static taps and latent correlation times T = 1000, 50, 2 symbols: the grid of `supplementary/dfe_study/transfer/memory.py`, which had only been tested with frozen receivers. The generator is the same (checked sample by sample). One trellis and one neural DFE per family give 12 + 12.
- **Step five was missing** from the plan. It is read as "train the selector", which the stated goal names.
- **Family is known** to the receivers, because "matched" means that the family's own models are loaded. The primary selector is not given the family label.

## Link
Both hops use the nonlinear channel: ISI, radial Rapp amplifier (A = 1.2), constant phase, complex noise at gamma = 10^(SNR/10) per hop. The two hops have independent taps, phase and noise. A frame has 200 known pilots, 2,000 scored differentially encoded bits and 8 unscored tail symbols. The relay sends the pilots and its own hard decisions. All four combinations share the bits, channels and noise of a block. First letter = relay, second = destination.

## Receivers
Same phase estimate (from the pilots), same 5-symbol look-ahead, same 162,000 training examples (81 frames at 5, 10, 15 dB).
- **T, trellis:** 2^(L-1) states, branch means learned as conditional averages. No amplifier law is given.
- **N, neural DFE:** 11 samples and L-1 past decisions, 12 tanh units, 30 epochs of Adam (4,770 steps). At L = 3 this is the paper's 13-12-1 network.
- Both adapt on pilots, then on their own decisions (T: branch means, N: output layer). Step from {0, 0.01, 0.02, 0.04, 0.08} per family, by single-hop BER on 300 separate blocks at 10 dB, then kept at all SNRs.

## Selector
Forty features, 20 per hop, computed from the 200 pilot observations only, standardised with training means and deviations. Linear or one hidden layer (16, 64), two weight decays; the loss is the expected number of end-to-end bit errors under the softmax policy. Candidate and epoch are chosen on the validation blocks. 24,000 training, 6,000 validation, 24,000 test blocks, all with separate seeds.

## Comparisons
- **Primary:** joint selector minus best fixed combination, pooled BER, 10 dB, receiver fit 0. The best fixed combination is chosen on training and validation blocks, not on the test set.
- **Key secondary:** joint selector minus per-block oracle; oracle minus best fixed (the largest gain any selector could show).
- **Exploratory:** everything else. That is 5 and 15 dB, receiver fits 1 to 4, the per-family fixed choice, the local selector (no signalling between nodes), the selector with the family label, per-family rows, and the channel oracle.
- **Channel oracle:** picks the combination with fewest errors over 4 other frames on the same two channels (new bits and noise). The per-block oracle also exploits luck in the noise; this one does not.
- 95% percentile intervals, 10,000 paired resamples of blocks within families. They are conditional on the fitted models; fits 1 to 4 show the spread.
- **Positive control:** T and N counts exchanged in the L = 7 families, to show that the selector can switch when switching pays.

## Known before this commit
A development run (receiver fit 99, 400 blocks per family, separate seeds) was inspected. The trellis had lower BER than the neural DFE in all 12 families at 5, 10 and 15 dB. At 10 dB the per-block oracle was 0.65% below TT and the channel oracle was not below it, and the selector always chose TT. So a null primary result is expected. The design was not changed after seeing this, except that the positive control was added.
