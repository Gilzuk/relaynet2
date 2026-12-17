# Paired transfer study
Extension after observing the original 20 pairs. Report the 180 new pairs separately as a sensitivity check. This is an internal protocol, not an external registration.

Use 200 training draws (4101 through 4300), retaining the first 20 and adding 180, each with 12 training blocks and 160,000 examples as in review_checks.py. Compare the same LS-DFE and PC-MLP with feedback. Fit both on identical examples with true training phase and past symbols. NumPy implementation of bias-free 13-12-1 tanh, float32 Adam, MSE, uniform fan-in initialization, batch 1024, learning rate 0.003, 30 complete epochs, no tuning. Independent training RNG seeded at draw + 3000. Different RNG from PyTorch. No reuse of initial three models.

At 10 dB nominal per hop draw 200 independent 20,000-bit test blocks per condition (seeds 25100000 to 25100199), sharing underlying bits, taps and noise across methods, seeds and conditions. Score indices 205 through 19994 inclusive. Estimate phase on first 20 observations, feedback starts at 5. No pilots, no weight updates. Draw positive nominal normalized taps as before. Change one factor per condition.
- Reference A=1.2.
- Rapp A=0.7 and A=0.45 separately.
- Reverse sign of first postcursor before the amplifier.
- Complex postcursors with fixed angles +pi/3 and -pi/4, radial Rapp, same real projection.
- Linear phase drift of pi/2 across a block after the amplifier.
- Replace Rapp by hard clipping at 1.2.

Primary metric is mean destination BER difference (network minus LS) in reference. Report all shifted differences separately as exploratory. Also report relay BER, per-draw wins and a 95% percentile interval resampling training draws and test blocks independently with replacement (10,000 replicates, RNG 77231, paired methods). Estimate shift interaction as difference from reference, paired over draws and blocks. Nominal SNR does not fix amplifier output power. Do not pool shifts or infer transfer of raw-IQ retraining gains from these models.

SNR extension requested before scoring the extra SNRs. Keep the same frozen fits, bit sequences, channel draws and unit noise samples across 0, 5, 10 and 20 dB nominal on each hop. Scale the two noise standard deviations by 10^((10-SNR)/20) relative to the original test. The 10 dB reference remains primary. Report pointwise intervals for the full 4 x 7 grid. Trials are independent training draws with paired receivers. The 200 test blocks are crossed with the training draws, not 40,000 independent trials. Mobility and the separate PyTorch study are unchanged.
