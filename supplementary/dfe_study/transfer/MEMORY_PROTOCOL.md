# Frozen transfer across channel memory and tap dynamics

Exploratory extension of PROTOCOL.md. No retraining. Use the same 20 fitted LS and learned DFE pairs with two feedback inputs and five samples of look-ahead. Compare also a fixed damped DFE with all L-1 feedback terms from RelayNet_DFE_Robustness.py (knowledge of length, no look-ahead). It is a structural control, not an information-matched fit.

Cross L = 3, 5, 7 with static taps and latent correlation times T = 1000, 50, 2 symbols. Use the positive tap profile of RelayNet_DFE_Robustness.py. For each postcursor use independent stationary Gaussian AR(1) with rho=exp(-1/T), or freeze the initial state for static. Transform with the normal CDF to keep each unnormalized tap uniform on its original interval. Prepend 1 and normalize the vector at each output time. T is a latent e-folding time, not a measured coherence time or a Doppler frequency. Keep phase constant within block, Rapp A=1.2 and nominal 10 dB per hop. No compensator for temporal changes.

Use 200 new base blocks (seeds 26100000 to 26100199), paired across all conditions and fits. Score 19,790 of 20,000 bits as previously. Report mean destination and relay BER, learned minus LS and paired shifts in that contrast relative to static at each L. Pointwise 95% two-way percentile bootstrap per previous protocol, 10,000 draws, seed 77232. No confirmatory tests.
