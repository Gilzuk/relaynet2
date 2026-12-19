# Paired audit of the original OFDM trial files

Run python verify_pairs.py with NumPy, pandas and SciPy. The script pairs by trial within each setting, checks relay CRC failures against the recorded information-bit errors, checks relay drops against destination failures and independently recomputes the counts in summary.csv.

The difference in percentage points is the end-to-end failure rate with the learned correction minus the baseline rate. Negative values favor the correction. A tie can be two successes or two failures.

For a paired block let X be the neural failure indicator minus the classical failure indicator. Its absolute mean cannot exceed the probability of discordance, since X is zero or plus or minus one. upper_abs_delta_pp is 100 times the one-sided 95% Clopper–Pearson upper limit on that probability, using independent trial IDs within one condition. This conservative bound remains positive when every pair ties. It applies to this simulated population, separately per setting. Trial IDs recur across conditions. Do not pool conditions or infer hardware performance.

At 5 dB the correction changes one decision in each band, in opposite directions. At 14 dB the two receivers fail on exactly the same trials in each band. The data do not demonstrate an advantage. They also cannot establish equivalence to within one percentage point. Even if all pairs tie, that precision requires at least 299 independent pairs per condition for this pointwise bound.
