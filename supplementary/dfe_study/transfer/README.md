# Paired training and transfer

Protocol commit b7631e1d on chatgpt/ieee-saturation-revision. The primary comparison was specified before producing these data. The six shifts and their interaction intervals are exploratory. These results do not use the raw-IQ network of the saturation sweep.

Run in this directory on Linux with g++ and Python 3.12. The reference run used NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. To inspect results without training, run the final two commands only. Rerunning the first two overwrites the saved fits and counts.

    python study.py train
    python study.py test
    python verify.py
    python analyze.py

Training saves models/4101.npz through models/4120.npz, with LS coefficients ls and bias-free learned weights U and V. The test builds score.so locally and writes counts.csv. Each row scores 19,790 bits from one training draw and test block in one condition. Columns ending in relay count information-bit errors after differential decoding, and dest counts errors after coherent second-hop detection. Results are paired across receivers and conditions. There are 200 independent base blocks, with 20 training draws applied to each, not 4,000 independent test blocks per condition.

verify.py independently computes all four histories for one block and fit per condition and checks the analytic hard-forwarding relation on all conditions. analyze.py generates the manuscript table rows, figure, seed means and summary. The columns difference and interaction are PC-MLP with feedback minus LS-DFE at the destination, and that difference minus the reference difference. Bootstrap intervals are pointwise, resampling the two axes independently and preserving the pairing. The LS and MLP are both frozen. The model, optimizer arithmetic and random generator are documented in study.py. Expect small platform-specific numerical changes on retraining.

## Longer memory and multipath fading

See MEMORY_PROTOCOL.md and MOBILITY_PROTOCOL.md, committed separately before their respective runs. From this directory with the original 20 fitted model pairs:

    python memory.py
    python mobility.py
    python dynamic_summary.py
    python check_dynamics.py

The first two commands compile scoring libraries and regenerate the compressed raw counts. The last two use the saved counts. T=0 is static. Each *_r and *_d field is the number of information-bit errors at relay and destination per 19,790 scored bits. The full and diff controls are repeated across the seed axis for pairing. The contrast is learned minus LS, and the interaction subtracts the corresponding contrast for static or 5 Hz at the same length or profile. One bootstrap resamples matched training and base-block indices. The CIs are exploratory and pointwise. The maximum empirical autocovariance deviation in the manuscript uses unnormalized second moments, averaged over nine independent simulated paths per block at the four stated lags. This checks the generated fading, not a standards certification.

## Continuous phase tracking

TRACKING_PROTOCOL.md and REFIT_PROTOCOL.md specify the primary engineering comparison and exploratory refits. Test seeds 28100000 to 28100199 are shared across conditions and methods. Frozen weights are the original 20 in models/. The distinct 20 training pairs in tracked_models/ use simulated mobility data only. Feedback is recursive at inference. Both fits use the same real projection. No test labels, channel coefficients or receiver selection are used. The tracker updates the phase only.

    python tracking.py
    python refit.py train
    python refit.py test
    python check_tracking.py
    python tracking_report.py

The first three commands overwrite saved results. To check and summarize existing results run the last two. Counts use 19790 scored bits per row. Column suffixes r and d mean relay and destination. ls and pc use one phase estimate. Prefix t means continuously tracked with original weights, and prefix r denotes tracked with refitted weights. raw is a tracked slicer without feedback, diff the direct differential detector. Each comparison in the results CSVs is first method minus second at the destination. Absolute methods without training are repeated across seed indices only to preserve pairing. Do not treat the two training experiments as seed-matched. Intervals are pointwise and condition on the specified data generator and architecture.
