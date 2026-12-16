# Paired training and transfer

Protocol commit b7631e1d on chatgpt/ieee-saturation-revision. The primary comparison was specified before producing these data. The six shifts and their interaction intervals are exploratory. These results do not use the raw-IQ network of the saturation sweep.

Run in this directory on Linux with g++ and Python 3.12. The reference run used NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. To inspect results without training, run the final two commands only. Rerunning the first two overwrites the saved fits and counts.

    python study.py train
    python study.py test
    python verify.py
    python analyze.py

Training saves models/4101.npz through models/4120.npz, with LS coefficients ls and bias-free learned weights U and V. The test builds score.so locally and writes counts.csv. Each row scores 19,790 bits from one training draw and test block in one condition. Columns ending in relay count information-bit errors after differential decoding, and dest counts errors after coherent second-hop detection. Results are paired across receivers and conditions. There are 200 independent base blocks, with 20 training draws applied to each, not 4,000 independent test blocks per condition.

verify.py independently computes all four histories for one block and fit per condition and checks the analytic hard-forwarding relation on all conditions. analyze.py generates the manuscript table rows, figure, seed means and summary. The columns difference and interaction are PC-MLP with feedback minus LS-DFE at the destination, and that difference minus the reference difference. Bootstrap intervals are pointwise, resampling the two axes independently and preserving the pairing. The LS and MLP are both frozen. The model, optimizer arithmetic and random generator are documented in study.py. Expect small platform-specific numerical changes on retraining.
