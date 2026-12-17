# Frozen transfer, 200 paired training draws

This extends the original NumPy experiment after its first 20 trials. It does not alter the separate PyTorch or mobility experiments. The receiver comparison is PC-MLP with two feedback inputs versus LS-DFE. Both use one blind phase estimate. See PROTOCOL.md for the test design.

Run in this directory with Python, NumPy, pandas, SciPy and Matplotlib. Use the committed compressed data for analysis without retraining.

    python verify.py
    python analyze.py

Each errors_SNR_PART.npz is a lossless uint16 tensor of error counts with axes for condition, training seed, block and metric. The named arrays cases, seeds, blocks and metrics give the indices. Each entry has 19,790 scored bits. Part 0 contains seeds 4101 through 4200 and part 1 contains seeds 4201 through 4300. fits.npz stores all 200 weight sets by seed. For each case and SNR, summary.csv reports the two mean BERs, the learned minus LS difference, pointwise crossed bootstrap bounds, strict wins, ties, changes in the contrast relative to the reference, and a separate check excluding the initial 20 draws. The per-training-draw means are in seeds.csv.

To repeat scoring from the archived weights, use the following commands in a fresh copy with g++ and the sibling transfer directory available. The pack command checks every original 10 dB count against the earlier run. Machine-specific differences can occur with different numerical libraries.

    mkdir -p models
    python -c "import numpy as np; a=np.load('fits.npz'); [np.savez(f'models/{s}.npz',**{k:a[k][i] for k in ['ls','U','V']}) for i,s in enumerate(a['seeds'])]"
    for snr in 0 5 10 20; do TEST_SNR=$snr python study.py test; done
    python archive.py pack 0 5 10 20
    python verify.py
    python analyze.py

For full retraining, run python study.py train after extracting the weights and before scoring. The trainer only replaces seeds 4121 through 4300. Seeds 4101 through 4120 retain the original archived fits. Use the sibling transfer study to retrain those separately. The test uses the original C++ decision recursion compiled for the local CPU. Verification independently scores all four decision histories on one full block from each cell and checks the analytical two-hop BER relation.
