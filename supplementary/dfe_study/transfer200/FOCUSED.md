# Compact equalizers and coded reception

Run here on Linux with Python 3.11, NumPy, SciPy, pandas, Matplotlib and GCC. Use a fresh working copy. Restoration overwrites generated NPZ files. Use a Python environment with fork-based multiprocessing for the simulation drivers (Python 3.11 or 3.12 on Linux).

## Recover the tables and figures

    export OPENBLAS_NUM_THREADS=1
    python experiments_pack.py --restore
    python common_hop.py
    python common_plot.py
    python small_report.py
    python urban_report.py
    python operating.py
    python coded_plot.py
    python coded_margin.py

The original 200 by 200 reference counts and extended high-SNR counts must be present. The width files are stored separately. The three experiment ZIPs include training weights, the nominal Viterbi sweep and all follow-up channel counts. Running experiments_pack.py without arguments repacks the current count files.

## Check or rerun

    for name in stress adapt mobile urban teacher coded; do
        g++ -O3 -march=native -fPIC -shared "$name.cpp" -o "lib$name.so"
    done
    g++ -O3 -march=native -fPIC -shared acquisition.cpp -o libacq.so
    python coded_check.py
    python urban_check.py

The coded check compares Viterbi with an exhaustive prefix search and verifies clean decoding, learned weights and two paired block replays. Floating point differences across processors may change individual decisions.

To repeat the simulations, use common_sweep.py, small_train.py, small_test.py, urban.py, acquisition.py, teacher.py, qos_sweep.py, coded.py and coded_grid.py in that order, then regenerate the reports above without restoring. The width test uses AVX-512 and GNU libmvec. These long runs use multiple processes. Use a clean directory for reruns because some drivers reuse existing outputs. Retain the original reference and mobile-study data.

## Interpretation

The long-memory study uses 200 independent trials per condition with shared randomness for paired comparisons. In the CSVs slow means synthetic Echo64 at 70 Hz, fast means 300 Hz, jump adds two scheduled first-hop changes at 70 Hz and fixed uses deterministic paths. ETU uses 70 Hz in the service study. Pilot diagnostics include known symbols. Service results count only scored payload.

NN2+NN uses a two-hidden-unit equalizer and a code-specific weighted parity readout. NN2+soft retains Viterbi channel decoding. DFE+soft uses the linear adaptive DFE and the same decoder. Soft metrics use adjacent score products. A code decoder and a channel sequence equalizer solve different problems.

qos_curve.csv gives the mean and fraction of blocks meeting each target. qos_targets.csv gives first sampled crossings and optional log-BER interpolations. Empty cells indicate no qualifying crossing or no valid interpolation bracket. The paper uses sampled crossings. These simulations do not establish hardware speedups, field reliability or support for other codes.

The coded_margin.csv analysis resamples block IDs jointly across SNRs and chains on the gradual 64-path profile. It reports the sensitivity of the first sampled mean BER crossing at 0.001 to block selection. The baseline is the linear DFE followed by soft Viterbi.

## Deployment experiments, 18 December 2026

Use the restoration and compilation steps above. Run from this directory on Linux. The archived timings use Python 3.12, NumPy 2.3.5 and GCC 14.2. To regenerate just the deployment summary tables and figure from saved trials, run the following command.

    OPENBLAS_NUM_THREADS=1 python svc_report.py

To rerun the trials in a separate copy, use the following sequence. Only run timing.py on an otherwise idle machine. Its medians depend on the processor. It pins the process to the first allowed CPU. The generated C++ source is included.

    export OPENBLAS_NUM_THREADS=1
    python implementation.py
    g++ -O3 -std=c++17 -march=native -ffast-math -shared -fPIC implementation.cpp -o impl2.so
    python service.py
    python wider.py
    python asymmetric.py
    python recovery.py
    python timing.py
    python svc_report.py

The svc files contain destination bit and frame counts, indexed by trial and method. For wide files the order is 8 and 16 bits. The first range test was followed by a wider clipping range after observing the TDL-C results. For asymmetric.npz the three counts are relay bit, destination bit and destination frame errors. A frozen hop repeats its initial impulse response for that block. All repeat counts are 200 per condition. The receiver is causal with the declared lookahead. No simulation constitutes testing a particular industrial product.

In replay_jump, replay_slow, replay_fixed and replay_fast, unpack bits on axis 2 with NumPy. Positions outside the scoring mask are zero. The mask and method order are defined in recovery.py and svc_report.py. The alarms array records the number of wrong pre-update signs in the first 128 pilots of each burst by trial, method, hop and burst. Method order is DFE, DFE replay, NN2, NN2 replay and NN2 reset. The replay.npz file without a suffix belongs to the earlier static industrial measurements.
