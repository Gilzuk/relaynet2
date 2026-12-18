# Periodic and low-confidence neural NLMS step control

See Parent.md for the original training protocol, channel and cost conventions. The weights are frozen and included. No additional training. In this folder run the following commands with Linux, Python, NumPy, pandas, matplotlib and GCC.

    export OPENBLAS_NUM_THREADS=1
    g++ -O3 -march=native -shared -fPIC control.cpp -o control.so
    python run.py
    python analyze.py
    cd event
    g++ -O3 -march=native -shared -fPIC control.cpp -o control.so
    python run.py
    python stats.py
    python same.py
    cd ..
    python compare.py
    python plot.py

To use saved trial counts run only analyze.py, event/stats.py from inside event, then compare.py and plot.py from the top folder. Replay uses 40000–40999, checked against confirmation.csv. Fresh uses 41000–41999. Nominal uses 42000–42399 with A=1.2 at three Dopplers. All settings use 14 dB per hop in the 120 by 60 m simulated hall. Periodic control samples the current four features at the first payload symbol and every K symbols thereafter. The last multiplier holds between calls. Each NLMS update still uses the current decision. The event follow-up evaluates the neural controller only at absolute DFE score below 0.5, reverting to the nominal step otherwise. event/same.csv shares the Fresh IDs. event/periodic.csv contains an additional independent sample 43000–43999 for event and reference methods only. Do not pool the two samples. matched.csv is the Fresh comparison. All intervals are pointwise paired 95% bootstrap bounds on BER differences, without multiplicity adjustment or an equivalence test.

NN1, NN8, NN16, NN32 describe intervals, with the same 25 parameters. The model counts 9 feature-tracking units per symbol and 47 units per invocation. Low confidence shares the existing threshold check used by the tracker. Loop scheduling, memory and wall time are excluded. A zero step saves 94 updates in the primitive count. In nominal settings the comparison excludes event control. The event test was exploratory after the periodic results.
