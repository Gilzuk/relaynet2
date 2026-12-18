# Pilot-only neural residual on a decision-directed DFE

This standalone side experiment needs no raw recordings or trained weights. Run in a fresh extracted copy on Linux with Python 3.12, NumPy, pandas, Matplotlib and g++.

    g++ -O3 -march=native -shared -fPIC residual.cpp -o residual.so
    python checks.py
    python run.py
    OPENBLAS_NUM_THREADS=1 python analyze.py
    python report.py

For archived counts run only analyze.py and report.py. In sensitivity repeat the compilation, run.py and analyze.py there. The main step is 0.006 on IDs 20000–20199. After inspecting this grid we tried 0.0006 at 14 dB with IDs 21000–21199. The new seeds prevent paired comparisons between the two grids. The two halls share seeds within each grid. Independent trials are paired across SNR, Doppler, saturation and receivers. Do not pool the cells as independent. The same normalized complex AWGN draws are scaled for each nominal per-hop SNR.

The reduced Indoor Factory simulator uses a moving NLOS first hop with 25 initial clusters and 20 rays per cluster, at 10 Msymbol/s. Both halls have height 10 m. Static LOS TDL-D is generated independently of access fading conditional on geometry. See factory.py for delay laws, pulse shaping and timing. Each hop applies a radial response s/sqrt(1+|s/A|^2) after channel summation and before noise. A=0 is a code flag for bypass on hop one. A=1.2 on hop two. These are simulated stress models. Neither receiver sees the taps, Doppler, SNR or saturation. The payload is uncoded BPSK with hard forwarding. A new 4096-symbol known prefix precedes the forwarded payload. The destination always runs plain DFE. No block decoding or LDPC feedback.

At both nodes NLMS uses 17 complex samples at offsets -4 to +12 and 12 preceding signs. NLMS step is 0.5 on pilots and 0.05 on self decisions. After 1024 pilot symbols a residual is fit for the remaining 3072 pilots. Features are the DFE score, two complex observations at offsets 0 and 1, and three previous signs. Linear uses eight weights. Cubic replaces the second observation with a third-order radial feature and the third sign with the cubed DFE score. NN4 uses 8 by 4 hidden weights and four output weights, tanh and no biases. Prediction adds a clipped residual within ±0.5. Training uses squared error on the unclipped output. On payload the residual freezes and runs only for absolute scores below 0.5. The corrected sign is fed back. The observed comparison includes that feedback. No neural hyperparameter search beyond the stated sensitivity check.

Each cell scores 3,180,800 payload bits per method. contrasts.csv uses NN4 minus the named baseline with 10000 paired block resamples and pointwise 95% percentile intervals. No multiplicity adjustment. Lock is a diagnostic, three consecutive 128-pilot windows with at most one wrong pre-update decision per window. All methods still use all pilots. checks.py compares one full plain DFE block against a separate NumPy recursion and checks clean decoding and lookahead.

The operation model in analyze.py charges one each for real products, additions, divisions, comparisons, absolute values and tanh, with no memory or indexing cost. It counts symbol updates, pilot learning and gating, excluding fixed initialization and destination computation. Products and sums are separate even if fused in hardware. Column units_per_correct_dest_bit divides total relay work by correctly delivered bits. It is a dimensionless proxy. Tanh is typically more expensive than a scalar addition. Same observation delay and data do not guarantee identical processing latency. No hardware timing is used.
