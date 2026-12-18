# RelayNet LDPC early stopping, separate exploratory experiment

Run in this directory on Linux, Python 3.12. Install requirements.txt. The 10 saved NPZ files suffice for analysis without simulation. Run these two commands to reproduce results.csv, the thresholds, fitted weights, percentile intervals and plot.

    OPENBLAS_NUM_THREADS=1 python evaluate.py
    python plot.py

To regenerate from scratch in a separate copy, run these commands first.

    g++ -O3 -fPIC -shared trace.cpp -o trace.so
    OPENBLAS_NUM_THREADS=1 python generate.py
    python verify.py
    python audit.py

Use generate.py as the entry point. The unchanged parent side.py contains the legacy library decoder and is imported for simulation helpers only. Each part file covers 200 consecutive IDs. Axes are ID, condition (30/5,30/14,120/5,120/14 in kHz/dB), hop (access, backhaul), iteration and metric (failed parity checks, payload errors, hard-bit flips, weak bits, CRC pass). The decoder uses a direct BG2 rotation. py3gpp 0.6.0 passes 112-113=-1 to a rotate function where -1 means absent, at zero-based row 13 column 1. The reference check uses modular inverse rotation instead and compares 1048 bits after 1, 2, 4 and 8 iterations for both hops at ID 0. verify.py independently checks the false CRC pass at ID 1569. audit.csv revisits the original pilot LS and learned front ends on IDs 0–199. The corrected FR1 5 dB counts are 115 and 116 failures, previously 117 and 116. No other aggregate end-failure count changed.

## Experiment

Both receivers use pilot LS with the original OFDM waveform, two custom pilot symbols, rate-matched QPSK, BG2 Z=112, normalized min-sum factor 0.75. Independent hops with a simulated industrial channel and static backhaul. No NR compliance, hardware, or field performance claim. The destination uses eight iterations. For a correct relay decode the same destination trace applies to every method. Drops, wrong forwarded payloads, or wrong/rejected destination payloads are failures. The CRC-only policy forwarded one wrong block at 120 kHz, 5 dB. A wrong forwarded payload counts as failure without simulating error cancellation. The other strategies had no wrong forwards on the test set. No retransmission model.

IDs 200–599 train the predictors and 600–999 calibrate the strict cutoff to the largest score among validation blocks still pending after iteration 2 that later pass CRC. IDs 1000–1999 are held out. Each ID recurs in the four conditions, which must not be treated as independent batches. Stopping is evaluated by replay of causal prefixes of eight iterations. The fixed decoder checks CRC at the end. Syndrome stops on zero syndrome and verifies CRC once, with a maximum of eight rounds. CRC stops on the first pass. The three predictive methods add a single early rejection decision after two failed CRC checks. Threshold rejects when more than 174 of 1048 bit LLRs have absolute value below 1. Linear and neural classifiers use weak counts from iterations 1 and 2 and the hard decision change count. The MLP is 3–4–1 ReLU with 21 parameters. Scaling is folded into the coefficients. Training predicts no CRC pass by iteration 8. Actual errors never enter inference. run.log gives paired 95% percentile intervals over 5000 resamples per point for MLP cost relative to each baseline. No formal equivalence or common BLER guarantee follows.

## Accounting model

Divide total relay decoder primitives by 1032 times the number of successfully delivered blocks. Each scalar arithmetic, sign test, magnitude, binary logic or select operation has unit weight. No timing, instruction count, power, or gate equivalence is implied. E=22064 edges and C=4704 check nodes. The model budgets 2E LLR operations, E magnitudes, 2(E-C) minimum comparisons, 2C scaling products, E sign tests, E-C parity XORs, E outgoing sign XORs, E minimum selections and E sign applications per iteration. This totals 215936 primitives. CRC includes 1048 hard decisions, three XORs per bit and 15 final ORs. The extra syndrome check counts 5824 hard decisions, E-C XORs and C-1 ORs. Threshold features use 1048 magnitudes, 1048 comparisons and 1047 additions. The two classifiers use two such counts plus 1048 XORs and 1047 additions, computed only for eligible blocks assuming previous LLRs are retained. Add 1 threshold comparison, 7 linear operations or 37 neural operations respectively. Fixed front end, memory traffic, reencoding, destination compute, training and offline instrumentation are excluded. Reweighting primitives can change small differences. Counts describe the modeled policy, not the simulator running all eight iterations.
