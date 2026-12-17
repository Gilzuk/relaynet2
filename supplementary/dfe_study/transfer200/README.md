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

## Reference-channel bounds and enlarged sweep

The files BER_bounds.csv, BER_bounds.pdf and BER_bounds.png cover the reference family alone. The original four-SNR, seven-condition data stay unchanged. The extension was selected after examining the first 200 blocks. It retains all 200 training pairs at every SNR. The SNR grid is exploratory and shared blocks induce dependence across SNRs.

From this directory, reproduce the table and plot from archived counts with

    python theory.py
    python compare_bounds.py

The two analytical bounds have no fitted receiver inputs. The perfect-relay floor uses the coherent Rayleigh BPSK error on the second hop. The genie bound conditions on all encoded symbols except the current one, the channel and phase. See the supplementary paper for the derivation. The columns ending in expected integrate only the second hop analytically, using the observed relay errors. The excess percentages use those conditional estimates. The paired difference, confidence interval and relative gain instead use observed destination errors. Intervals are pointwise, using 10,000 paired crossed bootstrap replicates. The variance calculation preserves the original probability mass of blocks where the paired count difference is zero for every training pair.

The eight additional points below 10 dB use reference_N.npz with the same count layout as the original experiment. For 12, 14, 16, 18 and 20 dB, extended_N.npz stores the first training pair's counts and signed differences against it. The lossless sum base + delta reconstructs counts with axes (training pair, block, metric). Each archive includes identifiers. Each fit sees 19,790 scored bits per block, with 200, 1,000 or 20,000 test blocks according to the SNR. Input symbols, standardized noise and channel variables use the same seed 25100000 + block index across SNRs. Block identifiers are independent of training seeds.

To regenerate from fits.npz in a clean copy, on Linux with GCC, AVX-512F and glibc with vector tanh, run

    python bounds_sweep.py
    python expand.py
    python compare_bounds.py pack

The first script checks selected original counts and scores added SNRs. The second uses a double-precision SIMD implementation across training pairs and verifies every count in the first 200 blocks of each expanded cell against the original scoring implementation. It resumes from part_N_B.npy checkpoints, so use a clean directory when changing inputs. Do not mix checkpoints across experiments. The final command packs all checkpoints and verifies exact reconstruction. The manuscript table is a rounded presentation of BER_bounds.csv.

## Sensitivity checks and held-out mobility profiles

Run python sensitivity.py for the Study D E1 sensitivity analysis and Study D2 SNR savings. These are exploratory. Run python -c "from sensitivity import asymmetric; asymmetric()" after packing the enlarged data for conditional unequal-SNR predictions. The second hop is integrated analytically. The measured relay bit error rates are kept fixed.

Run python heldout.py in the sibling transfer directory to test the saved heldout_fits.npz weights. Run python heldout.py train there to refit before testing. Then run python sensitivity.py hold in this directory. Each excluded profile has 20 matched training runs. The two included profiles alternate within each Doppler with an alternating start across runs. The original three-profile training budget of nine 20,000-symbol blocks per run is retained. The test channel seeds (32100000 through 32100199) differ from those used for training and previous tracking experiments. The holdout study was added after inspection of the original three-profile results.

Run python gain.py in this directory to reproduce gain_decomposition.pdf, gain_decomposition.png and gain_decomposition.csv. It verifies the 16 reference-channel rows directly against archived counts. Relay gain and weight are stored as percentages, so divide their product by 100 for predicted destination gain in percent. The residual is measured minus predicted gain in percentage points.

## Same DFE on independent nonlinear hops

Run python cascade.py, python cascade_report.py and python cascade_fresh.py in that order on an AVX-512 Linux machine with glibc vector math and g++. These commands use the Study D2 frozen fits. The four main cases reuse the first-hop seeds and add independent normalized taps, phase and circular noise on hop 2 (seed 43100000 plus block ID). Both nodes use the identical fitted receiver within a run. Feedback and blind phase estimation restart. Relay decisions are forwarded in the differentially encoded domain, already at unit magnitude. Both links have A=1.2 and equal nominal SNR. The source and relay symbol counts are 20,000 and 19,995. The original 19,790-bit scoring slice is retained.

Arrays index training run, block, receiver and metric. For cascade_fresh.npz, the block axis is local to the training run. Block IDs 100000 through 139999 are new, with 200 nonoverlapping IDs per run. Error counts include first hop, second hop relative to relay, both wrong and end-to-end. The shared study adds a destination slicer control. The independent 20 dB check uses a paired run bootstrap because its test sets are nested. All cascade analyses are exploratory. The original Rayleigh second-hop bounds and gain decomposition do not describe this new topology.

## Nonlinear MLSE and mismatched Viterbi cascades

Run python nonlinear_viterbi.py and then python viterbi_report.py from this directory with g++, Python, NumPy, SciPy, pandas and Matplotlib. Compare the same 200 blocks per SNR and the 40,000 separate paired blocks at 20 dB with the two DFE cascades. The Viterbi receivers are deterministic and evaluated once per channel pair. Each npz indexes block, mode and error type. Only the exact-taps, exact-phase, full traceback implementation is matched per-hop MLSE. The five-symbol lookahead uses the same nominal tap model as nominal full traceback. All four variants precompute Rapp branch amplitudes and share the original cascade timing. Viterbi minus learned destination BER is negative when the trellis is better. Crossed intervals reuse a deterministic comparator on the same block across runs. For the fresh sample resample training runs with their nested test blocks. Zero observed trellis errors do not imply zero population BER, and percent reductions are omitted in those cells. At 20 dB the empirical bootstrap cannot capture unobserved trellis errors.

### Imperfect CSI on both hops

After generating the cascade and Viterbi files above, run
```
OPENBLAS_NUM_THREADS=1 python partial_csi.py
OPENBLAS_NUM_THREADS=1 python csi_report.py
```
The second command alone regenerates partial_csi.csv and the PDF/PNG from
the included counts. Each csi_*.npz records matched block IDs, error counts
and squared tap and phase errors (rad², modulo pi). All new modes use
five-symbol traceback and the correct amplifier. tap-N means target -N dB
tap NMSE with known phase, blind-N repeats with blind phase, phaseN gives
phase SD in degrees with exact taps, and pilotN uses N pilots plus two guard
symbols per hop. exact_5 and blind_5 have exact taps. See the supplement
for the 221-template estimator. The CSV reports destination minus learned
BER as delta. lo/hi are omitted for zero observed errors. The 20 dB fresh
sample contains 200 separate blocks for each of 200 training runs.

### Amplifier mismatch, tap drift, shrinkage and CPU timing

Run in this directory after generating the cascade and partial CSI counts.
The archived NPZ files suffice to run the report alone.

    g++ -O3 -ffast-math -march=native -fPIC -shared stress.cpp -o libstress.so
    python stress.py
    python stress_timing.py
    python stress_report.py

stress_N.npz stores counts[block,case,method,metric] and
reg[block,target NMSE,weight,metric]. Metrics are errors on hop 1, hop 2,
both, and end to end. Use block index b=0,...,199 and fit seed 4101+b
for the new stress cases. The shrinkage study uses the full crossed learned
baseline from cascade_N.npz. lo/hi in stress_summary.csv bound method minus
learned BER pointwise. The benchmark regenerates stress_timing.csv with
host-dependent times. Its 36 exhaustive complex comparisons and the simulation's
reference-count assertions should all pass. See the supplement for priors,
preamble, decision updates, schedules and interpretation.

### Pilot-free online neural adaptation and longer memory

Run after stress.py in this directory. The report without --time only
recomputes paired intervals and means from the archived counts.

    g++ -O3 -ffast-math -march=native -fPIC -shared adapt.cpp -o libadapt.so
    python adapt_check.py
    python adapt.py
    python adapt_report.py --time

adapt_N.npz uses the same axis order, metrics, fit/block pairing, SNRs
and scoring interval as stress_N.npz. Frozen and tracking controls must
match the previous counts on all eight three-tap cases. Each neural mode
resets weights per hop and uses released decisions only. The full IQ mode
also adds eleven quadrature inputs with zero initial weights. The three
longer channels extend positive reference taps with independent decaying
postcursors. Timing is host-dependent. See the supplement for equations.

### Two-hop LTE and NR profiles, measured CIR replay

Use Python 3.12 with NumPy, SciPy, pandas and Matplotlib, Linux with fork
multiprocessing and g++. Run inside supplementary/dfe_study/transfer200.
The included fits.npz supplies 200 frozen initial training runs.

    g++ -O3 -ffast-math -march=native -fPIC -shared stress.cpp -o libstress.so
    g++ -O3 -ffast-math -march=native -fPIC -shared adapt.cpp -o libadapt.so
    g++ -O3 -ffast-math -march=native -fPIC -shared mobile.cpp -o libmobile.so
    python mobile_pack.py --restore
    python mobile_report.py

This restores profile files from mob_counts.npz and phase_counts.npz.
To repeat simulations instead of restoring the counts, run mobile.py,
mobile_phase.py and then mobile_pack.py without flags. Run
python mobile_check.py --time separately on an otherwise idle host for
receiver timing and checks. The timing CSV is implementation-specific.

profiles.json contains delay and power vectors. EPA/EVA/ETU use ns per
TS 36.101 V10.2.1 Annex B. TDL-A through E use normalized delays per
TR 38.901 V16.1.0 Tables 7.7.2-1 through 5 scaled to 300 ns.
https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/16.01.00_60/tr_138901v160100p.pdf
https://www.etsi.org/deliver/etsi_ts/136100_136199/136101/10.02.01_60/ts_136101v100201p.pdf

For replay only, download the original 开源数据集.zip from
https://github.com/371502200001236834/IIOT-channel-measurement-data
and pass its path to python replay.py. The script verifies SHA-256 before
reading the six CIR matrices. The source ZIP remains with its publisher.
The included replay.npz suffices for the report. Columns j and j+50 are
paired for j=0,...,49. Four payload/noise/fit trials use each pair.
No independent-field-trial inference is intended.

Per-profile counts axes are block, SNR, receiver, metric. Replay adds a
leading file axis. Metrics are hop1, hop2, joint, destination error counts
on 19790 bits. SNR axis is [10,0,5,15,20]. Paired contrasts are first
minus second with pointwise 95% bootstrap intervals over the 200 pairs.
Comparisons are exploratory and differences in minima can be unresolved.
