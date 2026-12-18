# Factory channel follow-up

This is an exploratory extension of the coded two-hop experiment. See Section VIII-F, Tables 9–10 and Figure 7 of main.pdf. The raw robot recording is available separately. The replication package includes a derived subset, receiver code, compiled-study inputs and per-trial outcomes. See FOCUSED.md for the parent experiments. Use a fresh copy of the extracted archive.

## Measured data

Florian Euchner and Marc Gauger, 2022, CSI Dataset dichasus-ca0x, Industrial Environment LoS Day 1, DaRUS V1, https://doi.org/10.18419/DARUS-2507. Original data licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. This work selects records, sorts timestamps, extracts antenna 0 and converts the CSI into simulated channels. The authors of the dataset do not endorse these changes. The route is in a line-of-sight area of the ARENA2036 research factory. This is not the Detroit NIST campaign.

The original file dichasus-ca02.tfrecords is the faster of two robot trips. Expected bytes 8465357548 and publisher MD5 cee84b444c77a95ee8c4b8678c900647. The original spec and catalogue response are saved beside this file. The time field is in seconds, coordinates are in metres and the carrier and bandwidth are 1.272 GHz and 50 MHz. The original file has 32 antenna channels and 1024 tones. The subset contains 200 time-ordered records evenly spaced by rank, not by distance or guaranteed elapsed time. The companion track retains timestamps, file indices and coordinates. Both are derivatives under the same attribution terms.

The snapshot test uses a 1024-point inverse FFT with the tone order as stored. We align the strongest tap at zero and retain offsets from −60 to 300 samples, 20 ns per sample. A raised cosine with roll-off 0.25 and span ±12 symbols projects the selected taps onto a 10 Msymbol/s grid. The two diagnostics normalize each snapshot to unit energy, or normalize by a common RMS across the selected snapshots to preserve relative variation. This is offline calibration with known timing, not estimation from receiver pilots. Absolute path loss is not calibrated. CSI includes the sounder response. No continuous-time interpolation of the measured motion is attempted. The receiver restarts at each snapshot. All 200 points are from one trip and do not count as 200 independent industrial deployments. A separate simulated static LOS radio link provides hop two. Data, Rapp compression, modulation, noise, forwarding and BER are simulated. This is not an over-the-air two-hop BER measurement.

## Reduced factory simulation

3GPP TR 38.901 version 17.0.0, Tables 7.5-6 Part 3 and 7.8-7, clauses 7.5 and 7.7.2. https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/17.00.00_60/tr_138901v170000p.pdf

We apply the Indoor Factory delay-spread laws to 120 by 60 and 300 by 150 metre halls of height 10 m. Let R be volume divided by total surface area including floor and ceiling. Access is conditioned on NLOS. In seconds DS = (30R+32) 10^(-9.44 + 0.19 Z) for a standard normal Z. We sample 25 exponential delays with mean 3 DS, subtract the minimum, scale powers by exp(−2 delay / (3 DS)) and independent 3 dB lognormal cluster deviations, remove components 25 dB below the largest and normalize. Each retained cluster sums 20 independent equal-amplitude phasors with uniform arrival azimuth. Doppler is maximum shift times cos(azimuth). Complex coefficients sampled every 50 symbols are linearly interpolated within blocks. The second hop has independent static TDL-D coefficients, dominant specular path and LOS spread (26R+14) 10^(-9.35 + 0.15 Z). This is a custom SISO reduction with the same nonlinear front end as the paper. Hall labels identify dimensions only. There is no full spatial, blockage, clutter, polarization, link-budget or 3GPP compliance claim.

200 matched channel, bit and noise realizations are shared across receivers at each point. The same trial IDs recur across SNR and Doppler. Each 20,000-symbol slot includes 4096 pilot symbols and 38 frames of 200 information bits, terminated rate 1/2 (7,5) code, interleaved differential binary signaling and padding. Each point scores 1.52 million information bits at the destination. Nominal SNR is per hop before compression. Goodput counts error-free frames only, divided by both nominal slots. The main service statistic is fraction of blocks with information BER at most 0.001. A severe block has BER at least 0.1. The synthetic summary includes pointwise percentile intervals from 10,000 block resamples. These do not cover extrapolation to new factories.

The 46-input test was chosen after observing failures with 358 inputs. It uses samples −4 through +12 on two axes and 12 preceding signs. The matched linear equalizer uses 46 coefficients. The two-unit network uses 94 weights. The original uses 129 complex samples, 100 signs and 718 weights. Code, pilots, schedules and SNR remain fixed. Trial IDs 200 to 399 are a separate check with new channel and source seeds. Short-window results are exploratory. The learned parity decoder is a 15-coefficient logistic readout on explicit code checks, distinct from an unconstrained neural decoder.

## Offline replication

Use a clean extracted copy on Linux x86-64 with Python 3.12, Bash and GCC 14.2. Run from supplementary/dfe_study/transfer200. Install dependencies once with python -m pip install -r requirements-factory.txt. No dataset is fetched by reproduce.sh. Simulation commands overwrite outputs in the extracted copy.

    bash reproduce.sh report
    bash reproduce.sh route
    bash reproduce.sh factory
    bash reproduce.sh timing

The first command regenerates the tables, field report and robot_route.pdf from saved trials and checks the manuscript counts. The second reruns both windows for both power conventions on CA02. The third reruns both simulated factory grids for both windows. The fourth refreshes CPU measurements on an idle host. Use bash reproduce.sh all for both simulation families and the report with archived timing. Each simulation mode restores parent weights and compiles the C++ sources. The check fails if manuscript counts change. Compare CSVs to a clean copy. Keep -ffast-math on parent libraries as well as the equalizer. Different compiler and CPU arithmetic can change decisions.

## Optional external inputs

To reconstruct the supplied derivatives from DaRUS file 95539, use an existing local recording.

    bash reproduce.sh import /path/to/dichasus-ca02.tfrecords
    bash reproduce.sh route

Run without Python optimization for the MD5 and format assertions. Import reads the original in place and replaces only the two derived NPZ files. Figure 7 uses time-ordered local metre coordinates. Index 32 is the 33rd selected record. The original is unnecessary for replay.

For the separate static experiment with six CIR matrices, use the original ZIP from https://github.com/371502200001236834/IIOT-channel-measurement-data . The expected SHA-256 is 4002eb697d4e9f381cd75c03f6005e5d5f9e686c229d663e80bc5655fbea0de1. Archived replay.npz suffices for analysis. To repeat the simulation with local data, run

    bash reproduce.sh build
    python mobile_pack.py --restore
    python replay.py /path/to/开源数据集.zip
    python mobile_report.py

## Processing cost and uncertainty

Run field_timing.py separately to refresh the host-specific processor benchmark. The stored measurement uses one pinned core of an AMD EPYC 9V74, process CPU time, five warm-up trials and 200 timed trials, with a seeded order per trial, GCC 14.2 at -O3 -march=native -ffast-math, and Python 3.12. Timed calls include receiver input construction, pilot and decision updates, deinterleaving and decoding of the first slot. They exclude propagation, scheduling, frame construction and forwarding. This differs from the previous manuscript timing of two receiver calls. A processing time below one symbol interval does not establish real-time implementation. The fitted parity path still needs 15 coefficients in addition to the equalizer.

The fitted-weight control pairs the same code checks and observations and changes only the parity weights. The short comparison fixes soft Viterbi and changes the equalizer. Its intervals are descriptive pointwise paired block bootstrap percentiles, with many exact ties and no multiplicity correction. Conclusions should account for the complete grid, not only the low-Doppler point.
