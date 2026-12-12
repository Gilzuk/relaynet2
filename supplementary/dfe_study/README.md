# Post-submission DFE study (December 2026)

**Not part of the submitted thesis.** These experiments compare decision-feedback
equalizers (DFE-LMS, DFE-LS, warm-start and blind DFEs, and a fixed model-based
nonlinear DFE) with the thesis MLP relay on the thesis channel models. They back
slides 9, 22, 23, 24 and 26 and hidden backup slide 62 of defense deck v24, plus the standalone
supplement *RelayNet_DFE_Thesis_Supplement.pdf*. No thesis table, figure or
number changes because of them.

## Origin

The scripts and data were written outside this repository, in a separate session,
and the author supplied them as the handoff archive `RelayNet_Trials_and_Defense.zip`
(SHA-256 `5c941f185c3e04b187193ebb167dde1b87ddd62b5b6f348cfed489bce5096154`).
They are independent implementations: no thesis code or checkpoint is imported.
Every script and CSV here is byte-identical to the copy in that archive, with one
exception: `composite_paired.py` is new (see *Gaps closed* below). The archive's
nested `RelayNet_Robustness_Experiment.zip` is unpacked into this flat folder.
Its copy of `RelayNet_Composite_DFE.py` was identical to the top-level one.

## Run order

All scripts write beside themselves (into this folder). Running them overwrites
the committed CSVs and figures, so `git diff` shows what moved.

| # | Command | Writes | Notes |
|---|---|---|---|
| 1 | `python RelayNet_DFE_simulation.py` | `RelayNet_DFE_results.csv`, `RelayNet_DFE_summary.csv`, `RelayNet_DFE_BER.png` | fixed ISI [1, .7, .5]/‖h‖, seeds 11/22/33, SNR 0–16 dB |
| 2 | `python RelayNet_Composite_DFE.py` | `RelayNet_Composite_DFE_raw.csv`, `RelayNet_Composite_DFE_summary.csv`, `RelayNet_Composite_DFE_BER.png` | composite channel, 10 dB/hop, 50 blocks × 20k bits |
| 3 | `python composite_paired.py` | `RelayNet_Composite_DFE_paired.csv` | reads step 2's raw CSV |
| 4 | `python RelayNet_DFE_NoTraining.py` | `RelayNet_DFE_NoTraining.csv` | imports step 2's module; nominal fixed-tap DFEs |
| 5 | `python RelayNet_DFE_Robustness.py` | `RelayNet_Robustness_{raw,summary,paired}.csv`, `_robust_model_*.pt` | seeds 101/202/303; SNR, saturation, taps and uncertainty sweeps |
| 6 | `python RelayNet_DFE_Nonlinear_Control.py` | appends nonlinear-DFE rows to step 5's CSVs | must run after step 5 |
| 7 | `python RelayNet_Robustness_Plot.py` | `RelayNet_Robustness_BER.png` | the deck figure (backup slide 62) |
| 8 | `python generate_publication_figures.py` | `publication_figures/{linear_isi,pilot_sweep,sensitivity}.pdf` | supplement Figures 1–3 |

Requirements: Python 3 with NumPy, SciPy, Numba, pandas, Matplotlib and PyTorch
(CPU). On 4 CPU cores each step took under a minute in the rerun. `_robust_model_*.pt` and
the diagnostic `RelayNet_DFE_BER.png` and `RelayNet_Composite_DFE_BER.png` are
ignored: neither the deck nor the supplement uses them.

## Independent rerun, 12 December 2026

Every simulation was rerun from these scripts in a clean directory: Python 3.13,
NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, PyTorch 2.15.0+cpu, pandas 3.0.5,
Matplotlib 3.11.2. Results:

| Experiment | Outcome |
|---|---|
| Fixed ISI (step 1) | **Byte-identical** results and summary CSVs. |
| Composite (step 2) | Summary identical except *MLP-differential hard*: 0.0909763 supplied vs 0.0909759 rerun. That is one bit out of 2,968,500, in seed 11 block 12. The raw CSV writes the blind-DFE rows in a different order; their values are identical. |
| Paired differences (step 3) | Identical (max difference 0.0) from both the supplied and the rerun raw CSV. |
| No-training DFE (step 4) | **Byte-identical**. |
| Robustness + nonlinear control (steps 5–6) | Of 13,700 raw rows, 7 differ, each by exactly one bit error, all in *MLP frozen* rows. The largest relative change in any summary BER is 0.0008%. Every DFE and nonlinear-DFE row is identical. Paired differences that involve those MLP rows move by about 3×10⁻⁷ absolute (4th–5th significant figure); neither the deck nor the supplement quotes any of them. |
| Robustness figure (step 7) | Same curves and intervals as the committed PNG; only font rasterization differs. |

The single-bit MLP differences are consistent with floating-point nondeterminism
in PyTorch training across machines. Every value quoted in deck v24 and in the
supplement reproduces at the precision it is quoted to. The committed CSVs are the
supplied originals, not the rerun outputs.

Reference values (all from the committed CSVs):

- Fixed ISI, 12 dB: DFE-LMS 4.37e-5, DFE-LS 1.73e-5, MLP-hard 1.41e-4, MLP-soft 1.73e-4.
- Composite, 10 dB: blind warm DFE (20 samples) 0.03756, MLP-IQ hard 0.05269, warm DFE-LMS (5 pilots) 0.03787, cold pilot DFE-LMS (5 pilots) 0.46053.
- Blind warm DFE minus MLP-IQ hard, paired: −0.01513, 95% interval [−0.01662, −0.01365].

## Gaps closed and remaining

- **Closed.** `RelayNet_Composite_DFE_paired.csv` came with no script that writes it,
  although the supplement quotes it (section S-4). `composite_paired.py` rebuilds it
  from the method the supplement states: per-block BER averaged over the three seeds,
  then a paired t interval over 50 blocks. Its output is byte-identical to the
  supplied file.
- **Remaining.** `RelayNet_DFE_paired_BER.png` (deck slide 22) and
  `RelayNet_Composite_DFE_defense.png` (deck slide 23) came with no plotting script.
  The numbers they show are in the registered CSVs above and match them. The figures
  are committed as supplied, but they cannot be regenerated from this folder.
- **Remaining.** The supplement came as a PDF only. Its LaTeX source was not in
  the archive.
- The damped-DFE feedback ratios (0.3, 0.2) were chosen by looking at the test
  set. The supplement labels them exploratory, and they should be quoted that way.
- No hardware latency measurements exist. The complexity figures on slide 24 are
  analytical multiplication counts.

Registered in `provenance_audit.py` (rows prefixed `DFE study`).
