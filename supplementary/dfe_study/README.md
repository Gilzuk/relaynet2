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
Every supplied script and CSV is byte-identical to the copy in that archive. Files
added here: `composite_paired.py`, `plot_deck_figures.py`, `validate_damped_dfe.py`,
`make_validation_note_assets.py`, `plot_deck_backup_validation.py` and their outputs (see *Gaps closed* below). The archive's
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
| 9 | `python plot_deck_figures.py` | `deck_slide22_fixed_isi.png`, `deck_slide23_composite.png` | deck slides 22–23 |
| 10 | `python validate_damped_dfe.py` | `validation_damped_dfe_{composite,sweep}.csv`, `validation_damped_dfe_summary.{json,md}` | fresh-draw validation; about 2 minutes on 4 cores |
| 11 | `python make_validation_note_assets.py` | `validation_note/` (3 figures, 3 tables, `values.tex`) | the standalone validation note; reads step 10's committed outputs only |
| 12 | `python plot_deck_backup_validation.py` | `deck_backup_fresh_draw.png` | deck v26 hidden backup 63 (fresh-draw check); reads step 10's committed outputs only |
| 13 | `python dfe_low_snr.py` | `dfe_low_snr_{composite,isi}.csv`, `dfe_low_snr_summary.{json,md}` | 0 dB and 5 dB check on new seeds (protocol committed in `4309725` before the run); self-check first; about 10 minutes |
| 14 | `python make_paper_assets.py` | `paper/` (5 figures, 9 tables, `values.tex`, `paper_values.tex`) | the standalone paper; reads the committed outputs of steps 1–6, 10 and 13 only, and imports step 11's module |
| 15 | `python plot_deck_backup_low_snr.py` | `deck_backup_low_snr.png` | deck v27 hidden backup 64 (low-SNR check); reads step 13's committed summary JSON only |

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

## Fresh-draw validation of the damped DFE (0.3, 0.2), 12 December 2026

The damped feedback ratios were chosen on the composite test blocks, so their BER there
(0.03835) was exploratory. `validate_damped_dfe.py` tests the frozen coefficients on
channel realizations no earlier script had drawn. Its hypotheses, seeds and decision rules
were committed and pushed (e1d8b40) **before** the fresh run. Before drawing any fresh block,
the script reproduces every committed DFE and MLP row exactly on the original seeds.
Full tables are in `validation_damped_dfe_summary.md`.

Part A: 1000 composite blocks, seeds 7,000,000–7,000,999, 10 dB per hop.

| Test | Result (paired BER difference, 95% interval) | Outcome |
|---|---|---|
| H1 damped DFE − MLP-IQ hard | −0.01334 [−0.01387, −0.01281]; damped lower in 99.3% of blocks | supported |
| H2 fresh − exploratory BER | 0.03832 − 0.03835 = −0.00003 [−0.00174, +0.00169] | no detectable optimism |
| H3 damped − nominal (0.5, 0.35) | −0.06386 [−0.06439, −0.06333] | supported |
| damped − LS-trained blind DFE | +0.00093 [+0.00065, +0.00122] | the trained DFE stays slightly better |

Part B: all 21 robustness settings (18 distinct conditions: the reference condition sits on all
four axes), 200 blocks each, seeds 8,000,000–8,000,199. Every
paired difference keeps the sign of the committed 50-block sweep. That includes the
unfavourable ones: under strong saturation (A = 0.45, 0.7) the matched MLP beats the
damped DFE, and at A = 0.7 the frozen MLP does too.

Diagnostic only, no coefficient changed: on the fresh blocks (0.3, 0.2) is also the best
of a 6 × 5 grid of feedback ratios. The choice therefore generalizes beyond the blocks it
was picked on, and the fixed-coefficient result can be quoted as validated on independent
realizations, within this channel family and these conditions.

The run is written up as a standalone note, separate from the supplement (which is unchanged):
`Gilzuk/relaynet2-thesis`, branch `claude/dfe-validation`, `supplements/dfe_validation/note.pdf`.
`make_validation_note_assets.py` writes every figure, table and in-text number of that note into
`validation_note/` from the committed validation outputs; the note's LaTeX `\input`s copies of them,
so no number in it is typed by hand. The script's output is byte-reproducible.

## Standalone paper (December 2026)

The study and its fresh-draw validation are rewritten as one self-contained paper that starts where
the thesis ends (its Chapter 8 lists decision-feedback equalization among the "unmeasured
alternatives"): *Decision-Feedback Equalization versus a Learned Relay on Two-Hop Links with Channel
Memory*, `Gilzuk/relaynet2-thesis`, branch `claude/dfe-paper`, `supplements/dfe_paper/paper.pdf`.
It cites the thesis only for its starting point and defines every channel, detector and protocol itself.
`make_paper_assets.py` writes every figure, table and in-text number of the paper into `paper/` from
the committed outputs; the paper's LaTeX `\input`s byte-identical copies, so no number is typed by hand.
`paper/values.tex` and `paper/fig_blocks.pdf` come from the validation note's own code and are
byte-identical to `validation_note/`. The output is byte-reproducible. The supplement and the
validation note are unchanged.

## Low-SNR check, 0 dB and 5 dB (December 2026)

The paper's composite-channel comparison, pilot study and confirmatory run were all at 10 dB per hop,
and the fixed-ISI grid has no 5 dB point. `dfe_low_snr.py` repeats the pilot-free comparisons at 0 dB
and 5 dB per hop on new seeds. Its comparisons, seeds and decision rule were committed in `4309725`
before any new block was drawn; its self-check reproduced every committed 10 dB composite row and every
0 dB fixed-ISI row exactly first. Results are in `dfe_low_snr_summary.md`:

- **Channel II, 5 dB.** All six DFE-versus-MLP comparisons favour the DFE, including against an MLP
  retrained at 5 dB (LS DFE 0.17832 against MLP-IQ hard 0.21073).
- **Channel II, 0 dB.** Five of six favour the DFE. The exception: an MLP retrained at 0 dB is lower
  than the fixed damped DFE (paired difference +0.00604 [+0.00442, +0.00766]). An LS DFE retrained at
  0 dB still beats that MLP. Every relay is poor here (relay BER 0.31–0.37, destination BER 0.37–0.41,
  against a hop-2 floor of 0.146), and the 20-sample phase estimate costs about 0.014.
- **Channel I.** The MLP is lower than both trained DFEs at 0 dB and at 5 dB, as on the committed grid.

## Gaps closed and remaining

- **Closed.** `RelayNet_Composite_DFE_paired.csv` came with no script that writes it,
  although the supplement quotes it (section S-4). `composite_paired.py` rebuilds it
  from the method the supplement states: per-block BER averaged over the three seeds,
  then a paired t interval over 50 blocks. Its output is byte-identical to the
  supplied file.
- **Closed.** The deck figures for slides 22 and 23 came with no plotting script.
  `plot_deck_figures.py` rebuilds them from the summary CSVs as
  `deck_slide22_fixed_isi.png` and `deck_slide23_composite.png`: same series, values,
  size and colours. Every point coincides with the supplied PNGs, which are kept unchanged.
  Deck v25 uses the rebuilt figures.
- **Closed.** The supplement's LaTeX source is in `Gilzuk/relaynet2-thesis`, branch
  `claude/dfe-supplement`, `supplements/dfe_study/`, and it compiles there.
- **Closed.** The damped-DFE ratios (0.3, 0.2) are validated on fresh draws (above).
- **Remaining.** No hardware latency measurements exist. The complexity figures on slide 24
  are analytical multiplication counts.
- **Remaining.** Everything here is one channel family: real positive taps, block-constant
  phase and a p = 1 Rapp law, with hop 2 compensated Rayleigh. Nothing here tests other
  model classes.

Registered in `provenance_audit.py` (rows prefixed `DFE study`).
