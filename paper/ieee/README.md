# IEEE journal paper: "When Does Learning Improve Two-Hop Relaying?"

`main.tex` is an IEEEtran journal manuscript (two columns) built from
the M.Sc. thesis *Deep Learning Architectures for Two-Hop Relay Communication* and the later
decision-feedback study (`supplementary/dfe_study/`). `supplementary.tex` is its Supplementary
Material: the thesis-level detail the paper summarizes. `main.pdf` and
`supplementary.pdf` are the compiled documents.

## Saturation and training-seed analyses

Run `python paper/ieee/secondary.py` from the repository root with NumPy, SciPy, pandas and Matplotlib to regenerate the original secondary tables and saturation sweep. The source CSVs are the two review_checks_part files under supplementary/dfe_study at ee3b7554. Compile both documents as below. The generated tables and vector figures are included for builds without Python.

The fixed-effective-SNR figure uses the 200 existing blocks per setting. The paired difference in panel (b) is retrained MLP minus nonlinear DFE, opposite the sign of the last column in the original saturation table. The intervals describe variation across blocks conditional on fitted networks. The follow-up study is separate. Run python supplementary/dfe_study/make_review2_assets.py to regenerate its plots and tables from the archived CSVs and summary. The study comes from 529f4a20. In the merged version integer error totals identify a tie in block 267 at A=0.45. The corrected S2 sign test uses 843 of 999 non-tied blocks. The 20 PyTorch pairs include the initial three seeds. Keep them separate from the 20 NumPy transfer pairs.

## Structure (revision of 2026-12-16, after an external review)

The review asked for the contribution to be framed as *when* learning helps, with the DFE result
central rather than an added baseline, and for a 12-13 page TCOM/TMLCN-style layout. The paper now
has: I Introduction; II Related Work, with a positioning table (ViterbiNet, Meta-ViterbiNet, neural
and Bayesian DFEs, AF-gain learning); III System Model, with a table of the information each
detector uses; IV Analytical Insights (relay/second-hop decomposition
$P_{E2E}=P_2+(1-2P_2)P_R$, the zero-threshold floor, Proposition 1 on the exact DFE threshold under
saturation, and distortion versus power loss); V Relay Architectures; VI Experimental Protocol
(Study T = thesis implementation, Study D = re-implementation; pre-specified tests, Holm
correction); VII Numerical Results (memoryless sanity check, fixed ISI, random composite channel,
saturation and low SNR); VIII Complexity and Decision Delay; IX Discussion and Conclusion.

Moved to the supplement, text unchanged from commit `5ed1496b` apart from cross-references:
the full memoryless comparison (relay table, canonical figure and table, size sweep, Hybrid,
16-QAM), coded block DF, the fixed-channel controls with the linear-equalizer and sequence-model
tables, the latency and memory tables, the remaining DFE-study tables and figures, the composite
chain figure, and the thesis's research questions and hypotheses. The two documents cross-reference
each other with `xr-hyper` (prefixes `S-` in the paper and `M-` in the supplement), so build both.

New Study-D content comes from `supplementary/dfe_study/review_checks.py` (protocol committed in
`446435a2` before the run; results in `d7027cbf`) through `make_review_assets.py`, which writes
`review_values.tex` (macros `\rv...`), `tab_review_composite.tex`, `tab_review_saturation.tex` and
`fig_review_relay.pdf`. T4 and T8 came out against their pre-specified direction and T9 is
unresolved; the paper reports them as not supported.

## Where the numbers come from

- **Thesis results** are quoted from the thesis on **`origin/main`**, the authoritative branch for
  `thesis/chapters/**` (commit `d30bd82c`, 2026-10-17). The chapters on this feature branch date
  from 2026-09-03 and are out of date: main later corrected the AF normalization, the coded study
  (matched metric), the unknown-ISI table and penalties, the pilot and blind results, the MMSE
  table and the cost arithmetic. Nothing in `thesis/` or `results/` on this branch is modified.
- **Figures** in `figures/` are copied byte-for-byte from main's `results/` (git blobs as listed):

  | file | blob | last changed on main |
  |---|---|---|
  | `canonical_qpsk_rayleigh_ci.png` | `afbda30` | `6cedb148`, 2026-10-12 |
  | `e6_unknown_channel.pdf` | `11403d5` | `b7ca2e6f`, 2026-09-17 |
  | `e6_composite.pdf` | `2b21f45` | `b7ca2e6f`, 2026-09-17 |
  | `e6_partial_short_blocks_overhead.png` | `5fcb2e2` | `b7ca2e6f`, 2026-09-17 |
  | `e6_blind.png` | `9adc64f` | `b7ca2e6f`, 2026-09-17 |

  The branch's own `results/` copies of these figures differ from main's and are no longer on the
  `\graphicspath`.
- **Figures the talks added** are redrawn for the paper by `python paper/ieee/make_figures.py`
  (run from the repository root), which also writes `figures/figure_values.tex`, the numbers the
  paper quotes from them, as macros. It asserts each one against the value the decks and the
  thesis print, and reruns byte-identically.

  | file | talk slide | reads |
  |---|---|---|
  | `fig_chain.pdf` | V32 slide 6, seminar slide 11 | `supplementary/seminar/seminar_constellations.json` (one seeded realization; illustration, not BER data) |
  | `fig_levels.pdf` | V32 slides 20, 24-25 | nothing: the noiseless levels for the layer-2 and fixed-composite taps and the Rapp law |
  | `fig_pilot_sweep.pdf` | seminar slide 18, V32 slide 30 | `e6_unknown_channel_results/e6_partial_ported_results.npy` (thesis Fig. 6.5(a); same blob on main), all six budgets with 95% intervals |

  `fig_pilot_sweep.pdf` replaces the thesis's pilot-budget panel, which showed intervals at 5 and 10
  pilots only.
- **DFE results** are not typed in: the paper `\input`s `supplementary/dfe_study/paper/paper_values.tex`,
  `values.tex` and the generated `tab_*.tex`, and includes its `fig_*.pdf`, all written by
  `supplementary/dfe_study/make_paper_assets.py` from committed data. This is still the latest
  complete DFE run: main does not contain `supplementary/dfe_study`, and the
  `chatgpt/hybrid-dfe` branch adds only a partial import (`supplementary/hybrid_dfe_study/`) whose
  own status file says not to run or cite it.
- The DFE study re-implemented and retrained every detector, the MLP included, so its numbers are
  comparable with one another but not with the thesis tables. The paper keeps them apart as Study T
  (thesis) and Study D (re-implementation); the supplement still marks Study-D material with a dagger.

### The 16 dB MLP cell

The paper quotes the thesis value $1.20\times10^{-7}$ (36 errors in $3\times10^{8}$ bits, three
checkpoints at $10^{8}$ bits each) from
`e6_unknown_channel_results/codex_isi_fixed_budget_validation.json` on main. Main also holds two
larger fixed-budget runs of the same cell, `results/rare_event_fixed_budget_16db.json`
(443 errors in $3\times10^{9}$ bits, $1.48\times10^{-7}$) and its replicate
(428 errors, $1.43\times10^{-7}$). The thesis does not quote them, but main's provenance ledger
(`memory-bank/table_provenance.md`, `provenance_audit.py`) names them as the data for this cell.
All three runs agree within the thesis's descriptive across-checkpoint interval
($\pm2.37\times10^{-7}$), so no conclusion changes; the paper keeps the thesis value.

## Checking

`python paper/ieee/check_numbers.py [ref [file ...]]` (run from the repository root; `ref` defaults
to `origin/main`, the files to `main.tex` and `supplementary.tex`) reads the thesis chapters with
`git show <ref>:thesis/chapters/*.tex` and the DFE values from the working tree, then lists every
number that does not appear verbatim in those sources. Against `d30bd82c` it reports, for
`main.tex`: `3.5` (`\tabcolsep`), `0.95` (table-footnote width), `0.325` (minipage width),
`1,0.5` (the midpoint taps $(1,0.5,0.35)$ of the ranges $\mathcal U[0.3,0.7]$ and
$\mathcal U[0.2,0.5]$) and `160,000` (Study D's composite training set, 53,334 + 53,333 + 53,333
samples per seed in `RelayNet_Composite_DFE.py`, `review_checks.py`); for `supplementary.tex`:
`0.95` and `1.05` (widths).

`python provenance_audit.py` passes on this branch and on main.

## Build

```bash
cd paper/ieee
pdflatex supplementary && pdflatex main && bibtex main && bibtex supplementary
pdflatex main && pdflatex supplementary && pdflatex main && pdflatex supplementary
```

Needs the IEEEtran class (`texlive-publishers`). `refs.bib` is main's
`thesis/chapters/references.bib`, unchanged, followed by the entries added for this version
(the thesis itself, the repository, the DFE manuscript, Belfiore-Park, Qureshi, Rapp, Adam,
Widrow-Hoff), and for the review revision Meta-ViterbiNet, the Bayesian DFE (Chen, Mulgrew and
McLaughlin), the neural DFE of Siu, Gibson and Cowan, model-based deep learning (Shlezinger et al.),
model-driven deep learning (He et al.) and Benedetto-Biglieri on nonlinear equalization.

## Open points for the authors

- Single author; whether the acknowledgment thanks both supervisors or only Dr. Khina is still open.
- Still open after the six channel shifts: unequal per-hop
  SNR, a ViterbiNet baseline and measured CPU runtime. The hybrid-DFE archive on
  `chatgpt/hybrid-dfe` is incomplete and was not used.
- No e-mail addresses are given.
- The DFE manuscript is cited as unpublished; replace it once it has a public version.


## Independent training draws and channel shifts

Section VII uses 200 NumPy training pairs crossed with 200 test blocks at four SNRs. See ../../supplementary/dfe_study/transfer200/README.md for the expanded study. The original 20 pairs are retained for the separate mobility and tracking experiments.

Supplementary Section S8 use the transfer directory's dynamics.pdf and memory_rows.tex and mobility_rows.tex. See the transfer README for the two simulation protocols and the numerical checks.

Supplementary Section S9 report the paired continuous phase experiment and the separate matched mobility fits. The scripts and weights live in supplementary/dfe_study/transfer. Run tracking_report.py in that directory to regenerate phase_tracking.pdf and the table rows.

## Focused decision-feedback revision

Study D2 is the NumPy replication. The main article compares matched feedback inputs, states a conditional saturation penalty bound and shows the reference BER bounds. The supplement covers pilot sweeps, mobility, held-out profiles, the evidence summary, crossed bootstrap checks and the genie derivation. See ../../supplementary/dfe_study/transfer200/README.md for raw count formats and instructions. The original four-point transfer grid and enlarged reference sweep have different block budgets at 20 dB.
